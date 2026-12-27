import os
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from random import choice, randint, random, sample
from threading import Lock
from typing import Any

import numpy as np
import torch
import torchvision.transforms.functional as F
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, default_collate

from pixelarter.config import DatasetConfig, DegradationConfig
from pixelarter.formats.pixelart import load_pixelart
from pixelarter.formats.png import hex_to_rgb
from pixelarter.models.palette_refiner import (
    build_single_tile_stage82_palette,
    extract_global_canvas_palette,
)
from pixelarter.palette.registry import get_builtin_palette

from .corpus import resolve_pixelart_sources_with_pools
from .degradations import DegradationPipeline, bilinear_round_trip, reflect_coords
from .pseudo_pixelart import detect_exterior_background_mask
from .single_pixel import choose_replacement_color, sample_replacement_count
from .strokes import ArcStroke, Stroke

SPARSE_REPLACEMENT_PROB = 0.15
SPARSE_REPLACEMENT_ANCHOR_PROB = 0.75
DETAIL_OVERSAMPLE_PROB = 0.35
GLOBAL_PALETTE_DROPOUT_PROB = 0.08
ART_V4_POOL_NAME = "art_v4"
FONTS_UI_POOL_NAME = "fonts_ui"
PORTRAITS_MICRO_POOL_NAME = "portraits_micro"
COMPLEX_SILHOUETTES_POOL_NAME = "complex_silhouettes"
ART_V4_POOL_PROB = 0.35

_PatchReplacement = tuple[int, int, tuple[int, int, int]]


def pixelart_files(directory: Path) -> Iterator[Path]:
    return (p for p in directory.rglob("*") if p.suffix.lower() == ".pixelart" and p.is_file())


def _hwc_uint8_to_tensor(arr: np.ndarray) -> torch.Tensor:
    """Convert an (H, W, 3) uint8 RGB array directly to a (3, H, W) float32 tensor in [0, 1]."""
    return (
        torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).to(torch.float32).div_(255.0)
    )


def _compact_index_dtype(palette_len: int) -> np.dtype:
    if palette_len <= 256:
        return np.dtype(np.uint8)
    if palette_len <= 65535:
        return np.dtype(np.uint16)
    return np.dtype(np.int32)


def _isolated_coords_from_indices(
    indices: np.ndarray,
    palette: np.ndarray,
    transparent: int | None,
) -> np.ndarray:
    """Compute authorial 1px isolated coordinates directly in compact palette-slot space."""
    h, w = indices.shape
    if h == 0 or w == 0:
        return np.zeros((0, 2), dtype=np.int32)

    pal_packed = (
        palette[:, 0].astype(np.int32)
        | (palette[:, 1].astype(np.int32) << 8)
        | (palette[:, 2].astype(np.int32) << 16)
    )
    _, slot_map = np.unique(pal_packed, return_inverse=True)
    slot_map = slot_map.astype(np.int32, copy=True)
    if transparent is not None:
        slot_map[transparent] = -1

    color_grid = slot_map[indices]
    vis = color_grid >= 0
    padded = np.pad(color_grid, 1, mode="constant", constant_values=-1)

    has_visible_neighbor = np.zeros((h, w), dtype=bool)
    matches_any_neighbor = np.zeros((h, w), dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            n_col = padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            n_vis = n_col >= 0
            has_visible_neighbor |= n_vis
            matches_any_neighbor |= n_vis & (n_col == color_grid)

    return np.argwhere(vis & has_visible_neighbor & (~matches_any_neighbor)).astype(np.int32)


def _unique_visible_palette_tuples(
    palette: np.ndarray, transparent: int | None
) -> tuple[tuple[int, int, int], ...]:
    vis_pal = palette if transparent is None else palette[np.arange(len(palette)) != transparent]
    if len(vis_pal) == 0:
        return ()
    unique = np.unique(vis_pal, axis=0)
    return tuple((int(c[0]), int(c[1]), int(c[2])) for c in unique)


def _sampled_gaps(events: tuple[Stroke, ...], ys: np.ndarray, xs: np.ndarray) -> torch.Tensor:
    """Count full spans including both anchors inside the valid target region only."""
    counts = [0] * 5
    if events and ys.size and xs.size:
        y0, y1, x0, x1 = ys[0], ys[-1], xs[0], xs[-1]
        for event in events:
            if all(y0 <= y <= y1 and x0 <= x <= x1 for y, x in event.path()):
                counts[event.length - 1] += 1
    return torch.tensor(counts, dtype=torch.int64)


def _sampled_arc_gaps(
    events: tuple[ArcStroke, ...], ys: np.ndarray, xs: np.ndarray
) -> torch.Tensor:
    """Count curved arc gaps whose anchors and arc path fall inside the valid target window."""
    count = 0
    if events and ys.size and xs.size:
        y0, y1, x0, x1 = ys[0], ys[-1], xs[0], xs[-1]
        for event in events:
            if all(y0 <= y <= y1 and x0 <= x <= x1 for y, x in event.all_points()):
                count += 1
    return torch.tensor(count, dtype=torch.int64)


def _mark_window_coords(
    mask: np.ndarray,
    points: Sequence[tuple[int, int]],
    bounds: tuple[int, int, int, int, int, int],
) -> None:
    y0, y1, x0, x1, iy_base, ix_base = bounds
    for py, px in points:
        if y0 <= py <= y1 and x0 <= px <= x1:
            mask[0, py + iy_base, px + ix_base] = 1.0


def _build_selective_stroke_masks_v5(
    gaps: tuple[Stroke, ...],
    openings: tuple[Stroke, ...],
    t_ys: np.ndarray,
    t_xs: np.ndarray,
    t_y_valid: np.ndarray,
    t_x_valid: np.ndarray,
    *,
    arc_gaps: tuple[ArcStroke, ...] = (),
    clean_arcs: tuple[ArcStroke, ...] = (),
    line_tips: tuple[Stroke, ...] = (),
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Build `(gap_mask, opening_mask, chord_mask, tip_mask, arc_gap_mask, clean_arc_mask)`."""
    th, tw = len(t_ys), len(t_xs)
    gap_np = np.zeros((1, th, tw), dtype=np.float32)
    open_np = np.zeros((1, th, tw), dtype=np.float32)
    chord_np = np.zeros((1, th, tw), dtype=np.float32)
    tip_np = np.zeros((1, th, tw), dtype=np.float32)
    arc_gap_np = np.zeros((1, th, tw), dtype=np.float32)
    clean_arc_np = np.zeros((1, th, tw), dtype=np.float32)
    if not (gaps or openings or arc_gaps or clean_arcs or line_tips) or not (
        t_y_valid.any() and t_x_valid.any()
    ):
        return (
            torch.from_numpy(gap_np),
            torch.from_numpy(open_np),
            torch.from_numpy(chord_np),
            torch.from_numpy(tip_np),
            torch.from_numpy(arc_gap_np),
            torch.from_numpy(clean_arc_np),
        )
    vy_idx = np.flatnonzero(t_y_valid)
    vx_idx = np.flatnonzero(t_x_valid)
    y0, y1 = int(t_ys[vy_idx[0]]), int(t_ys[vy_idx[-1]])
    x0, x1 = int(t_xs[vx_idx[0]]), int(t_xs[vx_idx[-1]])
    bounds = (y0, y1, x0, x1, int(vy_idx[0]) - y0, int(vx_idx[0]) - x0)

    for ev in gaps:
        path = ev.path()
        _mark_window_coords(gap_np, path[1:-1], bounds)
        ring_pts = [path[0], path[-1]]
        for k in range(1, ev.length + 1):
            ring_pts.extend(ev.sides(k))
        _mark_window_coords(open_np, ring_pts, bounds)

    for ag in arc_gaps:
        _mark_window_coords(gap_np, ag.arc_path, bounds)
        _mark_window_coords(arc_gap_np, ag.arc_path, bounds)
        _mark_window_coords(open_np, (ag.anchor_a, ag.anchor_b, *ag.outer_path), bounds)
        _mark_window_coords(chord_np, ag.chord_path, bounds)

    for op in openings:
        _mark_window_coords(open_np, op.path()[1:-1], bounds)

    for ca in clean_arcs:
        _mark_window_coords(chord_np, ca.chord_path, bounds)
        _mark_window_coords(clean_arc_np, ca.arc_path, bounds)

    for tip in line_tips:
        _mark_window_coords(tip_np, tip.path()[1:-1], bounds)

    gap_active = gap_np > 0.5
    open_np[gap_active] = 0.0
    chord_np[gap_active] = 0.0
    tip_np[gap_active] = 0.0
    clean_arc_np[gap_active] = 0.0
    return (
        torch.from_numpy(gap_np),
        torch.from_numpy(open_np),
        torch.from_numpy(chord_np),
        torch.from_numpy(tip_np),
        torch.from_numpy(arc_gap_np),
        torch.from_numpy(clean_arc_np),
    )


def _build_selective_stroke_masks(
    gaps: tuple[Stroke, ...],
    openings: tuple[Stroke, ...],
    t_ys: np.ndarray,
    t_xs: np.ndarray,
    t_y_valid: np.ndarray,
    t_x_valid: np.ndarray,
    *,
    arc_gaps: tuple[ArcStroke, ...] = (),
    clean_arcs: tuple[ArcStroke, ...] = (),
    line_tips: tuple[Stroke, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build loss-only `(gap_mask, opening_mask, chord_mask, tip_mask)` on the valid target grid."""
    gap_m, open_m, chord_m, tip_m, _, _ = _build_selective_stroke_masks_v5(
        gaps,
        openings,
        t_ys,
        t_xs,
        t_y_valid,
        t_x_valid,
        arc_gaps=arc_gaps,
        clean_arcs=clean_arcs,
        line_tips=line_tips,
    )
    return gap_m, open_m, chord_m, tip_m


def _context_axis(
    length: int,
    input_size: int,
    target_size: int,
    *,
    anchor: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if length < target_size:
        origin = -((target_size - length) // 2)
    elif anchor is not None:
        lo = max(0, anchor - target_size + 1)
        hi = min(length - target_size, anchor)
        origin = randint(lo, hi) if lo <= hi else randint(0, length - target_size)
    else:
        origin = randint(0, length - target_size)
    coords = np.arange(input_size) + origin - (input_size - target_size) // 2
    return coords.clip(0, length - 1), (coords >= 0) & (coords < length)


def _reflect_context_axis(
    length: int,
    input_size: int,
    target_size: int,
    *,
    anchor: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample target origin matching tiled inference and reflect out-of-bounds context."""
    if length <= target_size:
        origin = 0
    elif anchor is not None:
        lo = max(0, anchor - target_size + 1)
        hi = min(length - target_size, anchor)
        origin = randint(lo, hi) if lo <= hi else randint(0, length - target_size)
    else:
        origin = randint(0, length - target_size)
    coords = np.arange(input_size) + origin - (input_size - target_size) // 2
    return reflect_coords(coords, length), (coords >= 0) & (coords < length)


def mcu_subwindow_bounds(coords: np.ndarray, limit: int) -> tuple[int, int]:
    """Compute a 16x16-MCU-aligned subwindow covering coords with >=20px blur+MCU halo."""
    c0 = max(0, ((int(coords.min()) - 20) // 16) * 16)
    c1 = min(limit, ((int(coords.max()) + 36) // 16) * 16)
    return c0, max(c0 + 1, c1)


@dataclass(slots=True)
class _DecodedWork:
    indices: np.ndarray
    palette: np.ndarray
    palette_f32: torch.Tensor
    transparent_index: int | None
    isolated_coords: np.ndarray
    visible_count: int
    visible_coords: np.ndarray | None
    unique_visible_colors: tuple[tuple[int, int, int], ...]
    exterior_bg_u8: np.ndarray | None = None

    def rgb(self, indices: np.ndarray) -> np.ndarray:
        rgb = self.palette[indices]
        if self.transparent_index is not None:
            rgb[indices == self.transparent_index] = 0
        return rgb

    @property
    def cache_bytes(self) -> int:
        vis_bytes = 0 if self.visible_coords is None else self.visible_coords.nbytes
        ext_bg_bytes = 0 if self.exterior_bg_u8 is None else self.exterior_bg_u8.nbytes
        return (
            self.indices.nbytes
            + self.palette.nbytes
            + self.palette_f32.nbytes
            + self.isolated_coords.nbytes
            + vis_bytes
            + ext_bg_bytes
            + 1024
        )


def _decode_work(path: Path) -> _DecodedWork:
    try:
        work = load_pixelart(str(path))
        colors = (
            get_builtin_palette(work.palette_id) if work.palette_mode == "builtin" else work.palette
        )
        palette = np.array([hex_to_rgb(color) for color in colors], dtype=np.uint8)
        if not work.indices.size or work.indices.min() < 0 or work.indices.max() >= len(palette):
            raise ValueError("Grid is empty or contains an index outside the work palette")
        transparent = work.transparent_index
        if transparent is not None and not (
            type(transparent) is int and 0 <= transparent < len(palette)
        ):
            raise ValueError("transparent_index is outside the work palette or is not an integer")
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc

    indices = np.ascontiguousarray(work.indices, dtype=_compact_index_dtype(len(palette)))
    isolated_coords = _isolated_coords_from_indices(indices, palette, transparent)
    if transparent is None:
        visible_coords = None
        visible_count = int(indices.size)
    else:
        visible_coords = np.argwhere(indices != transparent).astype(np.int32)
        visible_count = int(len(visible_coords))
    unique_visible_colors = _unique_visible_palette_tuples(palette, transparent)
    palette_f32 = torch.from_numpy(palette).to(torch.float32).div_(255.0)
    return _DecodedWork(
        indices=indices,
        palette=palette,
        palette_f32=palette_f32,
        transparent_index=transparent,
        isolated_coords=isolated_coords,
        visible_count=visible_count,
        visible_coords=visible_coords,
        unique_visible_colors=unique_visible_colors,
    )


def _file_signature(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class _WorkCache:
    def __init__(self, limit_bytes: int):
        self.limit_bytes = limit_bytes
        self._reset()

    def _reset(self) -> None:
        self._pid = os.getpid()
        self._lock = Lock()
        self._used_bytes = 0
        self._entries: OrderedDict[Path, tuple[tuple[int, ...], _DecodedWork]] = OrderedDict()

    def __reduce__(self):
        return type(self), (self.limit_bytes,)

    def load(self, path: Path) -> _DecodedWork:
        if not self.limit_bytes:
            return _decode_work(path)
        if self._pid != os.getpid():
            self._reset()
        with self._lock:
            return self._load_cached(path)

    def _load_cached(self, path: Path) -> _DecodedWork:
        signature = _file_signature(path)
        entry = self._entries.get(path)
        if entry is not None:
            cached_signature, cached_work = entry
            if cached_signature == signature:
                self._entries.move_to_end(path)
                return cached_work
            del self._entries[path]
            self._used_bytes -= cached_work.cache_bytes

        work = _decode_work(path)
        size = work.cache_bytes
        if size > self.limit_bytes or _file_signature(path) != signature:
            return work

        while self._used_bytes + size > self.limit_bytes:
            _, (_, oldest) = self._entries.popitem(last=False)
            self._used_bytes -= oldest.cache_bytes
        self._entries[path] = (signature, work)
        self._used_bytes += size
        return work

    def attach_exterior_bg(
        self, path: Path, work: _DecodedWork, ext_bg: np.ndarray
    ) -> np.ndarray:
        if not self.limit_bytes:
            return ext_bg
        if self._pid != os.getpid():
            self._reset()
            return ext_bg
        with self._lock:
            entry = self._entries.get(path)
            if entry is None or entry[1] is not work:
                return ext_bg
            if work.exterior_bg_u8 is not None:
                self._entries.move_to_end(path)
                return work.exterior_bg_u8
            extra = ext_bg.nbytes
            if work.cache_bytes + extra > self.limit_bytes:
                del self._entries[path]
                self._used_bytes -= work.cache_bytes
                return ext_bg
            work.exterior_bg_u8 = ext_bg
            self._used_bytes += extra
            self._entries.move_to_end(path)
            while self._used_bytes > self.limit_bytes:
                _, (_, oldest) = self._entries.popitem(last=False)
                self._used_bytes -= oldest.cache_bytes
            return ext_bg


def _sample_work_replacements(work: _DecodedWork) -> list[_PatchReplacement]:
    """Sample O(k) whole-work sparse pixel replacements without materializing full RGB."""
    target_count = sample_replacement_count(work.visible_count)
    if target_count <= 0:
        return []
    target_count = min(target_count, work.visible_count)
    _, width = work.indices.shape
    selected = sample(range(work.visible_count), k=target_count)
    replacements: list[_PatchReplacement] = []
    for flat_idx in selected:
        if work.visible_coords is None:
            ry, rx = divmod(flat_idx, width)
        else:
            ry = int(work.visible_coords[flat_idx, 0])
            rx = int(work.visible_coords[flat_idx, 1])
        slot = int(work.indices[ry, rx])
        orig = (
            int(work.palette[slot, 0]),
            int(work.palette[slot, 1]),
            int(work.palette[slot, 2]),
        )
        new_rgb, _ = choose_replacement_color(orig, work.unique_visible_colors, "mixed")
        replacements.append((ry, rx, new_rgb))
    return replacements


def _apply_patch_replacements(
    rgb: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
    valid: np.ndarray,
    transparent: int | None,
    replacements: Sequence[_PatchReplacement],
) -> np.ndarray:
    """Apply whole-work replacement coordinates solely to the cropped patch window."""
    context = rgb.copy()
    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    for ry, rx, new_rgb in replacements:
        if y_min <= ry <= y_max and x_min <= rx <= x_max:
            y_hits = np.flatnonzero(ys == ry)
            x_hits = np.flatnonzero(xs == rx)
            if y_hits.size and x_hits.size:
                context[np.ix_(y_hits, x_hits)] = new_rgb
    if transparent is not None:
        context[~valid] = 0
    return context


class IndexedPixelartDataset(Dataset):
    """Sample one work, then one clean logical target and its surrounding degraded RGB context."""

    def __init__(self, config: DatasetConfig, degradation_config: DegradationConfig):
        self.input_size = config.input_size
        self.target_size = config.target_size
        if not 0 < self.target_size <= self.input_size:
            raise ValueError("Expected 0 < target_size <= input_size")
        self.epoch_length = config.epoch_length
        self.pipeline = DegradationPipeline(degradation_config)
        cache_mib = getattr(config, "pixelart_cache_mib", DatasetConfig.pixelart_cache_mib)
        if type(cache_mib) is not int or cache_mib < 0:
            raise ValueError("pixelart_cache_mib must be a nonnegative integer")
        self._cache = _WorkCache(cache_mib * 1024**2)
        manifest_path = getattr(config, "manifest_path", None)
        self.image_paths, self.image_pools = resolve_pixelart_sources_with_pools(
            config.data_dir, manifest_path=manifest_path
        )
        self.stroke_ids = None
        self._configure_pools(config)
        if not self.image_paths:
            source_desc = manifest_path or config.data_dir
            raise ValueError(f"No .pixelart works found in {source_desc}")
        self._return_candidate_palette = False
        self._selective_refiner_mode = False
        self._candidate_palette_size = 64
        self._gap_anchor_prob = 0.0
        self._opening_anchor_prob = 0.0
        self._arc_anchor_share = 0.35
        self._emit_v6_masks = False
        self._teacher_cache: Any = None
        self._teacher_mix_prob = 0.38

    def _configure_pools(self, config: DatasetConfig) -> None:
        self._art_v4_pool_prob = float(getattr(config, "art_v4_pool_prob", ART_V4_POOL_PROB))
        self._fonts_ui_pool_prob = float(getattr(config, "fonts_ui_pool_prob", 0.0))
        self._portraits_micro_pool_prob = float(
            getattr(config, "portraits_micro_pool_prob", 0.0)
        )
        self._complex_silhouettes_pool_prob = float(
            getattr(config, "complex_silhouettes_pool_prob", 0.0)
        )
        self._art_pool_paths = []
        self._fonts_ui_pool_paths = []
        self._portraits_micro_pool_paths = []
        self._complex_silhouettes_pool_paths = []
        self._base_pool_paths = []
        extra_buckets: dict[str, list[Path]] = {}
        if self._fonts_ui_pool_prob:
            extra_buckets[FONTS_UI_POOL_NAME] = self._fonts_ui_pool_paths
        if self._portraits_micro_pool_prob:
            extra_buckets[PORTRAITS_MICRO_POOL_NAME] = self._portraits_micro_pool_paths
        if self._complex_silhouettes_pool_prob:
            extra_buckets[COMPLEX_SILHOUETTES_POOL_NAME] = self._complex_silhouettes_pool_paths

        for path, pool in zip(self.image_paths, self.image_pools, strict=True):
            if pool == ART_V4_POOL_NAME:
                self._art_pool_paths.append(path)
            elif pool in extra_buckets:
                extra_buckets[pool].append(path)
            else:
                self._base_pool_paths.append(path)

        if extra_buckets:
            self._validate_active_pools(extra_buckets)

    def _validate_active_pools(self, extra_buckets: dict[str, list[Path]]) -> None:
        active_label = ", ".join(extra_buckets.keys())
        if not self._base_pool_paths:
            raise ValueError(f"{active_label} sampling requires labeled base/ordinary works")
        for pool_name, paths in extra_buckets.items():
            if not paths:
                raise ValueError(f"{pool_name} sampling requires labeled {pool_name} works")
        if self._art_v4_pool_prob and not self._art_pool_paths:
            raise ValueError(f"{active_label} sampling with positive art_v4 probability requires Art")
        if len(set(self.image_paths)) != len(self.image_paths):
            raise ValueError(f"{active_label} sampling requires unique work paths")

    def enable_candidate_palette(self, palette_size: int = 64) -> None:
        self._return_candidate_palette = True
        self._candidate_palette_size = int(palette_size)

    def enable_selective_refiner(
        self,
        palette_size: int = 64,
        *,
        gap_anchor_prob: float = 0.0,
        opening_anchor_prob: float = 0.0,
        arc_anchor_share: float = 0.35,
        emit_v6_masks: bool = False,
    ) -> None:
        self._return_candidate_palette = True
        self._selective_refiner_mode = True
        self._candidate_palette_size = int(palette_size)
        self._gap_anchor_prob = float(gap_anchor_prob)
        self._opening_anchor_prob = float(opening_anchor_prob)
        self._arc_anchor_share = float(arc_anchor_share)
        self._emit_v6_masks = bool(emit_v6_masks)

    def set_pass1_teacher_cache(self, cache: Any, *, real_mix_prob: float = 0.38) -> None:
        self._teacher_cache = cache
        self._teacher_mix_prob = float(real_mix_prob)

    def _get_exterior_bg_u8(self, path: Path, work: _DecodedWork) -> np.ndarray:
        cached = work.exterior_bg_u8
        if cached is not None:
            return cached
        ext_bg = detect_exterior_background_mask(work.rgb(work.indices)).astype(np.uint8)
        return self._cache.attach_exterior_bg(path, work, ext_bg)

    def __len__(self) -> int:
        return self.epoch_length

    def _select_selective_anchor(self, entry: Any) -> tuple[int, int] | None:
        draw = random()
        arc_gaps = getattr(entry, "arc_gaps", ())
        if (entry.gaps or arc_gaps) and draw < self._gap_anchor_prob:
            if arc_gaps and (not entry.gaps or random() < self._arc_anchor_share):
                ag = choice(arc_gaps)
                return ag.arc_path[len(ag.arc_path) // 2]
            ev = choice(entry.gaps)
            return ev.at((ev.length + 1) // 2)
        if draw >= self._gap_anchor_prob + self._opening_anchor_prob:
            return None
        prot_centers: list[tuple[int, int]] = []
        if entry.openings:
            op = choice(entry.openings)
            prot_centers.append(op.at((op.length + 1) // 2))
        line_tips = getattr(entry, "line_tips", ())
        if line_tips:
            prot_centers.append(choice(line_tips).at(1))
        clean_arcs = getattr(entry, "clean_arcs", ())
        if clean_arcs:
            ca = choice(clean_arcs)
            prot_centers.append(ca.chord_path[len(ca.chord_path) // 2])
        return choice(prot_centers) if prot_centers else None

    def _select_patch_anchor(
        self, work: _DecodedWork, path: Path | None = None
    ) -> tuple[list[_PatchReplacement] | None, int | None, int | None]:
        if (
            self._selective_refiner_mode
            and path is not None
            and self._teacher_cache is not None
            and (self._gap_anchor_prob > 0.0 or self._opening_anchor_prob > 0.0)
        ):
            entry = self._teacher_cache.get_selective_entry(path)
            anchor = self._select_selective_anchor(entry) if entry is not None else None
            if anchor is not None:
                return None, anchor[0], anchor[1]

        sparse_prob = self.pipeline.sparse_replacement_prob()
        if sparse_prob > 0.0 and random() < sparse_prob:
            replacements = _sample_work_replacements(work)
            if replacements:
                if random() < SPARSE_REPLACEMENT_ANCHOR_PROB:
                    ry, rx, _ = choice(replacements)
                    return replacements, ry, rx
                return replacements, None, None
        elif (
            self.pipeline.uses_detail_oversampling()
            and len(work.isolated_coords) > 0
            and random() < DETAIL_OVERSAMPLE_PROB
        ):
            chosen_idx = randint(0, len(work.isolated_coords) - 1)
            return (
                None,
                int(work.isolated_coords[chosen_idx, 0]),
                int(work.isolated_coords[chosen_idx, 1]),
            )
        return None, None, None

    def _render_reflect_mcu_tensor(
        self,
        work: _DecodedWork,
        rgb: np.ndarray,
        ys: np.ndarray,
        xs: np.ndarray,
        replacements: list[_PatchReplacement] | None,
    ) -> torch.Tensor:
        if replacements is not None:
            all_valid = np.ones((len(ys), len(xs)), dtype=bool)
            context = _apply_patch_replacements(rgb, ys, xs, all_valid, None, replacements)
            return _hwc_uint8_to_tensor(context)
        if not self.pipeline.cfg.enabled:
            return _hwc_uint8_to_tensor(rgb)
        height, width = work.indices.shape
        reduced_size = self.pipeline.sample_rescale_size((width, height))
        if reduced_size is not None:
            original = Image.fromarray(work.rgb(work.indices))
            resampled = self.pipeline.degrade_rescaled_work(
                bilinear_round_trip(original, reduced_size)
            )
            context = np.asarray(resampled)[np.ix_(ys, xs)].copy()
            return _hwc_uint8_to_tensor(context)
        cy0, cy1 = mcu_subwindow_bounds(ys, height)
        cx0, cx1 = mcu_subwindow_bounds(xs, width)
        sub_rgb = work.rgb(work.indices[cy0:cy1, cx0:cx1].copy())
        degraded_sub = np.asarray(self.pipeline.apply_local(Image.fromarray(sub_rgb)))
        context = degraded_sub[np.ix_(ys - cy0, xs - cx0)].copy()
        return _hwc_uint8_to_tensor(context)

    def _render_global_conditioned_patch(
        self,
        path: Path,
        work: _DecodedWork,
        ys: np.ndarray,
        xs: np.ndarray,
        replacements: list[_PatchReplacement] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Render input tile and (K, 5) global-conditioned Stage 8.2 candidate palette."""
        teacher_entry = (
            self._teacher_cache.get(path)
            if (self._teacher_cache is not None and random() < self._teacher_mix_prob)
            else None
        )
        if teacher_entry is not None:
            pass1_u8, global_pal = teacher_entry
            patch_u8 = pass1_u8[np.ix_(ys, xs)].copy()
            use_global = None if random() < GLOBAL_PALETTE_DROPOUT_PROB else global_pal
            cand_np = build_single_tile_stage82_palette(
                patch_u8,
                palette_size=self._candidate_palette_size,
                global_palette=use_global,
            )
            return _hwc_uint8_to_tensor(patch_u8), torch.from_numpy(cand_np)

        full_rgb = work.rgb(work.indices)
        if replacements is not None:
            full_deg = full_rgb.copy()
            for ry, rx, new_rgb in replacements:
                full_deg[ry, rx] = new_rgb
        elif not self.pipeline.cfg.enabled:
            full_deg = full_rgb
        else:
            full_deg = np.asarray(
                self.pipeline.apply(Image.fromarray(full_rgb, mode="RGB")), dtype=np.uint8
            )

        patch_u8 = full_deg[np.ix_(ys, xs)].copy()
        use_global = (
            None
            if random() < GLOBAL_PALETTE_DROPOUT_PROB
            else extract_global_canvas_palette(full_deg)
        )
        cand_np = build_single_tile_stage82_palette(
            patch_u8,
            palette_size=self._candidate_palette_size,
            global_palette=use_global,
        )
        return _hwc_uint8_to_tensor(patch_u8), torch.from_numpy(cand_np)

    def _render_selective_refiner_patch(
        self,
        path: Path,
        work: _DecodedWork,
        ys: np.ndarray,
        xs: np.ndarray,
        replacements: list[_PatchReplacement] | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        np.ndarray,
        torch.Tensor,
        torch.Tensor,
        tuple[Stroke, ...],
        tuple[Stroke, ...],
        tuple[ArcStroke, ...],
        tuple[ArcStroke, ...],
        tuple[Stroke, ...],
        float,
        bool,
        np.ndarray | None,
        np.ndarray | None,
    ]:
        """Return the paired crop, masks, palettes, diagnostic events, and mode metadata."""
        entry = (
            self._teacher_cache.get_selective_entry(path)
            if (self._teacher_cache is not None and random() < self._teacher_mix_prob)
            else None
        )
        if entry is not None:
            f_raw_u8 = entry.pass1_u8[np.ix_(ys, xs)].copy()
            source_u8 = entry.source_u8[np.ix_(ys, xs)].copy()
            vis_full_u8 = entry.visible_u8[np.ix_(ys, xs)].copy()
            bleed_u8 = getattr(entry, "bleed_mask_u8", None)
            split_u8 = getattr(entry, "bridge_split_mask_u8", None)
            dither_u8 = getattr(entry, "dither_mask_u8", None)
            isthmus_u8 = getattr(entry, "isthmus_mask_u8", None)
            bleed_crop = bleed_u8[np.ix_(ys, xs)].copy() if bleed_u8 is not None else None
            split_crop = split_u8[np.ix_(ys, xs)].copy() if split_u8 is not None else None
            dither_crop = dither_u8[np.ix_(ys, xs)].copy() if dither_u8 is not None else None
            isthmus_crop = isthmus_u8[np.ix_(ys, xs)].copy() if isthmus_u8 is not None else None
            use_global = None if random() < GLOBAL_PALETTE_DROPOUT_PROB else entry.global_palette
            cand_np = build_single_tile_stage82_palette(
                f_raw_u8,
                palette_size=self._candidate_palette_size,
                global_palette=use_global,
            )
            return (
                _hwc_uint8_to_tensor(f_raw_u8),
                _hwc_uint8_to_tensor(source_u8),
                vis_full_u8,
                torch.from_numpy(cand_np),
                entry.target_palette_f32.clone(),
                entry.gaps,
                getattr(entry, "openings", ()),
                getattr(entry, "arc_gaps", ()),
                getattr(entry, "clean_arcs", ()),
                getattr(entry, "line_tips", ()),
                float(getattr(entry, "refine_mode", 0.0)),
                bool(getattr(entry, "is_clean_source", False)),
                bleed_crop,
                split_crop,
                dither_crop,
                isthmus_crop,
            )

        full_rgb = work.rgb(work.indices)
        refine_mode = 0.0
        is_clean_source = False
        bleed_full: np.ndarray | None = None
        split_full: np.ndarray | None = None
        dither_full: np.ndarray | None = None
        isthmus_full: np.ndarray | None = None
        if replacements is not None:
            full_deg = full_rgb.copy()
            for ry, rx, new_rgb in replacements:
                full_deg[ry, rx] = new_rgb
        elif not self.pipeline.cfg.enabled:
            full_deg = full_rgb
            is_clean_source = True
        else:
            deg_img, refine_mode, is_clean_source, bleed_full, split_full, dither_full, isthmus_full = (
                self.pipeline.apply_with_stage12_masks(Image.fromarray(full_rgb, mode="RGB"))
            )
            full_deg = np.asarray(deg_img, dtype=np.uint8)
        patch_u8 = full_deg[np.ix_(ys, xs)].copy()
        bleed_crop = (
            bleed_full[np.ix_(ys, xs)].astype(np.uint8, copy=True)
            if bleed_full is not None
            else None
        )
        split_crop = (
            split_full[np.ix_(ys, xs)].astype(np.uint8, copy=True)
            if split_full is not None
            else None
        )
        dither_crop = (
            dither_full[np.ix_(ys, xs)].astype(np.uint8, copy=True)
            if dither_full is not None
            else None
        )
        isthmus_crop = (
            isthmus_full[np.ix_(ys, xs)].astype(np.uint8, copy=True)
            if isthmus_full is not None
            else None
        )
        if work.transparent_index is None:
            vis_full_u8 = np.ones((len(ys), len(xs)), dtype=np.uint8)
            vis_pal = work.palette
        else:
            vis_full_u8 = (work.indices[np.ix_(ys, xs)] != work.transparent_index).astype(np.uint8)
            keep = np.arange(len(work.palette)) != work.transparent_index
            vis_pal = work.palette[keep] if keep.any() else work.palette[:1]
        use_global = (
            None
            if random() < GLOBAL_PALETTE_DROPOUT_PROB
            else extract_global_canvas_palette(full_deg)
        )
        cand_np = build_single_tile_stage82_palette(
            patch_u8,
            palette_size=self._candidate_palette_size,
            global_palette=use_global,
        )
        target_pal = torch.from_numpy(np.ascontiguousarray(vis_pal)).to(torch.float32).div_(255.0)
        patch_t = _hwc_uint8_to_tensor(patch_u8)
        return (
            patch_t,
            patch_t.clone(),
            vis_full_u8,
            torch.from_numpy(cand_np),
            target_pal,
            (),
            (),
            (),
            (),
            (),
            float(refine_mode),
            bool(is_clean_source),
            bleed_crop,
            split_crop,
            dither_crop,
            isthmus_crop,
        )

    def _render_input_tensor(
        self,
        work: _DecodedWork,
        rgb: np.ndarray,
        ys: np.ndarray,
        xs: np.ndarray,
        valid: np.ndarray,
        replacements: list[_PatchReplacement] | None,
    ) -> torch.Tensor:
        if self.pipeline.uses_reflect_mcu_context():
            return self._render_reflect_mcu_tensor(work, rgb, ys, xs, replacements)
        transparent = work.transparent_index
        if replacements is not None:
            context = _apply_patch_replacements(rgb, ys, xs, valid, transparent, replacements)
            return _hwc_uint8_to_tensor(context)
        if not self.pipeline.cfg.enabled:
            return _hwc_uint8_to_tensor(rgb)
        height, width = work.indices.shape
        reduced_size = self.pipeline.sample_rescale_size((width, height))
        if reduced_size is None:
            degraded = self.pipeline.apply_local(Image.fromarray(rgb))
            return F.to_tensor(degraded).float()
        original = Image.fromarray(work.rgb(work.indices))
        resampled = bilinear_round_trip(original, reduced_size)
        context = np.asarray(resampled)[np.ix_(ys, xs)].copy()
        if transparent is not None:
            context[~valid] = 0
        return _hwc_uint8_to_tensor(context)

    def enable_stroke_metadata(self) -> None:
        self.stroke_ids = {
            path: (i, int(pool == ART_V4_POOL_NAME))
            for i, (path, pool) in enumerate(zip(self.image_paths, self.image_pools, strict=True))
        }

    def _choose_work(self) -> Path:
        # Keep the previous number and order of RNG calls when extra pools are off.
        has_extra = bool(
            self._fonts_ui_pool_paths
            or self._portraits_micro_pool_paths
            or self._complex_silhouettes_pool_paths
        )
        if not has_extra and not (self._art_pool_paths and self._base_pool_paths):
            return choice(self.image_paths)
        draw = random()
        threshold = self._art_v4_pool_prob
        if draw < threshold:
            return choice(self._art_pool_paths)
        threshold += self._fonts_ui_pool_prob
        if draw < threshold:
            return choice(self._fonts_ui_pool_paths)
        threshold += self._portraits_micro_pool_prob
        if draw < threshold:
            return choice(self._portraits_micro_pool_paths)
        threshold += self._complex_silhouettes_pool_prob
        if draw < threshold:
            return choice(self._complex_silhouettes_pool_paths)
        return choice(self._base_pool_paths)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if not -len(self) <= idx < len(self):
            raise IndexError(idx)
        chosen_path = self._choose_work()
        work = self._cache.load(chosen_path)
        height, width = work.indices.shape
        transparent = work.transparent_index

        replacements, anchor_y, anchor_x = self._select_patch_anchor(work, path=chosen_path)
        use_reflect = self.pipeline.uses_reflect_mcu_context()
        axis_fn = _reflect_context_axis if use_reflect else _context_axis
        ys, y_valid = axis_fn(height, self.input_size, self.target_size, anchor=anchor_y)
        xs, x_valid = axis_fn(width, self.input_size, self.target_size, anchor=anchor_x)
        indices = work.indices[np.ix_(ys, xs)].copy()
        valid = y_valid[:, None] & x_valid
        if transparent is not None and not use_reflect:
            indices[~valid] = transparent
        rgb = work.rgb(indices)

        cand_palette: torch.Tensor | None = None
        source_rgb: torch.Tensor | None = None
        vis_full_u8: np.ndarray | None = None
        target_palette: torch.Tensor | None = None
        gaps: tuple[Stroke, ...] = ()
        openings: tuple[Stroke, ...] = ()
        arc_gaps: tuple[ArcStroke, ...] = ()
        clean_arcs: tuple[ArcStroke, ...] = ()
        line_tips: tuple[Stroke, ...] = ()
        refine_mode = 0.0
        is_clean_source = False
        bleed_crop_u8: np.ndarray | None = None
        split_crop_u8: np.ndarray | None = None
        dither_crop_u8: np.ndarray | None = None
        isthmus_crop_u8: np.ndarray | None = None
        if self._selective_refiner_mode:
            (
                input_rgb,
                source_rgb,
                vis_full_u8,
                cand_palette,
                target_palette,
                gaps,
                openings,
                arc_gaps,
                clean_arcs,
                line_tips,
                refine_mode,
                is_clean_source,
                bleed_crop_u8,
                split_crop_u8,
                dither_crop_u8,
                isthmus_crop_u8,
            ) = self._render_selective_refiner_patch(chosen_path, work, ys, xs, replacements)
        elif self._return_candidate_palette:
            input_rgb, cand_palette = self._render_global_conditioned_patch(
                chosen_path, work, ys, xs, replacements
            )
        else:
            input_rgb = self._render_input_tensor(work, rgb, ys, xs, valid, replacements)

        start = (self.input_size - self.target_size) // 2
        center = slice(start, start + self.target_size)
        labels = torch.from_numpy(indices[center, center].astype(np.int64))
        transparent_index = -1 if transparent is None else transparent
        result = {
            "input_rgb": input_rgb,
            "target_rgb": _hwc_uint8_to_tensor(rgb[center, center]),
            "target_indices": labels,
            "palette": work.palette_f32.clone(),
            "transparent_mask": labels == transparent_index,
            "transparent_index": torch.tensor(transparent_index, dtype=torch.long),
            "valid_mask": torch.from_numpy(valid[center, center].copy()),
        }
        if self.stroke_ids is not None:
            # Manifest ordinals survive anonymisation on the training host.
            work_id, art = self.stroke_ids[chosen_path]
            result["stroke_meta"] = torch.tensor(
                [work_id, art, int(ys[start]), int(xs[start])], dtype=torch.long
            )
        if cand_palette is not None:
            result["candidate_palette"] = cand_palette
        if self._selective_refiner_mode:
            assert source_rgb is not None and vis_full_u8 is not None and target_palette is not None
            vis_target = (valid[center, center] & (vis_full_u8[center, center] > 0)).astype(
                np.float32
            )
            t_ys = ys[center]
            t_xs = xs[center]
            t_yv = y_valid[center]
            t_xv = x_valid[center]
            (
                gap_mask,
                opening_mask,
                chord_mask,
                tip_mask,
                arc_gap_mask,
                clean_arc_mask,
            ) = _build_selective_stroke_masks_v5(
                gaps,
                openings,
                t_ys,
                t_xs,
                t_yv,
                t_xv,
                arc_gaps=arc_gaps,
                clean_arcs=clean_arcs,
                line_tips=line_tips,
            )
            result["f_raw"] = input_rgb
            result["source_rgb"] = source_rgb
            result["visible_full"] = torch.from_numpy(vis_full_u8.astype(np.float32)).unsqueeze(0)
            result["visible_target"] = torch.from_numpy(vis_target).unsqueeze(0)
            result["target_palette"] = target_palette
            result["gap_mask"] = gap_mask
            result["opening_mask"] = opening_mask
            result["chord_mask"] = chord_mask
            result["tip_mask"] = tip_mask
            result["arc_gap_mask"] = arc_gap_mask
            result["clean_arc_mask"] = clean_arc_mask
            result["refine_mode"] = torch.tensor(float(refine_mode), dtype=torch.float32)
            result["is_clean_source"] = torch.tensor(
                1.0 if is_clean_source else 0.0, dtype=torch.float32
            )
            result["sampled_gaps"] = _sampled_gaps(gaps, t_ys[t_yv], t_xs[t_xv])
            result["sampled_arc_gaps"] = _sampled_arc_gaps(arc_gaps, t_ys[t_yv], t_xs[t_xv])
            if self._emit_v6_masks:
                t_valid = valid[center, center]
                bleed_t = (
                    (t_valid & (bleed_crop_u8[center, center] > 0)).astype(np.float32)
                    if bleed_crop_u8 is not None
                    else np.zeros((self.target_size, self.target_size), dtype=np.float32)
                )
                split_t = (
                    (t_valid & (split_crop_u8[center, center] > 0)).astype(np.float32)
                    if split_crop_u8 is not None
                    else np.zeros((self.target_size, self.target_size), dtype=np.float32)
                )
                ext_bg_full = self._get_exterior_bg_u8(chosen_path, work)
                ext_bg_crop = ext_bg_full[np.ix_(ys[center], xs[center])]
                ext_bg_t = (t_valid & (ext_bg_crop > 0)).astype(np.float32)
                dither_t = (
                    (t_valid & (dither_crop_u8[center, center] > 0)).astype(np.float32)
                    if dither_crop_u8 is not None
                    else np.zeros((self.target_size, self.target_size), dtype=np.float32)
                )
                isthmus_t = (
                    (t_valid & (isthmus_crop_u8[center, center] > 0)).astype(np.float32)
                    if isthmus_crop_u8 is not None
                    else np.zeros((self.target_size, self.target_size), dtype=np.float32)
                )
                result["bleed_mask"] = torch.from_numpy(bleed_t).unsqueeze(0)
                result["bridge_split_mask"] = torch.from_numpy(split_t).unsqueeze(0)
                result["exterior_bg_mask"] = torch.from_numpy(ext_bg_t).unsqueeze(0)
                result["dither_mask"] = torch.from_numpy(dither_t).unsqueeze(0)
                result["isthmus_mask"] = torch.from_numpy(isthmus_t).unsqueeze(0)
        return result


def collate_indexed_patches(samples: Sequence[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Stack patches and pad only the palettes, keeping each work's local labels intact."""
    palettes = [sample["palette"] for sample in samples]
    batch = default_collate(
        [{k: v for k, v in sample.items() if k != "palette"} for sample in samples]
    )
    batch["palette"] = pad_sequence(palettes, batch_first=True)
    lengths = torch.tensor([len(palette) for palette in palettes])
    batch["palette_mask"] = torch.arange(batch["palette"].size(1)) < lengths[:, None]
    return batch
