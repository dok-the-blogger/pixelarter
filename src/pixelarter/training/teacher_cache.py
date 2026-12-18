"""
In-memory full-canvas Pass-1 teacher cache for Pass-2 distillation and Stage 9 selective refinement.

- Stage 8.2 (`palette_refiner_cnn`): runs tiled Pass-1 inference on full training works
  (`pseudo_pixelart_v2` degraded + clean 1x) and precomputes each restored canvas's
  `GlobalCanvasPalette`.
- Stage 9 (`selective_multiscale_refiner_cnn`): runs a frozen Pass-1 teacher (such as
  `stage87-v5-fonts05`, `UnifiedPaletteCNN 128x16` via `infer_full_canvas`) on degraded works
  with optional event-normalized stroke-gap corruption and natural protected-opening mining,
  retaining paired `(source_u8, pass1_u8, global_pal, visible_u8, target_palette_f32, gaps, openings)`.
  Here `global_pal` is extracted strictly from `pass1_u8` (`F_raw`), while `target_palette_f32`,
  `gaps`, and `openings` are loss/sampler-only and never passed into the student model.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from ..config import DegradationConfig, ModelConfig
from ..data.degradations import DegradationPipeline
from ..data.indexed import _decode_work
from ..data.strokes import (
    ArcStroke,
    Stroke,
    StrokeGrid,
    arc_candidates,
    corrupt_arcs,
    corrupt_strokes,
    protected_line_tips,
    protected_openings,
)
from ..inference.checkpoint import load_checkpoint
from ..models.factory import build_model, canonical_model_name
from ..models.palette_refiner import GlobalCanvasPalette, extract_global_canvas_palette
from .progress import report_progress

PASS1_TEACHER_ARCHS = frozenset(
    {
        "residual_cnn",
        "context_residual_cnn",
        "gated_residual_cnn",
        "polished_gated_cnn",
        "unified_palette_cnn",
    }
)

PASS2_STUDENT_ARCHS = frozenset(
    {
        "palette_refiner_cnn",
        "selective_multiscale_refiner_cnn",
    }
)


@dataclass(slots=True)
class SelectiveTeacherEntry:
    """Paired full-canvas Stage 9 Pass-1 teacher snapshot for one training work."""

    source_u8: np.ndarray
    pass1_u8: np.ndarray
    global_palette: GlobalCanvasPalette
    visible_u8: np.ndarray
    target_palette_f32: torch.Tensor
    gaps: tuple[Stroke, ...] = ()
    openings: tuple[Stroke, ...] = ()
    arc_gaps: tuple[ArcStroke, ...] = ()
    clean_arcs: tuple[ArcStroke, ...] = ()
    line_tips: tuple[Stroke, ...] = ()
    refine_mode: float = 0.0
    is_clean_source: bool = False


def _extract_saved_model_dict(checkpoint: dict) -> tuple[dict | None, dict | None]:
    saved = checkpoint.get("config")
    if is_dataclass(saved):
        saved = asdict(saved)
    if not isinstance(saved, dict):
        return None, None
    model_dict = saved.get("model")
    dataset_dict = saved.get("dataset")
    return (
        model_dict if isinstance(model_dict, dict) else None,
        dataset_dict if isinstance(dataset_dict, dict) else None,
    )


def is_pass1_teacher_checkpoint(checkpoint: dict, student_model_name: str) -> bool:
    """Return True when `checkpoint` is a Pass-1 teacher for a supported Pass-2 student."""
    try:
        student_arch = canonical_model_name(student_model_name)
    except ValueError:
        return False
    if student_arch not in PASS2_STUDENT_ARCHS:
        return False
    model_dict, _ = _extract_saved_model_dict(checkpoint)
    if not model_dict or "name" not in model_dict:
        return False
    try:
        teacher_arch = canonical_model_name(str(model_dict["name"]))
    except ValueError:
        return False
    return teacher_arch in PASS1_TEACHER_ARCHS


def load_pass1_teacher(
    checkpoint_path: str | Path,
    *,
    default_input_size: int = 64,
    default_target_size: int = 16,
) -> tuple[nn.Module, int, int]:
    """Instantiate and load a frozen Pass-1 teacher model from `checkpoint_path`."""
    checkpoint = load_checkpoint(checkpoint_path)
    model_dict, dataset_dict = _extract_saved_model_dict(checkpoint)
    if not model_dict:
        raise ValueError(f"Pass-1 teacher checkpoint {checkpoint_path} lacks saved model config")
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Pass-1 teacher checkpoint {checkpoint_path} lacks model_state_dict")

    teacher = build_model(ModelConfig(**model_dict))
    teacher.load_state_dict(state, strict=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    in_size = (
        int(dataset_dict.get("input_size", default_input_size))
        if dataset_dict
        else default_input_size
    )
    tgt_size = (
        int(dataset_dict.get("target_size", default_target_size))
        if dataset_dict
        else default_target_size
    )
    return teacher, in_size, tgt_size


@torch.inference_mode()
def infer_pass1_canvas_u8(
    teacher: nn.Module,
    image_u8: np.ndarray,
    *,
    window: int = 64,
    target: int = 16,
    device: torch.device,
    batch_size: int = 64,
    amp_dtype: torch.dtype | None = None,
) -> np.ndarray:
    """Run tiled Pass-1 inference matching LabRunner/Space reflect padding and 8-bit output."""
    use_amp = amp_dtype is not None and device.type == "cuda"
    if bool(getattr(teacher, "uses_global_canvas_palette", False)) and callable(
        getattr(teacher, "infer_full_canvas", None)
    ):
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            return teacher.infer_full_canvas(
                image_u8,
                window=window,
                target=target,
                device=device,
                batch_size=batch_size,
            )

    height, width = image_u8.shape[:2]
    before = (window - target) // 2
    after = window - target - before
    padded = np.pad(
        image_u8,
        ((before, after + (-height) % target), (before, after + (-width) % target), (0, 0)),
        mode="reflect",
    )
    tensor = torch.from_numpy(padded).permute(2, 0, 1).contiguous().float().div_(255.0)
    coords = [(y, x) for y in range(0, height, target) for x in range(0, width, target)]
    canvas = torch.empty((3, height, width), dtype=torch.float32)
    uses_polish = bool(getattr(teacher, "supports_polish_strength", False))

    for start in range(0, len(coords), batch_size):
        batch = coords[start : start + batch_size]
        tiles = torch.stack([tensor[:, y : y + window, x : x + window] for y, x in batch]).to(
            device
        )
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            preds = teacher(tiles, polish_strength=1.0) if uses_polish else teacher(tiles)
        preds_f = preds.float().cpu()
        top = (preds_f.shape[-2] - target) // 2
        left = (preds_f.shape[-1] - target) // 2
        for pred, (y, x) in zip(preds_f, batch, strict=True):
            h_tile, w_tile = min(target, height - y), min(target, width - x)
            canvas[:, y : y + h_tile, x : x + w_tile] = pred[
                :, top : top + h_tile, left : left + w_tile
            ]

    scaled = canvas.clamp_(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


def _load_clean_work_full(path: Path) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Return `(clean_u8, visible_u8, target_palette_f32)` preserving canonical palette order."""
    if path.suffix.lower() == ".pixelart":
        work = _decode_work(path)
        clean_u8 = work.rgb(work.indices)
        if work.transparent_index is None:
            visible_u8 = np.ones(work.indices.shape, dtype=np.uint8)
        else:
            visible_u8 = (work.indices != work.transparent_index).astype(np.uint8)
        # Match Lab: only visible slots actually used, in slot order; duplicates
        # are equivalent and their first occurrence determines tie-breaking.
        used = np.unique(work.indices[visible_u8 != 0])
        vis_pal = work.palette[used] if len(used) else work.palette[:1]
        _, first = np.unique(vis_pal, axis=0, return_index=True)
        vis_pal = vis_pal[np.sort(first)]
        target_pal = torch.from_numpy(np.ascontiguousarray(vis_pal)).to(torch.float32).div_(255.0)
        return clean_u8, visible_u8, target_pal
    with Image.open(path) as img:
        clean_u8 = np.ascontiguousarray(img.convert("RGB"), dtype=np.uint8)
    visible_u8 = np.ones(clean_u8.shape[:2], dtype=np.uint8)
    flat = clean_u8.reshape(-1, 3)
    packed = (
        (flat[:, 0].astype(np.int32) << 16)
        | (flat[:, 1].astype(np.int32) << 8)
        | flat[:, 2].astype(np.int32)
    )
    _, first_idx = np.unique(packed, return_index=True)
    first_idx.sort()
    target_pal = (
        torch.from_numpy(np.ascontiguousarray(flat[first_idx])).to(torch.float32).div_(255.0)
    )
    return clean_u8, visible_u8, target_pal


class Pass1TeacherCache:
    """Cached full-canvas Pass-1 teacher outputs + GlobalCanvasPalette across training works."""

    def __init__(
        self,
        teacher: nn.Module,
        image_paths: list[Path],
        *,
        window: int = 64,
        target: int = 16,
        clean_teacher_prob: float = 0.16,
        tile_batch_size: int = 64,
        degradation_config: DegradationConfig | None = None,
        include_source: bool = False,
        stroke_gap_prob: float = 0.0,
        stroke_long_prob: float = 0.5,
        stroke_gap_limit: int = 3,
        collect_protected_openings: bool = False,
        max_protected_openings: int = 24,
        arc_gap_prob: float = 0.0,
        arc_gap_limit: int = 3,
        arc_lengths: tuple[int, ...] = (1, 2, 3),
        include_corner_arcs: bool = False,
        pre_degrade_strokes: bool = False,
        collect_clean_arcs: bool = False,
        max_clean_arcs: int = 24,
        collect_line_tips: bool = False,
        max_line_tips: int = 32,
        seed: int | None = None,
    ) -> None:
        self.teacher = teacher.cpu().eval()
        self.image_paths = list(image_paths)
        self.window = int(window)
        self.target = int(target)
        self.clean_teacher_prob = float(clean_teacher_prob)
        self.tile_batch_size = int(tile_batch_size)
        self.include_source = bool(include_source)
        self.stroke_gap_prob = float(stroke_gap_prob)
        self.stroke_long_prob = float(stroke_long_prob)
        self.stroke_gap_limit = int(stroke_gap_limit)
        self.collect_protected_openings = bool(collect_protected_openings)
        self.max_protected_openings = int(max_protected_openings)
        self.arc_gap_prob = float(arc_gap_prob)
        self.arc_gap_limit = int(arc_gap_limit)
        self.arc_lengths = tuple(int(x) for x in arc_lengths)
        self.include_corner_arcs = bool(include_corner_arcs)
        self.pre_degrade_strokes = bool(pre_degrade_strokes)
        self.collect_clean_arcs = bool(collect_clean_arcs)
        self.max_clean_arcs = int(max_clean_arcs)
        self.collect_line_tips = bool(collect_line_tips)
        self.max_line_tips = int(max_line_tips)
        self._rng = np.random.default_rng(seed)
        self.degrader = DegradationPipeline(
            degradation_config
            if degradation_config is not None
            else DegradationConfig(profile="pseudo_pixelart_v2")
        )
        self._entries: dict[Path, tuple[np.ndarray, GlobalCanvasPalette]] = {}
        self._selective_entries: dict[Path, SelectiveTeacherEntry] = {}
        self._stroke_stats: Counter[str] = Counter()
        self._shard_cursor = 0

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, path: Path) -> tuple[np.ndarray, GlobalCanvasPalette] | None:
        return self._entries.get(path)

    def get_selective_entry(self, path: Path) -> SelectiveTeacherEntry | None:
        return self._selective_entries.get(path)

    def stroke_report(self) -> dict[str, int]:
        """Return cumulative event-normalized stroke-gap statistics across rendered works."""
        return {k: int(v) for k, v in sorted(self._stroke_stats.items())}

    def _effective_gap_limit(self, visible_u8: np.ndarray) -> int:
        if self.stroke_gap_limit <= 3:
            return self.stroke_gap_limit
        vis_pixels = int(visible_u8.sum())
        return min(self.stroke_gap_limit, max(2, vis_pixels // 1536))

    def _maybe_inject_stroke_gaps(
        self,
        clean_u8: np.ndarray,
        visible_u8: np.ndarray,
        source_u8: np.ndarray,
        *,
        visible_bool: np.ndarray | None = None,
        grid: StrokeGrid | None = None,
        clean_geometry: bool = False,
        occupied: np.ndarray | None = None,
    ) -> tuple[np.ndarray, tuple[Stroke, ...]]:
        if self.stroke_gap_prob <= 0.0 or self._rng.random() >= self.stroke_gap_prob:
            return source_u8, ()
        is_long = bool(self._rng.random() < self.stroke_long_prob)
        lengths = (3, 4, 5) if is_long else (1, 2)
        self._stroke_stats["gap_attempts"] += 1
        self._stroke_stats["long_gap_attempts" if is_long else "short_gap_attempts"] += 1
        vis = visible_bool if visible_bool is not None else visible_u8.astype(bool)
        changed, events = corrupt_strokes(
            clean_u8,
            vis,
            bridge=False,
            rng=self._rng,
            source=source_u8,
            lengths=lengths,
            limit=self._effective_gap_limit(visible_u8),
            grid=grid,
            clean_geometry=clean_geometry,
            occupied=occupied,
        )
        if not events:
            return source_u8, ()
        self._stroke_stats["works_with_gaps"] += 1
        self._stroke_stats["gap_events_total"] += len(events)
        for ev in events:
            self._stroke_stats["long_gap_events" if ev.length >= 3 else "short_gap_events"] += 1
            self._stroke_stats[f"gap_{ev.kind}_events"] += 1
            self._stroke_stats[f"gap_{ev.length}px_events"] += 1
            self._stroke_stats["gap_pixels_total"] += int(ev.length)
        return np.ascontiguousarray(changed, dtype=np.uint8), tuple(events)

    @staticmethod
    def _occupied_gap_mask(
        shape: tuple[int, int], gaps: tuple[Stroke, ...], arc_gaps: tuple[ArcStroke, ...]
    ) -> np.ndarray | None:
        if not gaps and not arc_gaps:
            return None
        occupied = np.zeros(shape, dtype=bool)
        for g in gaps:
            for py, px in g.path():
                occupied[
                    max(0, py - 1) : min(shape[0], py + 2),
                    max(0, px - 1) : min(shape[1], px + 2),
                ] = True
        for ag in arc_gaps:
            for py, px in (*ag.all_points(), *ag.chord_path):
                occupied[
                    max(0, py - 1) : min(shape[0], py + 2),
                    max(0, px - 1) : min(shape[1], px + 2),
                ] = True
        return occupied

    def _maybe_inject_arc_gaps(
        self,
        clean_u8: np.ndarray,
        visible_u8: np.ndarray,
        source_u8: np.ndarray,
        *,
        visible_bool: np.ndarray | None = None,
        grid: StrokeGrid | None = None,
        arc_pool: list[ArcStroke] | tuple[ArcStroke, ...] | None = None,
        clean_geometry: bool = False,
        occupied: np.ndarray | None = None,
    ) -> tuple[np.ndarray, tuple[ArcStroke, ...]]:
        if (
            self.arc_gap_prob <= 0.0
            or self.arc_gap_limit <= 0
            or self._rng.random() >= self.arc_gap_prob
        ):
            return source_u8, ()
        self._stroke_stats["arc_gap_attempts"] += 1
        vis = visible_bool if visible_bool is not None else visible_u8.astype(bool)
        changed, events = corrupt_arcs(
            clean_u8,
            vis,
            rng=self._rng,
            source=source_u8,
            lengths=self.arc_lengths,
            limit=self.arc_gap_limit,
            grid=grid,
            candidates_pool=arc_pool,
            include_corners=self.include_corner_arcs,
            clean_geometry=clean_geometry,
            occupied=occupied,
        )
        if not events:
            return source_u8, ()
        self._stroke_stats["works_with_arc_gaps"] += 1
        self._stroke_stats["arc_gap_events_total"] += len(events)
        self._stroke_stats["arc_gap_pixels_total"] += sum(ev.length for ev in events)
        for ev in events:
            if ev.kind == "corner_arc":
                self._stroke_stats["corner_arc_gap_events_total"] += 1
        return np.ascontiguousarray(changed, dtype=np.uint8), tuple(events)

    def _sample_protected_openings(
        self,
        clean_u8: np.ndarray,
        visible_u8: np.ndarray,
        occupied: np.ndarray | None,
        *,
        visible_bool: np.ndarray | None = None,
        grid: StrokeGrid | None = None,
    ) -> tuple[Stroke, ...]:
        if not self.collect_protected_openings or self.max_protected_openings <= 0:
            return ()
        vis = visible_bool if visible_bool is not None else visible_u8.astype(bool)
        pool = list(protected_openings(clean_u8, vis, grid=grid))
        if not pool:
            return ()
        if occupied is not None:
            pool = [op for op in pool if not any(occupied[p] for p in op.path())]
            if not pool:
                return ()
        self._rng.shuffle(pool)
        selected = tuple(pool[: self.max_protected_openings])
        self._stroke_stats["works_with_openings"] += 1
        self._stroke_stats["protected_openings_total"] += len(selected)
        return selected

    def _sample_clean_arcs(
        self,
        clean_u8: np.ndarray,
        visible_u8: np.ndarray,
        occupied: np.ndarray | None,
        *,
        visible_bool: np.ndarray | None = None,
        grid: StrokeGrid | None = None,
        arc_pool: list[ArcStroke] | tuple[ArcStroke, ...] | None = None,
    ) -> tuple[ArcStroke, ...]:
        if not self.collect_clean_arcs or self.max_clean_arcs <= 0:
            return ()
        if arc_pool is not None:
            pool = list(arc_pool)
        else:
            vis = visible_bool if visible_bool is not None else visible_u8.astype(bool)
            pool = list(
                arc_candidates(
                    clean_u8,
                    vis,
                    lengths=self.arc_lengths,
                    grid=grid,
                    include_corners=self.include_corner_arcs,
                )
            )
        if not pool:
            return ()
        if occupied is not None:
            pool = [
                arc
                for arc in pool
                if not any(occupied[p] for p in (*arc.all_points(), *arc.chord_path))
            ]
            if not pool:
                return ()
        self._rng.shuffle(pool)
        selected = tuple(pool[: self.max_clean_arcs])
        self._stroke_stats["works_with_clean_arcs"] += 1
        self._stroke_stats["clean_arcs_total"] += len(selected)
        return selected

    def _sample_line_tips(
        self,
        clean_u8: np.ndarray,
        visible_u8: np.ndarray,
        occupied: np.ndarray | None,
        *,
        visible_bool: np.ndarray | None = None,
        grid: StrokeGrid | None = None,
    ) -> tuple[Stroke, ...]:
        if not self.collect_line_tips or self.max_line_tips <= 0:
            return ()
        vis = visible_bool if visible_bool is not None else visible_u8.astype(bool)
        pool = list(protected_line_tips(clean_u8, vis, grid=grid))
        if not pool:
            return ()
        if occupied is not None:
            pool = [tip for tip in pool if not any(occupied[p] for p in tip.path())]
            if not pool:
                return ()
        self._rng.shuffle(pool)
        selected = tuple(pool[: self.max_line_tips])
        self._stroke_stats["works_with_line_tips"] += 1
        self._stroke_stats["line_tips_total"] += len(selected)
        return selected

    def _render_source_v5(
        self,
        clean_u8: np.ndarray,
        visible_u8: np.ndarray,
        visible_bool: np.ndarray | None,
        grid: StrokeGrid | None,
        arc_pool: tuple[ArcStroke, ...] | None,
    ) -> tuple[np.ndarray, tuple[Stroke, ...], tuple[ArcStroke, ...], float, bool]:
        """Stage 9E Ultra 50/50 pre-degradation & clean-geometry post-degradation injection.

        Guarantees multi-color Art canvases degraded by JPEG/blur/smooth-2D are never starved
        of curved `arc_gaps` while training on both crisp and raster-degraded curve breaks.
        """
        if random.random() < self.clean_teacher_prob:
            source_u8 = clean_u8.copy()
            self._stroke_stats["clean_works"] += 1
            # Keep half of clean works completely untouched so clean-identity barrier gets pure 1x art.
            if bool(self._rng.random() < 0.50):
                self._stroke_stats["pure_clean_works"] += 1
                return source_u8, (), (), 0.0, True
            source_u8, gaps = self._maybe_inject_stroke_gaps(
                clean_u8, visible_u8, source_u8, visible_bool=visible_bool, grid=grid
            )
            source_u8, arc_gaps = self._maybe_inject_arc_gaps(
                clean_u8,
                visible_u8,
                source_u8,
                visible_bool=visible_bool,
                grid=grid,
                arc_pool=arc_pool,
            )
            return source_u8, gaps, arc_gaps, 0.0, (not gaps and not arc_gaps)

        self._stroke_stats["degraded_works"] += 1
        pre_inject = bool(self._rng.random() < 0.50)
        if pre_inject:
            pre_u8, gaps = self._maybe_inject_stroke_gaps(
                clean_u8, visible_u8, clean_u8.copy(), visible_bool=visible_bool, grid=grid
            )
            pre_u8, arc_gaps = self._maybe_inject_arc_gaps(
                clean_u8,
                visible_u8,
                pre_u8,
                visible_bool=visible_bool,
                grid=grid,
                arc_pool=arc_pool,
            )
            degraded_img, refine_mode, is_clean_id = self.degrader.apply_with_mode(
                Image.fromarray(pre_u8, mode="RGB")
            )
            source_u8 = np.ascontiguousarray(degraded_img.convert("RGB"), dtype=np.uint8)
        else:
            degraded_img, refine_mode, is_clean_id = self.degrader.apply_with_mode(
                Image.fromarray(clean_u8, mode="RGB")
            )
            source_u8 = np.ascontiguousarray(degraded_img.convert("RGB"), dtype=np.uint8)
            source_u8, gaps = self._maybe_inject_stroke_gaps(
                clean_u8,
                visible_u8,
                source_u8,
                visible_bool=visible_bool,
                grid=grid,
                clean_geometry=True,
            )
            occ_gaps = self._occupied_gap_mask(visible_u8.shape, gaps, ())
            source_u8, arc_gaps = self._maybe_inject_arc_gaps(
                clean_u8,
                visible_u8,
                source_u8,
                visible_bool=visible_bool,
                grid=grid,
                arc_pool=arc_pool,
                clean_geometry=True,
                occupied=occ_gaps,
            )
        if refine_mode >= 0.5:
            self._stroke_stats["smooth_mode_works"] += 1
        return (
            source_u8,
            gaps,
            arc_gaps,
            refine_mode,
            bool(is_clean_id and not gaps and not arc_gaps),
        )

    def _render_one(
        self,
        path: Path,
        device: torch.device,
        amp_dtype: torch.dtype | None,
    ) -> tuple[tuple[np.ndarray, GlobalCanvasPalette], SelectiveTeacherEntry | None]:
        clean_u8, visible_u8, target_pal = _load_clean_work_full(path)
        self._stroke_stats["works_rendered"] += 1

        need_grid = (
            self.stroke_gap_prob > 0.0
            or (self.arc_gap_prob > 0.0 and self.arc_gap_limit > 0)
            or (self.collect_protected_openings and self.max_protected_openings > 0)
            or (self.collect_clean_arcs and self.max_clean_arcs > 0)
            or (self.collect_line_tips and self.max_line_tips > 0)
        )
        visible_bool = visible_u8.astype(bool) if need_grid else None
        grid = StrokeGrid(clean_u8, visible_bool) if visible_bool is not None else None
        arc_pool = (
            tuple(
                arc_candidates(
                    clean_u8,
                    visible_bool,
                    lengths=self.arc_lengths,
                    grid=grid,
                    include_corners=self.include_corner_arcs,
                )
            )
            if (
                visible_bool is not None
                and (
                    (self.collect_clean_arcs and self.max_clean_arcs > 0)
                    or (self.arc_gap_prob > 0.0 and self.arc_gap_limit > 0)
                )
            )
            else None
        )

        if self.pre_degrade_strokes:
            source_u8, gaps, arc_gaps, refine_mode, is_clean_source = self._render_source_v5(
                clean_u8, visible_u8, visible_bool, grid, arc_pool
            )
        else:
            refine_mode = 0.0
            if random.random() < self.clean_teacher_prob:
                source_u8 = clean_u8.copy()
                self._stroke_stats["clean_works"] += 1
                is_clean_id = True
            else:
                degraded_img, refine_mode, is_clean_id = self.degrader.apply_with_mode(
                    Image.fromarray(clean_u8, mode="RGB")
                )
                source_u8 = np.ascontiguousarray(degraded_img.convert("RGB"), dtype=np.uint8)
                self._stroke_stats["degraded_works"] += 1
            source_u8, gaps = self._maybe_inject_stroke_gaps(
                clean_u8, visible_u8, source_u8, visible_bool=visible_bool, grid=grid
            )
            source_u8, arc_gaps = self._maybe_inject_arc_gaps(
                clean_u8,
                visible_u8,
                source_u8,
                visible_bool=visible_bool,
                grid=grid,
                arc_pool=arc_pool,
            )
            is_clean_source = bool(is_clean_id and not gaps and not arc_gaps)

        occupied = self._occupied_gap_mask(visible_u8.shape, gaps, arc_gaps)
        openings = self._sample_protected_openings(
            clean_u8, visible_u8, occupied, visible_bool=visible_bool, grid=grid
        )
        clean_arcs = self._sample_clean_arcs(
            clean_u8,
            visible_u8,
            occupied,
            visible_bool=visible_bool,
            grid=grid,
            arc_pool=arc_pool,
        )
        line_tips = self._sample_line_tips(
            clean_u8, visible_u8, occupied, visible_bool=visible_bool, grid=grid
        )

        pass1_u8 = infer_pass1_canvas_u8(
            self.teacher,
            source_u8,
            window=self.window,
            target=self.target,
            device=device,
            batch_size=self.tile_batch_size,
            amp_dtype=amp_dtype,
        )
        # Candidate global palette is extracted strictly from F_raw (`pass1_u8`), never target.
        global_pal = extract_global_canvas_palette(pass1_u8)
        pair = (pass1_u8, global_pal)
        if not self.include_source:
            return pair, None
        entry = SelectiveTeacherEntry(
            source_u8=source_u8,
            pass1_u8=pass1_u8,
            global_palette=global_pal,
            visible_u8=visible_u8,
            target_palette_f32=target_pal,
            gaps=gaps,
            openings=openings,
            arc_gaps=arc_gaps,
            clean_arcs=clean_arcs,
            line_tips=line_tips,
            refine_mode=refine_mode,
            is_clean_source=is_clean_source,
        )
        return pair, entry

    def populate_all(
        self,
        device: torch.device,
        *,
        amp_dtype: torch.dtype | None = None,
    ) -> None:
        """Populate full-canvas Pass-1 outputs for all training works, then offload teacher."""
        if not self.image_paths:
            return
        self.teacher.to(device).eval()
        try:
            for done, path in enumerate(self.image_paths, 1):
                pair, entry = self._render_one(path, device, amp_dtype)
                self._entries[path] = pair
                if entry is not None:
                    self._selective_entries[path] = entry
                report_progress("cache", done, len(self.image_paths))
        finally:
            self.teacher.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()

    def refresh_shard(
        self,
        device: torch.device,
        *,
        fraction: float = 0.25,
        amp_dtype: torch.dtype | None = None,
    ) -> int:
        """Refresh a rotating subset of works with fresh Pass-1 degradations."""
        n_total = len(self.image_paths)
        if n_total == 0 or fraction <= 0.0:
            return 0
        count = max(1, min(n_total, int(round(n_total * fraction))))
        indices = [(self._shard_cursor + offset) % n_total for offset in range(count)]
        self._shard_cursor = (self._shard_cursor + count) % n_total

        self.teacher.to(device).eval()
        try:
            for done, idx in enumerate(indices, 1):
                path = self.image_paths[idx]
                pair, entry = self._render_one(path, device, amp_dtype)
                self._entries[path] = pair
                if entry is not None:
                    self._selective_entries[path] = entry
                report_progress("refresh", done, count)
        finally:
            self.teacher.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()
        return count
