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

import copy
import hashlib
import random
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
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

TEACHER_CACHE_STATE_SCHEMA_VERSION = 1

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


def _is_bit_generator_state(value: object) -> bool:
    return isinstance(value, dict) and {"bit_generator", "state"} <= value.keys()


def _derive_isolated_seed(bit_state: dict) -> int:
    inner = bit_state.get("state", {})
    payload = (
        f"{bit_state.get('bit_generator')}|"
        f"{inner.get('state') if isinstance(inner, dict) else inner}|"
        f"{inner.get('inc') if isinstance(inner, dict) else ''}|"
        f"{bit_state.get('has_uint32')}|{bit_state.get('uinteger')}"
    ).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") & 0x3FFFFFFFFFFFFFFF


@contextmanager
def _isolated_render_rng(
    render_seed: int,
    device: torch.device,
    *,
    work_bit_state: dict | None = None,
) -> Iterator[np.random.Generator]:
    """Isolate per-work teacher rendering so cache fills/refreshes never mutate training RNG."""
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    try:
        seed64 = int(render_seed) & 0x7FFFFFFFFFFFFFFF
        random.seed(seed64)
        np.random.seed(seed64 & 0xFFFFFFFF)
        torch.manual_seed(seed64)
        if device.type == "cuda":
            torch.cuda.manual_seed(seed64)
        work_rng = np.random.default_rng(seed64)
        if work_bit_state is not None:
            work_rng.bit_generator.state = copy.deepcopy(work_bit_state)
        yield work_rng
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, device)


def _is_int_list(values: object, expected_len: int, min_val: int) -> bool:
    return (
        isinstance(values, list)
        and len(values) == expected_len
        and all(type(v) is int and v >= min_val for v in values)
    )


def _validate_teacher_cache_meta(state: object, n_total: int, expected_fp: str) -> dict:
    if not isinstance(state, dict):
        raise ValueError("Invalid teacher_cache_state: expected a dictionary")
    if state.get("schema_version") != TEACHER_CACHE_STATE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported teacher_cache_state schema_version: {state.get('schema_version')!r}"
        )
    if state.get("works_count") != n_total:
        raise ValueError(
            f"teacher_cache_state works_count mismatch: saved {state.get('works_count')!r}, "
            f"current dataset has {n_total}"
        )
    if state.get("works_fingerprint") != expected_fp:
        raise ValueError(
            "teacher_cache_state works_fingerprint mismatch: dataset works differ from checkpoint"
        )
    return state


def _validate_work_bit_states(raw_states: object, n_total: int) -> list[dict] | None:
    if raw_states is None:
        return None
    if (
        not isinstance(raw_states, list)
        or len(raw_states) != n_total
        or not all(_is_bit_generator_state(item) for item in raw_states)
    ):
        raise ValueError("teacher_cache_state work_rng_states must be a list of BitGenerator dicts")
    return [copy.deepcopy(item) for item in raw_states]


def _validate_teacher_cache_state(
    state: object, n_total: int, expected_fp: str
) -> tuple[list[int], list[dict] | None, list[int], int, int, dict, dict[str, int]]:
    checked = _validate_teacher_cache_meta(state, n_total, expected_fp)
    work_seeds = checked.get("work_seeds")
    work_generations = checked.get("work_generations")
    if not _is_int_list(work_seeds, n_total, 0):
        raise ValueError("teacher_cache_state work_seeds must be a list of non-negative ints")
    if not _is_int_list(work_generations, n_total, 1):
        raise ValueError("teacher_cache_state work_generations must be a list of ints >= 1")
    work_bit_states = _validate_work_bit_states(checked.get("work_rng_states"), n_total)

    shard_cursor = checked.get("shard_cursor")
    refresh_count = checked.get("refresh_count")
    if type(shard_cursor) is not int or not (0 <= shard_cursor <= max(0, n_total - 1)):
        raise ValueError(f"Invalid teacher_cache_state shard_cursor: {shard_cursor!r}")
    if type(refresh_count) is not int or refresh_count < 0:
        raise ValueError(f"Invalid teacher_cache_state refresh_count: {refresh_count!r}")

    bit_state = checked.get("rng_bit_generator_state")
    if not _is_bit_generator_state(bit_state):
        raise ValueError("Invalid teacher_cache_state rng_bit_generator_state")
    stroke_stats = checked.get("stroke_stats")
    if not isinstance(stroke_stats, dict) or not all(
        isinstance(k, str) and type(v) is int and v >= 0 for k, v in stroke_stats.items()
    ):
        raise ValueError("Invalid teacher_cache_state stroke_stats")
    return (
        [int(s) for s in work_seeds],
        work_bit_states,
        [int(g) for g in work_generations],
        int(shard_cursor),
        int(refresh_count),
        bit_state,
        {str(k): int(v) for k, v in stroke_stats.items()},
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
    bleed_mask_u8: np.ndarray | None = None
    bridge_split_mask_u8: np.ndarray | None = None
    dither_mask_u8: np.ndarray | None = None
    isthmus_mask_u8: np.ndarray | None = None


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
        include_collinear_openings: bool = False,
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
        self.include_collinear_openings = bool(include_collinear_openings)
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
        self._refresh_count = 0
        self._work_seeds: list[int] = []
        self._work_rng_states: list[dict] = []
        self._work_generations: list[int] = []

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, path: Path) -> tuple[np.ndarray, GlobalCanvasPalette] | None:
        return self._entries.get(path)

    def get_selective_entry(self, path: Path) -> SelectiveTeacherEntry | None:
        return self._selective_entries.get(path)

    def stroke_report(self) -> dict[str, int]:
        """Return cumulative event-normalized stroke-gap statistics across rendered works."""
        return {k: int(v) for k, v in sorted(self._stroke_stats.items())}

    def works_fingerprint(self) -> str:
        """Return a directory-independent SHA-256 fingerprint over work order, names, and sizes."""
        hasher = hashlib.sha256()
        for idx, path in enumerate(self.image_paths):
            st = path.stat()
            hasher.update(f"{idx}:{path.name}:{st.st_size}\n".encode())
        return hasher.hexdigest()

    def export_state(self) -> dict:
        """Export lightweight per-work RNG snapshots and cursor state for exact continuation."""
        n_total = len(self.image_paths)
        if n_total > 0 and (
            len(self._work_seeds) != n_total
            or len(self._work_rng_states) != n_total
            or len(self._work_generations) != n_total
            or len(self._entries) != n_total
        ):
            raise ValueError(
                "Pass1TeacherCache cannot export state before all works are populated "
                f"(expected {n_total}, have {len(self._entries)} entries)"
            )
        return {
            "schema_version": TEACHER_CACHE_STATE_SCHEMA_VERSION,
            "works_count": n_total,
            "works_fingerprint": self.works_fingerprint(),
            "work_seeds": [int(s) for s in self._work_seeds],
            "work_rng_states": [copy.deepcopy(st) for st in self._work_rng_states],
            "work_generations": [int(g) for g in self._work_generations],
            "shard_cursor": int(self._shard_cursor),
            "refresh_count": int(self._refresh_count),
            "rng_bit_generator_state": copy.deepcopy(self._rng.bit_generator.state),
            "stroke_stats": self.stroke_report(),
        }

    def restore_from_state(
        self,
        state: dict,
        device: torch.device,
        *,
        amp_dtype: torch.dtype | None = None,
    ) -> None:
        """Reconstruct exact Pass-1 cached works, shard cursor, RNG, and cumulative stroke stats."""
        n_total = len(self.image_paths)
        (
            work_seeds,
            work_bit_states,
            work_generations,
            shard_cursor,
            refresh_count,
            bit_state,
            stroke_stats,
        ) = _validate_teacher_cache_state(state, n_total, self.works_fingerprint())

        self._entries.clear()
        self._selective_entries.clear()
        self._stroke_stats.clear()
        restored_bit_states: list[dict] = []
        if n_total > 0:
            self.teacher.to(device).eval()
            try:
                for idx, path in enumerate(self.image_paths):
                    w_seed = work_seeds[idx]
                    w_bit = work_bit_states[idx] if work_bit_states is not None else None
                    if w_bit is None:
                        w_bit = copy.deepcopy(np.random.default_rng(w_seed).bit_generator.state)
                    restored_bit_states.append(copy.deepcopy(w_bit))
                    pair, entry = self._render_one(
                        path,
                        device,
                        amp_dtype,
                        render_seed=w_seed,
                        work_bit_state=w_bit,
                        advance_self_rng=False,
                    )
                    self._entries[path] = pair
                    if entry is not None:
                        self._selective_entries[path] = entry
                    report_progress("cache", idx + 1, n_total)
            finally:
                self.teacher.to("cpu")
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        self._work_seeds = work_seeds
        self._work_rng_states = restored_bit_states
        self._work_generations = work_generations
        self._shard_cursor = shard_cursor
        self._refresh_count = refresh_count
        self._rng.bit_generator.state = copy.deepcopy(bit_state)
        self._stroke_stats = Counter(stroke_stats)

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
        work_rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, tuple[Stroke, ...]]:
        rng = work_rng if work_rng is not None else self._rng
        if self.stroke_gap_prob <= 0.0 or rng.random() >= self.stroke_gap_prob:
            return source_u8, ()
        is_long = bool(rng.random() < self.stroke_long_prob)
        lengths = (3, 4, 5) if is_long else (1, 2)
        self._stroke_stats["gap_attempts"] += 1
        self._stroke_stats["long_gap_attempts" if is_long else "short_gap_attempts"] += 1
        vis = visible_bool if visible_bool is not None else visible_u8.astype(bool)
        changed, events = corrupt_strokes(
            clean_u8,
            vis,
            bridge=False,
            rng=rng,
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
        work_rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, tuple[ArcStroke, ...]]:
        rng = work_rng if work_rng is not None else self._rng
        if self.arc_gap_prob <= 0.0 or self.arc_gap_limit <= 0 or rng.random() >= self.arc_gap_prob:
            return source_u8, ()
        self._stroke_stats["arc_gap_attempts"] += 1
        vis = visible_bool if visible_bool is not None else visible_u8.astype(bool)
        changed, events = corrupt_arcs(
            clean_u8,
            vis,
            rng=rng,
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
        work_rng: np.random.Generator | None = None,
    ) -> tuple[Stroke, ...]:
        if not self.collect_protected_openings or self.max_protected_openings <= 0:
            return ()
        rng = work_rng if work_rng is not None else self._rng
        vis = visible_bool if visible_bool is not None else visible_u8.astype(bool)
        pool = list(
            protected_openings(
                clean_u8,
                vis,
                grid=grid,
                include_collinear=self.include_collinear_openings,
            )
        )
        if not pool:
            return ()
        if occupied is not None:
            pool = [op for op in pool if not any(occupied[p] for p in op.path())]
            if not pool:
                return ()
        rng.shuffle(pool)
        selected = tuple(pool[: self.max_protected_openings])
        self._stroke_stats["works_with_openings"] += 1
        self._stroke_stats["protected_openings_total"] += len(selected)
        collinear_n = sum(1 for op in selected if op.kind == "collinear")
        if collinear_n:
            self._stroke_stats["collinear_openings_total"] += collinear_n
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
        work_rng: np.random.Generator | None = None,
    ) -> tuple[ArcStroke, ...]:
        if not self.collect_clean_arcs or self.max_clean_arcs <= 0:
            return ()
        rng = work_rng if work_rng is not None else self._rng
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
        rng.shuffle(pool)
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
        work_rng: np.random.Generator | None = None,
    ) -> tuple[Stroke, ...]:
        if not self.collect_line_tips or self.max_line_tips <= 0:
            return ()
        rng = work_rng if work_rng is not None else self._rng
        vis = visible_bool if visible_bool is not None else visible_u8.astype(bool)
        pool = list(protected_line_tips(clean_u8, vis, grid=grid))
        if not pool:
            return ()
        if occupied is not None:
            pool = [tip for tip in pool if not any(occupied[p] for p in tip.path())]
            if not pool:
                return ()
        rng.shuffle(pool)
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
        *,
        work_rng: np.random.Generator | None = None,
    ) -> tuple[
        np.ndarray,
        tuple[Stroke, ...],
        tuple[ArcStroke, ...],
        float,
        bool,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
    ]:
        """Stage 9E/10/11/12 50/50 pre-degradation & clean-geometry post-degradation injection."""
        rng = work_rng if work_rng is not None else self._rng
        if random.random() < self.clean_teacher_prob:
            source_u8 = clean_u8.copy()
            self._stroke_stats["clean_works"] += 1
            if bool(rng.random() < 0.50):
                self._stroke_stats["pure_clean_works"] += 1
                return source_u8, (), (), 0.0, True, None, None, None, None
            source_u8, gaps = self._maybe_inject_stroke_gaps(
                clean_u8,
                visible_u8,
                source_u8,
                visible_bool=visible_bool,
                grid=grid,
                work_rng=rng,
            )
            source_u8, arc_gaps = self._maybe_inject_arc_gaps(
                clean_u8,
                visible_u8,
                source_u8,
                visible_bool=visible_bool,
                grid=grid,
                arc_pool=arc_pool,
                work_rng=rng,
            )
            return source_u8, gaps, arc_gaps, 0.0, (not gaps and not arc_gaps), None, None, None, None

        self._stroke_stats["degraded_works"] += 1
        pre_inject = bool(rng.random() < 0.50)
        if pre_inject:
            pre_u8, gaps = self._maybe_inject_stroke_gaps(
                clean_u8,
                visible_u8,
                clean_u8.copy(),
                visible_bool=visible_bool,
                grid=grid,
                work_rng=rng,
            )
            pre_u8, arc_gaps = self._maybe_inject_arc_gaps(
                clean_u8,
                visible_u8,
                pre_u8,
                visible_bool=visible_bool,
                grid=grid,
                arc_pool=arc_pool,
                work_rng=rng,
            )
            degraded_img, refine_mode, is_clean_id, bleed_b, split_b, dither_b, isthmus_b = (
                self.degrader.apply_with_stage12_masks(Image.fromarray(pre_u8, mode="RGB"))
            )
            source_u8 = np.ascontiguousarray(degraded_img.convert("RGB"), dtype=np.uint8)
        else:
            degraded_img, refine_mode, is_clean_id, bleed_b, split_b, dither_b, isthmus_b = (
                self.degrader.apply_with_stage12_masks(Image.fromarray(clean_u8, mode="RGB"))
            )
            source_u8 = np.ascontiguousarray(degraded_img.convert("RGB"), dtype=np.uint8)
            source_u8, gaps = self._maybe_inject_stroke_gaps(
                clean_u8,
                visible_u8,
                source_u8,
                visible_bool=visible_bool,
                grid=grid,
                clean_geometry=True,
                work_rng=rng,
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
                work_rng=rng,
            )
        if refine_mode >= 0.5:
            self._stroke_stats["smooth_mode_works"] += 1
        bleed_u8 = bleed_b.astype(np.uint8, copy=False) if bleed_b is not None else None
        split_u8 = split_b.astype(np.uint8, copy=False) if split_b is not None else None
        dither_u8 = dither_b.astype(np.uint8, copy=False) if dither_b is not None else None
        isthmus_u8 = isthmus_b.astype(np.uint8, copy=False) if isthmus_b is not None else None
        return (
            source_u8,
            gaps,
            arc_gaps,
            refine_mode,
            bool(is_clean_id and not gaps and not arc_gaps),
            bleed_u8,
            split_u8,
            dither_u8,
            isthmus_u8,
        )

    def _render_one(
        self,
        path: Path,
        device: torch.device,
        amp_dtype: torch.dtype | None,
        *,
        render_seed: int | None = None,
        work_bit_state: dict | None = None,
        advance_self_rng: bool = True,
    ) -> tuple[tuple[np.ndarray, GlobalCanvasPalette], SelectiveTeacherEntry | None]:
        bit_snapshot = (
            copy.deepcopy(self._rng.bit_generator.state)
            if work_bit_state is None
            else copy.deepcopy(work_bit_state)
        )
        seed_to_use = (
            _derive_isolated_seed(bit_snapshot) if render_seed is None else int(render_seed)
        )
        with _isolated_render_rng(seed_to_use, device, work_bit_state=bit_snapshot) as work_rng:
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

            bleed_mask_u8: np.ndarray | None = None
            bridge_split_mask_u8: np.ndarray | None = None
            dither_mask_u8: np.ndarray | None = None
            isthmus_mask_u8: np.ndarray | None = None
            if self.pre_degrade_strokes:
                (
                    source_u8,
                    gaps,
                    arc_gaps,
                    refine_mode,
                    is_clean_source,
                    bleed_mask_u8,
                    bridge_split_mask_u8,
                    dither_mask_u8,
                    isthmus_mask_u8,
                ) = self._render_source_v5(
                    clean_u8,
                    visible_u8,
                    visible_bool,
                    grid,
                    arc_pool,
                    work_rng=work_rng,
                )
            else:
                refine_mode = 0.0
                if random.random() < self.clean_teacher_prob:
                    source_u8 = clean_u8.copy()
                    self._stroke_stats["clean_works"] += 1
                    is_clean_id = True
                else:
                    degraded_img, refine_mode, is_clean_id, bleed_b, split_b, dither_b, isthmus_b = (
                        self.degrader.apply_with_stage12_masks(Image.fromarray(clean_u8, mode="RGB"))
                    )
                    source_u8 = np.ascontiguousarray(degraded_img.convert("RGB"), dtype=np.uint8)
                    bleed_mask_u8 = (
                        bleed_b.astype(np.uint8, copy=False) if bleed_b is not None else None
                    )
                    bridge_split_mask_u8 = (
                        split_b.astype(np.uint8, copy=False) if split_b is not None else None
                    )
                    dither_mask_u8 = (
                        dither_b.astype(np.uint8, copy=False) if dither_b is not None else None
                    )
                    isthmus_mask_u8 = (
                        isthmus_b.astype(np.uint8, copy=False) if isthmus_b is not None else None
                    )
                    self._stroke_stats["degraded_works"] += 1
                source_u8, gaps = self._maybe_inject_stroke_gaps(
                    clean_u8,
                    visible_u8,
                    source_u8,
                    visible_bool=visible_bool,
                    grid=grid,
                    work_rng=work_rng,
                )
                source_u8, arc_gaps = self._maybe_inject_arc_gaps(
                    clean_u8,
                    visible_u8,
                    source_u8,
                    visible_bool=visible_bool,
                    grid=grid,
                    arc_pool=arc_pool,
                    work_rng=work_rng,
                )
                is_clean_source = bool(is_clean_id and not gaps and not arc_gaps)

            occupied = self._occupied_gap_mask(visible_u8.shape, gaps, arc_gaps)
            openings = self._sample_protected_openings(
                clean_u8,
                visible_u8,
                occupied,
                visible_bool=visible_bool,
                grid=grid,
                work_rng=work_rng,
            )
            clean_arcs = self._sample_clean_arcs(
                clean_u8,
                visible_u8,
                occupied,
                visible_bool=visible_bool,
                grid=grid,
                arc_pool=arc_pool,
                work_rng=work_rng,
            )
            line_tips = self._sample_line_tips(
                clean_u8,
                visible_u8,
                occupied,
                visible_bool=visible_bool,
                grid=grid,
                work_rng=work_rng,
            )

            if advance_self_rng:
                self._rng.bit_generator.state = copy.deepcopy(work_rng.bit_generator.state)

            pass1_u8 = infer_pass1_canvas_u8(
                self.teacher,
                source_u8,
                window=self.window,
                target=self.target,
                device=device,
                batch_size=self.tile_batch_size,
                amp_dtype=amp_dtype,
            )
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
                bleed_mask_u8=bleed_mask_u8,
                bridge_split_mask_u8=bridge_split_mask_u8,
                dither_mask_u8=dither_mask_u8,
                isthmus_mask_u8=isthmus_mask_u8,
            )
            return pair, entry

    def populate_all(
        self,
        device: torch.device,
        *,
        amp_dtype: torch.dtype | None = None,
    ) -> None:
        """Populate full-canvas Pass-1 outputs for all training works, then offload teacher."""
        n_total = len(self.image_paths)
        if n_total == 0:
            return
        self._entries.clear()
        self._selective_entries.clear()
        self._stroke_stats.clear()
        self._shard_cursor = 0
        self._refresh_count = 0
        self._work_seeds = [0] * n_total
        self._work_rng_states = [{} for _ in range(n_total)]
        self._work_generations = [0] * n_total

        self.teacher.to(device).eval()
        try:
            for idx, path in enumerate(self.image_paths):
                bit_before = copy.deepcopy(self._rng.bit_generator.state)
                w_seed = _derive_isolated_seed(bit_before)
                pair, entry = self._render_one(
                    path,
                    device,
                    amp_dtype,
                    render_seed=w_seed,
                    work_bit_state=bit_before,
                    advance_self_rng=True,
                )
                self._entries[path] = pair
                if entry is not None:
                    self._selective_entries[path] = entry
                self._work_seeds[idx] = w_seed
                self._work_rng_states[idx] = bit_before
                self._work_generations[idx] = 1
                report_progress("cache", idx + 1, n_total)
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
        if len(self._work_seeds) != n_total or len(self._work_rng_states) != n_total:
            self._work_seeds = [0] * n_total
            self._work_rng_states = [{} for _ in range(n_total)]
            self._work_generations = [0] * n_total
        count = max(1, min(n_total, int(round(n_total * fraction))))
        indices = [(self._shard_cursor + offset) % n_total for offset in range(count)]
        self._shard_cursor = (self._shard_cursor + count) % n_total
        self._refresh_count += 1

        self.teacher.to(device).eval()
        try:
            for done, idx in enumerate(indices, 1):
                path = self.image_paths[idx]
                bit_before = copy.deepcopy(self._rng.bit_generator.state)
                w_seed = _derive_isolated_seed(bit_before)
                pair, entry = self._render_one(
                    path,
                    device,
                    amp_dtype,
                    render_seed=w_seed,
                    work_bit_state=bit_before,
                    advance_self_rng=True,
                )
                self._entries[path] = pair
                if entry is not None:
                    self._selective_entries[path] = entry
                self._work_seeds[idx] = w_seed
                self._work_rng_states[idx] = bit_before
                self._work_generations[idx] = int(self._work_generations[idx]) + 1
                report_progress("refresh", done, count)
        finally:
            self.teacher.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()
        return count
