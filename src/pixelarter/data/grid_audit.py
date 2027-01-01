"""Statistical native-1x grid validator for .pixelart works.

Detects non-1x scaling defects that evade simple integer-GCD checks:
- fractional nearest-neighbor upscales (e.g. 3/4 px or 4/5 px alternating blocks),
- exact 2x+ integer upscales left unreduced,
- anisotropic 1x2 / 2x1 scanline-doubled frames (e.g. 512x256 stored as 512x512,
  even when 1x HUD text or a thin border is overlaid on top).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from math import gcd
from pathlib import Path

import numpy as np

from pixelarter.formats.pixelart import load_pixelart
from pixelarter.palette.registry import get_builtin_palette

MIN_AUDIT_DIM = 16
MIN_NON_INTEGER_DIM = 32
MIN_SCANLINE_DIM = 64
MIN_STATISTICAL_COLORS = 4
MAX_TRACKED_RUN = 8


@dataclass(frozen=True, slots=True)
class GridAuditResult:
    """Deterministic native-1x grid audit verdict for a single .pixelart work."""

    path: str
    work_id: str
    width: int
    height: int
    palette_size: int
    is_native_1x: bool
    reasons: tuple[str, ...]
    edge_2x2_ratio: float
    run1_ratio_x: float
    run1_ratio_y: float
    row_phase_ratio: float
    col_phase_ratio: float

    def to_dict(self) -> dict:
        data = asdict(self)
        data["reasons"] = list(self.reasons)
        return data


def _short_run_stats(matrix: np.ndarray, transparent_index: int | None) -> tuple[Counter[int], int]:
    counts: Counter[int] = Counter()
    for line in matrix:
        changes = np.flatnonzero(line[1:] != line[:-1]) + 1
        if changes.size == 0:
            continue
        starts = np.empty(changes.size + 1, dtype=np.intp)
        ends = np.empty(changes.size + 1, dtype=np.intp)
        starts[0] = 0
        starts[1:] = changes
        ends[:-1] = changes
        ends[-1] = line.size
        vals = line[starts]
        lengths = ends - starts
        for val, length in zip(vals, lengths, strict=True):
            if transparent_index is not None and int(val) == transparent_index:
                continue
            if 1 <= int(length) <= MAX_TRACKED_RUN:
                counts[int(length)] += 1
    return counts, sum(counts.values())


def _edge_2x2_ratio(indices: np.ndarray) -> float:
    same_2x2 = (
        (indices[:-1, :-1] == indices[1:, :-1])
        & (indices[:-1, :-1] == indices[:-1, 1:])
        & (indices[:-1, :-1] == indices[1:, 1:])
    )
    diff_any = np.zeros(indices.shape, dtype=bool)
    diff_any[:-1, :] |= indices[:-1, :] != indices[1:, :]
    diff_any[1:, :] |= indices[1:, :] != indices[:-1, :]
    diff_any[:, :-1] |= indices[:, :-1] != indices[:, 1:]
    diff_any[:, 1:] |= indices[:, 1:] != indices[:, :-1]

    edge_pixels = int(diff_any.sum())
    if edge_pixels == 0:
        return 0.0

    in_2x2 = np.zeros(indices.shape, dtype=bool)
    in_2x2[:-1, :-1] |= same_2x2
    in_2x2[1:, :-1] |= same_2x2
    in_2x2[:-1, 1:] |= same_2x2
    in_2x2[1:, 1:] |= same_2x2
    return float((diff_any & in_2x2).sum()) / edge_pixels


def _exact_grid_scale(indices: np.ndarray) -> int:
    """Largest aligned square cell size dividing both dimensions and every color boundary."""
    scale = gcd(*indices.shape)
    if scale <= 1:
        return 1
    row_edges = np.flatnonzero(np.any(indices[1:] != indices[:-1], axis=1)) + 1
    col_edges = np.flatnonzero(np.any(indices[:, 1:] != indices[:, :-1], axis=0)) + 1
    if not (row_edges.size or col_edges.size):
        return 1  # A solid fill gives no evidence of a scale.
    return gcd(scale, *row_edges, *col_edges)


def _used_color_count(indices: np.ndarray, transparent_index: int | None) -> int:
    used = np.unique(indices)
    return used.size if transparent_index is None else int(np.count_nonzero(used != transparent_index))


def audit_native_1x_grid(
    indices: np.ndarray,
    palette_size: int,
    *,
    transparent_index: int | None = None,
    path: str = "",
    work_id: str = "",
) -> GridAuditResult:
    """Audit a logical index grid to verify whether it represents native 1x pixel art."""
    arr = np.asarray(indices)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D index array, got shape {arr.shape}")
    height, width = int(arr.shape[0]), int(arr.shape[1])

    large_enough = min(height, width) >= MIN_AUDIT_DIM
    exact_scale = _exact_grid_scale(arr) if large_enough else 1
    # Thick strokes in low-color art are weak statistical evidence. An exact grid
    # can still be established from its boundaries, regardless of the palette.
    if not large_enough or (
        exact_scale == 1 and _used_color_count(arr, transparent_index) < MIN_STATISTICAL_COLORS
    ):
        return GridAuditResult(
            path=path,
            work_id=work_id,
            width=width,
            height=height,
            palette_size=int(palette_size),
            is_native_1x=True,
            reasons=(),
            edge_2x2_ratio=0.0,
            run1_ratio_x=1.0,
            run1_ratio_y=1.0,
            row_phase_ratio=1.0,
            col_phase_ratio=1.0,
        )

    row_diff_even = float((arr[0 : height - 1 : 2] != arr[1:height:2]).mean())
    row_diff_odd = float((arr[1 : height - 1 : 2] != arr[2:height:2]).mean())
    col_diff_even = float((arr[:, 0 : width - 1 : 2] != arr[:, 1:width:2]).mean())
    col_diff_odd = float((arr[:, 1 : width - 1 : 2] != arr[:, 2:width:2]).mean())

    row_max = max(row_diff_even, row_diff_odd)
    col_max = max(col_diff_even, col_diff_odd)
    row_phase_ratio = min(row_diff_even, row_diff_odd) / row_max if row_max >= 0.04 else 1.0
    col_phase_ratio = min(col_diff_even, col_diff_odd) / col_max if col_max >= 0.04 else 1.0

    cx, nx = _short_run_stats(arr, transparent_index)
    cy, ny = _short_run_stats(arr.T, transparent_index)
    run1_ratio_x = cx[1] / nx if nx > 0 else 1.0
    run1_ratio_y = cy[1] / ny if ny > 0 else 1.0
    edge_2x2 = _edge_2x2_ratio(arr)

    reasons: list[str] = []

    if exact_scale > 1:
        reasons.append(f"exact_{exact_scale}x_upscale")
    elif (
        row_max >= 0.04
        and col_max >= 0.04
        and min(row_diff_even, row_diff_odd) == 0.0
        and min(col_diff_even, col_diff_odd) == 0.0
    ):
        # Alternating identical rows and columns also reveal cropped or shifted 2x grids.
        reasons.append("exact_2x_upscale")
    elif (
        height >= MIN_NON_INTEGER_DIM
        and width >= MIN_NON_INTEGER_DIM
        and edge_2x2 >= 0.90
        and nx >= 15
        and ny >= 15
        and (run1_ratio_x < 0.05 or run1_ratio_y < 0.05)
    ):
        reasons.append("non_integer_upscale")

    if height >= MIN_SCANLINE_DIM and (
        (row_phase_ratio <= 0.18 and run1_ratio_y <= 0.15)
        or (row_phase_ratio <= 0.30 and run1_ratio_y <= 0.08)
    ):
        reasons.append("scanline_doubled_y")

    if width >= MIN_SCANLINE_DIM and (
        (col_phase_ratio <= 0.18 and run1_ratio_x <= 0.15)
        or (col_phase_ratio <= 0.30 and run1_ratio_x <= 0.08)
    ):
        reasons.append("scanline_doubled_x")

    return GridAuditResult(
        path=path,
        work_id=work_id,
        width=width,
        height=height,
        palette_size=int(palette_size),
        is_native_1x=len(reasons) == 0,
        reasons=tuple(reasons),
        edge_2x2_ratio=round(edge_2x2, 4),
        run1_ratio_x=round(run1_ratio_x, 4),
        run1_ratio_y=round(run1_ratio_y, 4),
        row_phase_ratio=round(row_phase_ratio, 4),
        col_phase_ratio=round(col_phase_ratio, 4),
    )


def audit_pixelart_file(path: str | Path) -> GridAuditResult:
    """Load a .pixelart file and run `audit_native_1x_grid` on its logical grid."""
    file_path = Path(path)
    work = load_pixelart(str(file_path))
    colors = (
        get_builtin_palette(work.palette_id)
        if work.palette_mode == "builtin"
        else work.palette
    )
    return audit_native_1x_grid(
        work.indices,
        len(colors),
        transparent_index=work.transparent_index,
        path=file_path.as_posix(),
        work_id=file_path.stem,
    )


def audit_corpus_paths(paths: Sequence[str | Path]) -> dict:
    """Audit one or more .pixelart files, directories, or JSONL manifests."""
    from pixelarter.data.corpus import _iter_pixelart_files

    results: list[GridAuditResult] = []
    for raw in paths:
        for fp in _iter_pixelart_files(Path(raw)):
            results.append(audit_pixelart_file(fp))

    flagged = [r for r in results if not r.is_native_1x]
    return {
        "scanned": len(results),
        "passed": len(results) - len(flagged),
        "flagged_count": len(flagged),
        "flagged": [r.to_dict() for r in flagged],
    }
