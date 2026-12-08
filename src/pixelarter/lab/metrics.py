"""Paired, Wild, single-pixel, and external-tag metrics for Pixelarter Lab."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pixelarter.data.single_pixel import (
    evaluate_single_pixel_metrics,
    isolated_single_pixel_mask,
)
from pixelarter.lab.cache import project_to_palette


def _visible(shape: tuple[int, int], visible_mask: np.ndarray | None) -> np.ndarray:
    if visible_mask is None:
        return np.ones(shape, dtype=bool)
    return np.asarray(visible_mask, dtype=bool)


def paired_ab_breakdown(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    target_rgb: np.ndarray,
    visible_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare model A vs model B cell-by-cell against target on visible pixels."""
    vis = _visible(target_rgb.shape[:2], visible_mask)
    total = int(vis.sum())
    a_ok = np.all(pred_a == target_rgb, axis=-1) & vis
    b_ok = np.all(pred_b == target_rgb, axis=-1) & vis
    same_ab = np.all(pred_a == pred_b, axis=-1) & vis

    both_right = int((a_ok & b_ok).sum())
    a_right_b_wrong = int((a_ok & (~b_ok)).sum())
    a_wrong_b_right = int(((~a_ok) & b_ok).sum())
    both_wrong = vis & (~a_ok) & (~b_ok)
    both_wrong_same = int((both_wrong & same_ab).sum())
    both_wrong_diff = int((both_wrong & (~same_ab)).sum())
    denom = max(1, total)
    return {
        "visible_pixels": total,
        "both_right": both_right,
        "a_right_b_wrong": a_right_b_wrong,
        "a_wrong_b_right": a_wrong_b_right,
        "both_wrong_same": both_wrong_same,
        "both_wrong_diff": both_wrong_diff,
        "net_b_minus_a_cells": a_wrong_b_right - a_right_b_wrong,
        "net_b_minus_a_pct": round(100.0 * (a_wrong_b_right - a_right_b_wrong) / denom, 4),
        "a_right_b_wrong_pct": round(100.0 * a_right_b_wrong / denom, 4),
        "a_wrong_b_right_pct": round(100.0 * a_wrong_b_right / denom, 4),
    }


def paired_vs_nearest_palette(
    pred_rgb: np.ndarray,
    input_rgb: np.ndarray,
    target_rgb: np.ndarray,
    palette: np.ndarray,
    visible_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Count cells where the model damaged or fixed `nearest_palette(input)`."""
    vis = _visible(target_rgb.shape[:2], visible_mask)
    np_rgb = project_to_palette(input_rgb, palette, vis)
    return paired_ab_breakdown(np_rgb, pred_rgb, target_rgb, vis)


def paired_single_pixel_summary(
    pred_rgb: np.ndarray,
    target_rgb: np.ndarray,
    visible_mask: np.ndarray | None = None,
) -> dict[str, int | float | None]:
    """Delegate 1px authorial preservation and spurious dot metrics to `single_pixel`."""
    return evaluate_single_pixel_metrics(pred_rgb, target_rgb, visible_mask=visible_mask)


def worst_window_hotspot(
    mask_2d: np.ndarray,
    window: int = 32,
) -> dict[str, int]:
    """Locate the (x, y) top-left of the window with the highest count in `mask_2d`."""
    arr = np.asarray(mask_2d, dtype=np.int32)
    h, w = arr.shape
    win_h = min(window, h)
    win_w = min(window, w)
    if h == 0 or w == 0 or int(arr.sum()) == 0:
        return {"x": 0, "y": 0, "width": win_w, "height": win_h, "count": 0}

    integral = np.pad(arr, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    sums = (
        integral[win_h:, win_w:]
        - integral[:-win_h, win_w:]
        - integral[win_h:, :-win_w]
        + integral[:-win_h, :-win_w]
    )
    flat_idx = int(np.argmax(sums))
    best_y, best_x = divmod(flat_idx, sums.shape[1])
    return {
        "x": int(best_x),
        "y": int(best_y),
        "width": int(win_w),
        "height": int(win_h),
        "count": int(sums[best_y, best_x]),
    }


def _extract_points(mask: np.ndarray, rgb: np.ndarray, limit: int = 64) -> list[dict[str, Any]]:
    coords = np.argwhere(mask)
    points: list[dict[str, Any]] = []
    for y, x in coords[:limit]:
        r, g, b = (int(rgb[y, x, 0]), int(rgb[y, x, 1]), int(rgb[y, x, 2]))
        points.append({"x": int(x), "y": int(y), "rgb": [r, g, b]})
    return points


def wild_model_metrics(
    input_rgb: np.ndarray,
    pred_rgb: np.ndarray,
    second_pass_rgb: np.ndarray | None = None,
    visible_mask: np.ndarray | None = None,
    point_limit: int = 64,
) -> dict[str, Any]:
    """Reference-free Wild metrics: change vs input, 1px appeared/disappeared, idempotency."""
    vis = _visible(input_rgb.shape[:2], visible_mask)
    total = int(vis.sum())
    denom = max(1, total)

    changed_mask = np.any(pred_rgb != input_rgb, axis=-1) & vis
    changed_cells = int(changed_mask.sum())

    in_iso = isolated_single_pixel_mask(input_rgb, vis)
    out_iso = isolated_single_pixel_mask(pred_rgb, vis)
    appeared_mask = out_iso & (~in_iso)
    disappeared_mask = in_iso & (~out_iso)

    result: dict[str, Any] = {
        "visible_pixels": total,
        "changed_from_input_cells": changed_cells,
        "changed_from_input_pct": round(100.0 * changed_cells / denom, 4),
        "input_1px_count": int(in_iso.sum()),
        "output_1px_count": int(out_iso.sum()),
        "appeared_1px_count": int(appeared_mask.sum()),
        "disappeared_1px_count": int(disappeared_mask.sum()),
        "appeared_1px_samples": _extract_points(appeared_mask, pred_rgb, limit=point_limit),
        "disappeared_1px_samples": _extract_points(disappeared_mask, input_rgb, limit=point_limit),
        "idempotency_changed_cells": None,
        "idempotency_changed_pct": None,
    }
    if second_pass_rgb is not None:
        idem_mask = np.any(second_pass_rgb != pred_rgb, axis=-1) & vis
        idem_cells = int(idem_mask.sum())
        result["idempotency_changed_cells"] = idem_cells
        result["idempotency_changed_pct"] = round(100.0 * idem_cells / denom, 4)
    return result


def wild_ab_diff(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    visible_mask: np.ndarray | None = None,
    window: int = 32,
) -> dict[str, Any]:
    """Compare two models on a Wild work without ground truth."""
    vis = _visible(pred_a.shape[:2], visible_mask)
    total = int(vis.sum())
    diff_mask = np.any(pred_a != pred_b, axis=-1) & vis
    diff_cells = int(diff_mask.sum())
    hotspot = worst_window_hotspot(diff_mask, window=window)
    return {
        "visible_pixels": total,
        "diff_cells": diff_cells,
        "diff_pct": round(100.0 * diff_cells / max(1, total), 4),
        "hotspot": hotspot,
    }


@dataclass(frozen=True)
class TagRegion:
    """One tagged region on a paired benchmark work (stored outside frozen calib43)."""

    work_id: str
    tag: str
    x: int
    y: int
    width: int
    height: int
    label: str = ""


@dataclass(frozen=True)
class PairedTagSet:
    """External versioned tag annotations bound to a benchmark SHA-256."""

    version: str
    benchmark: str
    benchmark_sha256: str
    regions: tuple[TagRegion, ...] = ()

    @classmethod
    def load(cls, path: Path) -> PairedTagSet:
        raw = json.loads(path.read_text(encoding="utf-8"))
        regions = tuple(
            TagRegion(
                work_id=str(item["work_id"]),
                tag=str(item["tag"]),
                x=int(item["x"]),
                y=int(item["y"]),
                width=int(item["width"]),
                height=int(item["height"]),
                label=str(item.get("label", "")),
            )
            for item in raw.get("regions", [])
        )
        return cls(
            version=str(raw["version"]),
            benchmark=str(raw["benchmark"]),
            benchmark_sha256=str(raw["benchmark_sha256"]),
            regions=regions,
        )

    def validate_benchmark(self, benchmark: str, benchmark_sha256: str) -> None:
        if self.benchmark != benchmark or self.benchmark_sha256 != benchmark_sha256:
            raise ValueError(
                f"Tag set {self.version} targets {self.benchmark}@{self.benchmark_sha256}, "
                f"got {benchmark}@{benchmark_sha256}"
            )

    def mask_for(self, work_id: str, tag: str, shape: tuple[int, int]) -> np.ndarray:
        h, w = shape
        mask = np.zeros((h, w), dtype=bool)
        for region in self.regions:
            if region.work_id == work_id and region.tag == tag:
                y0 = max(0, region.y)
                y1 = min(h, region.y + region.height)
                x0 = max(0, region.x)
                x1 = min(w, region.x + region.width)
                if y1 > y0 and x1 > x0:
                    mask[y0:y1, x0:x1] = True
        return mask
