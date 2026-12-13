"""Score Paired work arrays from inference or embedded PNGs in an existing Lab export."""

from __future__ import annotations

import base64
import io
import json
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from pixelarter.data.pseudo_pixelart import _pack_rgb
from pixelarter.data.single_pixel import isolated_single_pixel_mask

_MASKS = (
    "all",
    "restoration",
    "preservation",
    "preservation_ring",
    "authorial_1px",
    "preservation_1px",
)


def _png(uri: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    prefix = "data:image/png;base64,"
    if not uri.startswith(prefix):
        raise ValueError("Expected an embedded Lab PNG")
    raw = base64.b64decode(uri[len(prefix) :], validate=True)
    with Image.open(io.BytesIO(raw), formats=["PNG"]) as image:
        if shape is not None and image.size != shape[::-1]:
            raise ValueError("Paired Lab PNG dimensions differ from truth")
        return np.asarray(image.convert("RGBA"))


def _structures(
    rgb: np.ndarray, visible: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Alternating cells, 3+1 corners and two orientations of visible pixel boundaries."""
    tl, tr = rgb[:-1, :-1], rgb[:-1, 1:]
    bl, br = rgb[1:, :-1], rgb[1:, 1:]
    horizontal = visible[:, :-1] & visible[:, 1:]
    vertical = visible[:-1] & visible[1:]
    cells = horizontal[:-1] & horizontal[1:]
    checker = cells & (tl == br) & (tr == bl) & (tl != tr)
    # One row is uniform and exactly one pixel of the other row shares its color.
    # An extra corner at a new position is a diagnostic heuristic, not proof of damage.
    corner = cells & (
        ((tl == tr) & ((tl == bl) ^ (tl == br))) | ((bl == br) & ((bl == tl) ^ (bl == tr)))
    )
    edge_x = (rgb[:, :-1] != rgb[:, 1:]) & horizontal
    edge_y = (rgb[:-1] != rgb[1:]) & vertical
    return checker, corner, edge_x, edge_y


def _boundary_counts(target: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Exact and greedy 1px-tolerant [TP, FP, FN] for one orientation.

    Lock exact matches first. For each remaining reference segment look for a prediction
    above, below, left, right, then NW, NE, SW, SE. Each offset gives disjoint pairs.
    Remove both endpoints before the next offset. This is deterministic, not optimal.
    """
    missing = target & ~pred
    extra = np.pad(pred & ~target, 1)
    tp = np.count_nonzero(target & pred)
    fp, fn = np.count_nonzero(extra), np.count_nonzero(missing)
    if fp and fn:
        h, w = missing.shape
        offsets = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
        for dy, dx in offsets:
            candidates = extra[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            match = missing & candidates
            missing ^= match
            candidates ^= match
    added = fn - np.count_nonzero(missing)
    return np.array([[tp, fp, fn], [tp + added, fp - added, fn - added]], dtype=np.int64)


def _counts(
    truth: np.ndarray,
    visible: np.ndarray,
    isolated: np.ndarray,
    source: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
) -> dict[str, np.ndarray]:
    changed = visible & (source != truth)  # before nearest-palette projection
    kept = visible & ~changed
    neighbors = np.lib.stride_tricks.sliding_window_view(np.pad(changed, 1), (3, 3))
    hit_a, hit_b = a == truth, b == truth
    masks = {
        "all": visible,
        "restoration": changed,
        "preservation": kept,
        "preservation_ring": kept & neighbors.any(axis=(-2, -1)),
        "authorial_1px": isolated,
        "preservation_1px": kept & isolated,
    }
    counts = {
        key: np.array([mask.sum(), (mask & hit_a).sum(), (mask & hit_b).sum()], dtype=np.int64)
        for key, mask in masks.items()
    }
    checker, corner, edge_x, edge_y = _structures(truth, visible)
    patterns, extra_corners, boundaries = [], [], []
    for rgb in (a, b):
        pattern, turns, x, y = _structures(rgb, visible)
        patterns.append(
            [(checker & pattern).sum(), (~checker & pattern).sum(), (checker & ~pattern).sum()]
        )
        extra_corners.append((turns & ~corner).sum())
        boundaries.append(_boundary_counts(edge_x, x) + _boundary_counts(edge_y, y))
    counts["dither_2x2"] = np.array(patterns, dtype=np.int64)
    counts["extra_l_corners_2x2"] = np.array(extra_corners, dtype=np.int64)
    counts["boundary_4"], counts["boundary_4_tol1"] = np.stack(boundaries, axis=1)
    return counts


def _pct(hits: int, total: int) -> float | None:
    return round(100 * hits / total, 4) if total else None


def _structure_score(tp: int, fp: int, fn: int) -> dict:
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision_pct": _pct(tp, tp + fp),
        "recall_pct": _pct(tp, tp + fn),
        "f1_pct": _pct(2 * tp, 2 * tp + fp + fn),
    }


def _summarize(rows: list[dict[str, np.ndarray]]) -> dict[str, Any]:
    result: dict[str, Any] = {"works": len(rows)}
    for key in _MASKS:
        counts = np.stack([row[key] for row in rows])
        # A work without eligible pixels has no score, including for purposes of ties.
        n, a, b = counts[counts[:, 0] > 0].T
        total, hits_a, hits_b = counts.sum(axis=0).tolist()
        result[key] = {
            "pixels": total,
            "hits_a": hits_a,
            "hits_b": hits_b,
            "net_b_minus_a": hits_b - hits_a,
            "micro_a_pct": _pct(hits_a, total),
            "micro_b_pct": _pct(hits_b, total),
            "macro_a_pct": round(float((a / n).mean()) * 100, 4) if total else None,
            "macro_b_pct": round(float((b / n).mean()) * 100, 4) if total else None,
            "a_wins": int((a > b).sum()),
            "b_wins": int((b > a).sum()),
            "ties": int((a == b).sum()),
            "excluded": len(rows) - len(n),
        }
    for key in ("dither_2x2", "boundary_4", "boundary_4_tol1"):
        a_counts, b_counts = np.sum([row[key] for row in rows], axis=0).tolist()
        result[key] = {"a": _structure_score(*a_counts), "b": _structure_score(*b_counts)}
    corners = np.sum([row["extra_l_corners_2x2"] for row in rows], axis=0)
    result["extra_l_corners_2x2"] = {"a": int(corners[0]), "b": int(corners[1])}
    return result


ScoredCase = tuple[str, np.ndarray, np.ndarray, np.ndarray]
ScoredWork = tuple[np.ndarray, Iterable[ScoredCase]]


def selective_scores(works: Iterable[ScoredWork]) -> dict[str, Any]:
    """Pool cases per work before taking macro means. Inputs and predictions are RGB(A)."""
    by_case = defaultdict(list)
    overall = []
    for rgba, cases in works:
        truth, visible = _pack_rgb(rgba), rgba[:, :, 3] != 0
        isolated = isolated_single_pixel_mask(rgba[:, :, :3], visible)
        pooled = {}
        for name, source, pred_a, pred_b in cases:
            counts = _counts(
                truth, visible, isolated, _pack_rgb(source), _pack_rgb(pred_a), _pack_rgb(pred_b)
            )
            by_case[name].append(counts)
            for key, value in counts.items():
                pooled[key] = pooled.get(key, 0) + value
        if not pooled:
            raise ValueError("Missing cases in Paired work")
        overall.append(pooled)
    if not overall:
        raise ValueError("No Paired works to score")
    return {
        "overall": _summarize(overall),
        "cases": {name: _summarize(rows) for name, rows in by_case.items()},
    }


def _decoded_cases(work: dict, shape: tuple[int, ...], a: str, b: str) -> Iterator[ScoredCase]:
    for name, case in work["cases"].items():
        models = case["models"]
        if a not in models or b not in models:
            raise ValueError(f"Missing Paired prediction for one of {(a, b)!r}")
        yield (
            name,
            _png(case["input"], shape),
            _png(models[a]["image"], shape),
            _png(models[b]["image"], shape),
        )


def selective_report(
    lab_dir: Path, model_a: str | None = None, model_b: str | None = None
) -> dict[str, Any]:
    """Pool cases within each work before taking overall macro means and counting wins."""
    source = (lab_dir / "lab-data.js").read_text(encoding="utf-8-sig").strip()
    prefix = "window.__PIXELARTER_LAB_DATA__ = "
    if not source.startswith(prefix):
        raise ValueError("Expected a published lab-data.js")
    data = json.loads(source[len(prefix) :].removesuffix(";"))
    paired = data.get("paired") or {}
    if not paired.get("works"):
        raise ValueError("No Paired works in lab-data.js")
    a = model_a or data.get("default_a") or paired.get("model_a")
    b = model_b or data.get("default_b") or paired.get("model_b")
    if not a or not b or a == b:
        raise ValueError("Select two distinct model aliases")

    def decoded() -> Iterator[ScoredWork]:
        for work in paired["works"]:
            rgba = _png(work["truth"])
            yield rgba, _decoded_cases(work, rgba.shape[:2], a, b)

    return {
        "metric_set": "selective-v2",
        "source_generated_at": data.get("generated_at"),
        "benchmark": paired.get("benchmark"),
        "benchmark_sha256": paired.get("benchmark_sha256"),
        "model_a": a,
        "model_b": b,
        **selective_scores(decoded()),
    }
