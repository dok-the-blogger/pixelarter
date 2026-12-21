"""Stage 9A-9E selector & proposal diagnostic probe (plus bounded local pre-flight).

Triggered inside an isolated Lab directory by placing `selector_probe.json`.
Reuses an existing Pass-1 `F_raw` cache read-only when provided, runs a single
Pass-2 forward pass per input via `SelectiveMultiScaleRefinerCNN.infer_full_canvas_aux`,
and records `edit_prob` quantiles, `proposed_rgb` quality before gating, and a
full `gate_threshold` / `hysteresis_grid` sweep across long/short gaps, curved arc gaps,
clean arcs, free line tips, protected openings, clean, and JPEG.

When `preflight_train` is explicitly set inside an isolated `lab-9e-preflight*`
probe-only directory, runs a strictly bounded local training pre-flight on a
verified training-only subset (enforcing zero holdout overlap) and validates the
`< 160 MB` FP32 `weights_only=True` checkpoint export contract before running the probe.
"""

from __future__ import annotations

import hashlib
import json
import random as py_random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pixelarter.config import (
    Config,
    DataLoaderConfig,
    DatasetConfig,
    DegradationConfig,
    ModelConfig,
    TrainingConfig,
)
from pixelarter.data.corpus import resolve_pixelart_sources_with_pools
from pixelarter.data.single_pixel import isolated_single_pixel_mask
from pixelarter.data.strokes import (
    ArcStroke,
    arc_candidates,
    corrupt_arcs,
    protected_line_tips,
)
from pixelarter.lab.cache import RawPredKey, TwoLevelCache, hash_rgb_bytes, project_to_palette
from pixelarter.lab.paired import load_paired_suite
from pixelarter.lab.registry import ModelEntry, ModelRegistry, atomic_write_json, sha256_file
from pixelarter.lab.stage9_diagnostics import LENGTHS as LONG_GAP_LENGTHS
from pixelarter.lab.stage9_diagnostics import openings, score_gaps, score_openings
from pixelarter.lab.strokes import VERSION as STROKES_VERSION
from pixelarter.lab.strokes import fingerprinted_inputs
from pixelarter.models.selective_refiner import filter_unbacked_bridges, hysteresis_gate_mask

DEFAULT_THRESHOLDS = (0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
_PROB_BUCKETS = (
    "long_gap_missing",
    "short_gap_missing",
    "protected_openings",
    "clean_f_correct",
    "clean_f_error",
    "jpeg_f_error",
    "jpeg_f_correct",
)
_ARC_TIP_PROB_BUCKETS = (
    "protected_line_tips",
    "arc_gap_missing",
    "arc_chord_protected",
)
_SCOPES = ("long_gaps", "short_gaps", "openings", "clean", "jpeg")
_ARC_TIP_SCOPES = ("line_tips", "clean_arcs", "arc_gaps")
_FORBIDDEN_PREFLIGHT_TOKENS = ("holdout", "calib43", "calib45", "calib_art", "reserve")


@dataclass(frozen=True)
class _HysteresisSpec:
    name: str
    high: float
    low: float
    connectivity: int = 8
    max_component_pixels: int | None = None
    bridge_guard_delta: float | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "high": self.high,
            "low": self.low,
            "connectivity": self.connectivity,
        }
        if self.max_component_pixels is not None:
            payload["max_component_pixels"] = self.max_component_pixels
        if self.bridge_guard_delta is not None:
            payload["bridge_guard_delta"] = self.bridge_guard_delta
        return payload


def _apply_hysteresis_spec(
    spec: _HysteresisSpec,
    prob: np.ndarray,
    vis: np.ndarray,
    f_raw: np.ndarray,
    prop: np.ndarray,
    source_rgb: np.ndarray,
) -> np.ndarray:
    active = hysteresis_gate_mask(
        prob,
        vis,
        spec.low,
        spec.high,
        connectivity=spec.connectivity,
        max_component_pixels=spec.max_component_pixels,
    )
    if spec.bridge_guard_delta is not None and spec.bridge_guard_delta > 0.0 and np.any(active):
        active = filter_unbacked_bridges(
            active,
            f_raw,
            prop,
            source_rgb,
            vis,
            min_evidence_delta=spec.bridge_guard_delta,
            connectivity=spec.connectivity,
        )
    return active


def _parse_hysteresis_grid(raw_grid: list[dict[str, Any]] | None) -> list[_HysteresisSpec]:
    if not raw_grid:
        return []
    specs: list[_HysteresisSpec] = []
    seen: set[str] = set()
    for item in raw_grid:
        high = float(item["high"])
        low = float(item["low"])
        if high < low:
            raise ValueError(f"Hysteresis high ({high}) must be >= low ({low})")
        conn = int(item.get("connectivity", 8))
        if conn not in (4, 8):
            raise ValueError(f"Hysteresis connectivity must be 4 or 8, got {conn!r}")
        raw_cap = item.get("max_component_pixels")
        cap = None if raw_cap is None else int(raw_cap)
        if cap is not None and cap < 1:
            raise ValueError(f"Hysteresis max_component_pixels must be >= 1, got {cap!r}")
        raw_bg = item.get("bridge_guard_delta")
        bg = None if raw_bg is None else float(raw_bg)
        if bg is not None and bg < 0.0:
            raise ValueError(f"Hysteresis bridge_guard_delta must be >= 0, got {bg!r}")
        default_name = f"h{high:g}_l{low:g}_c{cap}" if cap is not None else f"h{high:g}_l{low:g}"
        if bg is not None and bg > 0.0:
            default_name = f"{default_name}_bg{bg:g}"
        name = str(item.get("name") or default_name)
        if name in seen:
            raise ValueError(f"Duplicate hysteresis_grid entry name: {name!r}")
        seen.add(name)
        specs.append(
            _HysteresisSpec(
                name=name,
                high=high,
                low=low,
                connectivity=conn,
                max_component_pixels=cap,
                bridge_guard_delta=bg,
            )
        )
    return specs


@dataclass
class _SuiteAccum:
    thresholds: list[float]
    hysteresis_specs: list[_HysteresisSpec] = field(default_factory=list)
    include_arc_tip_cases: bool = False
    prob_buckets: dict[str, list[np.ndarray]] = field(init=False)
    proposal_long: Counter = field(default_factory=Counter)
    proposal_short: Counter = field(default_factory=Counter)
    proposal_arc: Counter = field(default_factory=Counter)
    f_raw_cache_hits: int = 0
    f_raw_cache_misses: int = 0
    sweep: dict[str, dict[str, Counter]] = field(init=False)
    hysteresis_sweep: dict[str, dict[str, Counter]] = field(init=False)
    f_baseline: dict[str, Counter] = field(init=False)

    def __post_init__(self) -> None:
        buckets = _PROB_BUCKETS + (_ARC_TIP_PROB_BUCKETS if self.include_arc_tip_cases else ())
        scopes = _SCOPES + (_ARC_TIP_SCOPES if self.include_arc_tip_cases else ())
        self.prob_buckets = {k: [] for k in buckets}
        self.sweep = {f"{t:g}": {s: Counter() for s in scopes} for t in self.thresholds}
        self.hysteresis_sweep = {
            spec.name: {s: Counter() for s in scopes} for spec in self.hysteresis_specs
        }
        self.f_baseline = {s: Counter() for s in scopes}


def _prob_summary(values: list[np.ndarray], thresholds: list[float]) -> dict[str, Any]:
    non_empty = [v.reshape(-1) for v in values if v.size > 0]
    if not non_empty:
        return {"count": 0}
    arr = np.concatenate(non_empty).astype(np.float64, copy=False)
    pcts = np.percentile(arr, [0, 10, 25, 50, 75, 90, 95, 99, 100])
    return {
        "count": int(arr.size),
        "mean": round(float(arr.mean()), 6),
        "min": round(float(pcts[0]), 6),
        "p10": round(float(pcts[1]), 6),
        "p25": round(float(pcts[2]), 6),
        "p50": round(float(pcts[3]), 6),
        "p75": round(float(pcts[4]), 6),
        "p90": round(float(pcts[5]), 6),
        "p95": round(float(pcts[6]), 6),
        "p99": round(float(pcts[7]), 6),
        "max": round(float(pcts[8]), 6),
        "count_ge": {f"{t:g}": int(np.count_nonzero(arr >= t)) for t in thresholds},
        "frac_ge": {f"{t:g}": round(float(np.mean(arr >= t)), 6) for t in thresholds},
    }


def _resolve_relative_path(lab_dir: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (lab_dir / path).resolve()


def _get_f_raw_readonly_first(
    runner: Any,
    registry: ModelRegistry,
    base_entry: ModelEntry,
    input_rgb: np.ndarray,
    palette: np.ndarray,
    visible: np.ndarray,
    ro_cache: TwoLevelCache | None,
    acc: _SuiteAccum,
) -> np.ndarray:
    if ro_cache is not None:
        h, w = input_rgb.shape[:2]
        raw_key = RawPredKey(
            weights_sha256=runner._weights_sha(base_entry),
            input_rgb_sha256=hash_rgb_bytes(input_rgb),
            height=h,
            width=w,
            window=base_entry.input_size,
            target=base_entry.target_size,
            polish_strength=base_entry.polish_strength,
            refine_mode=base_entry.refine_mode,
            batch_size=runner.batch_size,
        )
        cached = ro_cache.get_raw(raw_key)
        if cached is not None:
            acc.f_raw_cache_hits += 1
            return cached
    acc.f_raw_cache_misses += 1
    raw, _ = runner.infer_cached(base_entry, input_rgb, palette, visible, registry=registry)
    return raw


def _gap_mask_from_events(
    shape: tuple[int, int], events: list[Any], lengths: tuple[int, ...]
) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    for event in events:
        if event.length in lengths:
            for y, x in event.path()[1:-1]:
                mask[y, x] = True
    return mask


def _openings_mask(shape: tuple[int, int], spans: list[Any]) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    for span in spans:
        for y, x in span.path()[1:-1]:
            mask[y, x] = True
    return mask


def _spurious_and_authorial_1px(
    truth_rgb: np.ndarray, pred_rgb: np.ndarray, vis: np.ndarray, truth_iso: np.ndarray
) -> tuple[int, int]:
    pred_iso = isolated_single_pixel_mask(pred_rgb, vis)
    spurious = int(np.count_nonzero(pred_iso & ~truth_iso & vis))
    authorial_matched = int(
        np.count_nonzero(truth_iso & np.all(pred_rgb == truth_rgb, axis=-1) & vis)
    )
    return spurious, authorial_matched


def _score_short_gaps(truth: np.ndarray, projected: np.ndarray, events: list[Any]) -> Counter:
    counts: Counter = Counter()
    for e in events:
        if e.length not in (1, 2):
            continue
        coords = tuple(np.array(e.path()).T)
        hits = np.all(truth[coords] == projected[coords], axis=1)
        inner = int(hits[1:-1].sum())
        counts.update(
            events=1,
            inner_pixels=e.length,
            inner_hits=inner,
            any_hit=int(inner > 0),
            whole=int(hits.all()),
        )
    return counts


def _score_line_tips(truth: np.ndarray, projected: np.ndarray, tips: list[Any]) -> Counter:
    counts: Counter = Counter()
    for tip in tips:
        coords = tuple(np.array(tip.path()[1:-1]).T)
        changed = int(np.count_nonzero(np.any(projected[coords] != truth[coords], axis=1)))
        counts.update(
            events=1,
            tip_extended_events=int(changed > 0),
            changed_pixels=changed,
            unchanged_events=int(changed == 0),
        )
    return counts


def _score_clean_arcs(truth: np.ndarray, projected: np.ndarray, arcs: list[ArcStroke]) -> Counter:
    counts: Counter = Counter()
    for arc in arcs:
        arc_coords = tuple(np.array(arc.arc_path).T)
        chord_coords = tuple(np.array(arc.chord_path).T)
        apex_shaved = bool(np.any(projected[arc_coords] != truth[arc_coords]))
        chord_intrusion = bool(np.any(projected[chord_coords] != truth[chord_coords]))
        counts.update(
            events=1,
            apex_shaved=int(apex_shaved),
            chord_intrusion=int(chord_intrusion),
            flattened=int(apex_shaved and chord_intrusion),
            intact=int(not apex_shaved and not chord_intrusion),
        )
    return counts


def _score_arc_gaps(truth: np.ndarray, projected: np.ndarray, arcs: list[ArcStroke]) -> Counter:
    counts: Counter = Counter()
    for arc in arcs:
        arc_coords = tuple(np.array(arc.arc_path).T)
        chord_coords = tuple(np.array(arc.chord_path).T)
        ink = truth[arc.anchor_a]
        arc_hits = np.all(projected[arc_coords] == truth[arc_coords], axis=1)
        anchors_ok = bool(
            np.array_equal(projected[arc.anchor_a], ink)
            and np.array_equal(projected[arc.anchor_b], truth[arc.anchor_b])
        )
        chord_clean = bool(np.all(projected[chord_coords] == truth[chord_coords]))
        chord_shortcut = bool(np.any(np.all(projected[chord_coords] == ink, axis=1)))
        inner = int(arc_hits.sum())
        counts.update(
            events=1,
            inner_pixels=arc.length,
            inner_hits=inner,
            any_hit=int(inner > 0),
            arc_whole=int(bool(arc_hits.all()) and anchors_ok and chord_clean),
            chord_shortcut=int(chord_shortcut),
        )
    return counts


def _arc_masks(shape: tuple[int, int], arcs: list[ArcStroke]) -> tuple[np.ndarray, np.ndarray]:
    arc_mask = np.zeros(shape, dtype=bool)
    chord_mask = np.zeros(shape, dtype=bool)
    for arc in arcs:
        for y, x in arc.arc_path:
            arc_mask[y, x] = True
        for y, x in arc.chord_path:
            chord_mask[y, x] = True
    return arc_mask, chord_mask


def _infer_pass2(
    runner: Any,
    pass2_entry: ModelEntry,
    pass2_model: Any,
    f_raw: np.ndarray,
    source_rgb: np.ndarray,
    vis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    extra_kwargs: dict[str, Any] = {}
    if pass2_entry.refine_mode is not None:
        extra_kwargs["refine_mode"] = pass2_entry.refine_mode
    _, prob, prop = pass2_model.infer_full_canvas_aux(
        f_raw,
        source_rgb=source_rgb,
        visible_mask=vis,
        window=pass2_entry.input_size,
        target=pass2_entry.target_size,
        device=runner.device,
        batch_size=runner.batch_size,
        polish_strength=pass2_entry.polish_strength,
        **extra_kwargs,
    )
    return prob, prop


def _probe_clean_case(
    runner: Any,
    registry: ModelRegistry,
    pass2_entry: ModelEntry,
    base_entry: ModelEntry,
    pass2_model: Any,
    truth_rgb: np.ndarray,
    vis: np.ndarray,
    palette: np.ndarray,
    truth_iso: np.ndarray,
    ro_cache: TwoLevelCache | None,
    acc: _SuiteAccum,
) -> None:
    opening_spans = list(openings(truth_rgb, vis))
    open_mask = _openings_mask(vis.shape, opening_spans)
    tip_spans = (
        list(protected_line_tips(truth_rgb, vis, length=3)) if acc.include_arc_tip_cases else []
    )
    tip_mask = _openings_mask(vis.shape, tip_spans) if tip_spans else None
    clean_arc_spans = (
        list(arc_candidates(truth_rgb, vis, lengths=(1, 2, 3))) if acc.include_arc_tip_cases else []
    )
    f_raw = _get_f_raw_readonly_first(
        runner, registry, base_entry, truth_rgb, palette, vis, ro_cache, acc
    )
    f_proj = project_to_palette(f_raw, palette, vis)
    f_ok = np.all(f_proj == truth_rgb, axis=-1) & vis
    f_spur, f_auth = _spurious_and_authorial_1px(truth_rgb, f_proj, vis, truth_iso)
    acc.f_baseline["clean"].update(
        visible=int(vis.sum()),
        correct=int(f_ok.sum()),
        spurious_1px=f_spur,
        authorial_1px=f_auth,
    )
    for counts in score_openings(truth_rgb, f_proj, opening_spans).values():
        acc.f_baseline["openings"].update(counts)
    if acc.include_arc_tip_cases:
        acc.f_baseline["line_tips"].update(_score_line_tips(truth_rgb, f_proj, tip_spans))
        acc.f_baseline["clean_arcs"].update(_score_clean_arcs(truth_rgb, f_proj, clean_arc_spans))

    prob, prop = _infer_pass2(runner, pass2_entry, pass2_model, f_raw, truth_rgb, vis)
    acc.prob_buckets["clean_f_correct"].append(prob[f_ok])
    acc.prob_buckets["clean_f_error"].append(prob[vis & ~f_ok])
    if np.any(open_mask):
        acc.prob_buckets["protected_openings"].append(prob[open_mask])
    if tip_mask is not None and np.any(tip_mask):
        acc.prob_buckets["protected_line_tips"].append(prob[tip_mask])

    prop_proj = project_to_palette(prop, palette, vis)

    def _record_clean(bucket: dict[str, Counter], active: np.ndarray) -> None:
        proj_t = np.where(active[..., None], prop_proj, f_proj)
        ok_t = np.all(proj_t == truth_rgb, axis=-1) & vis
        spur_t, auth_t = _spurious_and_authorial_1px(truth_rgb, proj_t, vis, truth_iso)
        bucket["clean"].update(
            edited_pixels=int(active.sum()),
            repaired=int((~f_ok & ok_t & vis).sum()),
            damaged=int((f_ok & ~ok_t & vis).sum()),
            spurious_1px_delta=spur_t - f_spur,
            authorial_1px_delta=auth_t - f_auth,
        )
        for counts in score_openings(truth_rgb, proj_t, opening_spans).values():
            bucket["openings"].update(counts)
        if acc.include_arc_tip_cases:
            bucket["line_tips"].update(_score_line_tips(truth_rgb, proj_t, tip_spans))
            bucket["clean_arcs"].update(_score_clean_arcs(truth_rgb, proj_t, clean_arc_spans))

    for t in acc.thresholds:
        _record_clean(acc.sweep[f"{t:g}"], (prob >= t) & vis)
    for spec in acc.hysteresis_specs:
        active = _apply_hysteresis_spec(spec, prob, vis, f_raw, prop, truth_rgb)
        _record_clean(acc.hysteresis_sweep[spec.name], active)


def _probe_gap_case(
    runner: Any,
    registry: ModelRegistry,
    pass2_entry: ModelEntry,
    base_entry: ModelEntry,
    pass2_model: Any,
    truth_rgb: np.ndarray,
    gap_rgb: np.ndarray,
    gap_events: list[Any],
    vis: np.ndarray,
    palette: np.ndarray,
    ro_cache: TwoLevelCache | None,
    acc: _SuiteAccum,
) -> None:
    if not gap_events:
        return
    f_raw = _get_f_raw_readonly_first(
        runner, registry, base_entry, gap_rgb, palette, vis, ro_cache, acc
    )
    f_proj = project_to_palette(f_raw, palette, vis)
    for counts in score_gaps(truth_rgb, gap_rgb, f_raw, f_proj, gap_events, palette).values():
        acc.f_baseline["long_gaps"].update(counts)
    acc.f_baseline["short_gaps"].update(_score_short_gaps(truth_rgb, f_proj, gap_events))

    prob, prop = _infer_pass2(runner, pass2_entry, pass2_model, f_raw, gap_rgb, vis)
    prop_proj = project_to_palette(prop, palette, vis)
    f_ok = np.all(f_proj == truth_rgb, axis=-1) & vis
    long_missing = _gap_mask_from_events(vis.shape, gap_events, LONG_GAP_LENGTHS) & ~f_ok & vis
    short_missing = _gap_mask_from_events(vis.shape, gap_events, (1, 2)) & ~f_ok & vis

    if np.any(long_missing):
        acc.prob_buckets["long_gap_missing"].append(prob[long_missing])
        d_f = (
            (f_raw[long_missing].astype(np.int32) - truth_rgb[long_missing].astype(np.int32)) ** 2
        ).sum(axis=-1)
        d_p = (
            (prop[long_missing].astype(np.int32) - truth_rgb[long_missing].astype(np.int32)) ** 2
        ).sum(axis=-1)
        acc.proposal_long.update(
            missing_pixels=int(long_missing.sum()),
            proposed_exact_proj_hits=int(
                np.all(prop_proj[long_missing] == truth_rgb[long_missing], axis=-1).sum()
            ),
            proposed_matches_f_proj=int(
                np.all(prop_proj[long_missing] == f_proj[long_missing], axis=-1).sum()
            ),
            proposed_matches_gap_bg=int(
                np.all(prop_proj[long_missing] == gap_rgb[long_missing], axis=-1).sum()
            ),
            proposed_closer_rgb=int((d_p < d_f).sum()),
            proposed_further_rgb=int((d_p > d_f).sum()),
            proposed_same_rgb=int((d_p == d_f).sum()),
        )

    if np.any(short_missing):
        acc.prob_buckets["short_gap_missing"].append(prob[short_missing])
        acc.proposal_short.update(
            missing_pixels=int(short_missing.sum()),
            proposed_exact_proj_hits=int(
                np.all(prop_proj[short_missing] == truth_rgb[short_missing], axis=-1).sum()
            ),
            proposed_matches_f_proj=int(
                np.all(prop_proj[short_missing] == f_proj[short_missing], axis=-1).sum()
            ),
        )

    def _record_gap(bucket: dict[str, Counter], active: np.ndarray) -> None:
        raw_t = np.where(active[..., None], prop, f_raw)
        proj_t = np.where(active[..., None], prop_proj, f_proj)
        for counts in score_gaps(truth_rgb, gap_rgb, raw_t, proj_t, gap_events, palette).values():
            bucket["long_gaps"].update(counts)
        bucket["short_gaps"].update(_score_short_gaps(truth_rgb, proj_t, gap_events))

    for t in acc.thresholds:
        _record_gap(acc.sweep[f"{t:g}"], (prob >= t) & vis)
    for spec in acc.hysteresis_specs:
        active = _apply_hysteresis_spec(spec, prob, vis, f_raw, prop, gap_rgb)
        _record_gap(acc.hysteresis_sweep[spec.name], active)


def _probe_arc_gap_case(
    runner: Any,
    registry: ModelRegistry,
    pass2_entry: ModelEntry,
    base_entry: ModelEntry,
    pass2_model: Any,
    truth_rgb: np.ndarray,
    vis: np.ndarray,
    palette: np.ndarray,
    work_seed_bytes: bytes,
    ro_cache: TwoLevelCache | None,
    acc: _SuiteAccum,
) -> None:
    seed = int.from_bytes(hashlib.sha256(work_seed_bytes).digest()[:8], "little")
    arc_rgb, arc_events = corrupt_arcs(
        truth_rgb, vis, rng=np.random.default_rng(seed), limit=6, lengths=(1, 2, 3)
    )
    if not arc_events:
        return
    f_raw = _get_f_raw_readonly_first(
        runner, registry, base_entry, arc_rgb, palette, vis, ro_cache, acc
    )
    f_proj = project_to_palette(f_raw, palette, vis)
    acc.f_baseline["arc_gaps"].update(_score_arc_gaps(truth_rgb, f_proj, arc_events))

    prob, prop = _infer_pass2(runner, pass2_entry, pass2_model, f_raw, arc_rgb, vis)
    prop_proj = project_to_palette(prop, palette, vis)
    f_ok = np.all(f_proj == truth_rgb, axis=-1) & vis
    arc_mask, chord_mask = _arc_masks(vis.shape, arc_events)
    arc_missing = arc_mask & ~f_ok & vis
    chord_ok = chord_mask & f_ok & vis

    if np.any(arc_missing):
        acc.prob_buckets["arc_gap_missing"].append(prob[arc_missing])
        acc.proposal_arc.update(
            missing_pixels=int(arc_missing.sum()),
            proposed_exact_proj_hits=int(
                np.all(prop_proj[arc_missing] == truth_rgb[arc_missing], axis=-1).sum()
            ),
            proposed_matches_f_proj=int(
                np.all(prop_proj[arc_missing] == f_proj[arc_missing], axis=-1).sum()
            ),
        )
    if np.any(chord_ok):
        acc.prob_buckets["arc_chord_protected"].append(prob[chord_ok])

    def _record_arc_gap(bucket: dict[str, Counter], active: np.ndarray) -> None:
        proj_t = np.where(active[..., None], prop_proj, f_proj)
        bucket["arc_gaps"].update(_score_arc_gaps(truth_rgb, proj_t, arc_events))

    for t in acc.thresholds:
        _record_arc_gap(acc.sweep[f"{t:g}"], (prob >= t) & vis)
    for spec in acc.hysteresis_specs:
        active = _apply_hysteresis_spec(spec, prob, vis, f_raw, prop, arc_rgb)
        _record_arc_gap(acc.hysteresis_sweep[spec.name], active)


def _record_jpeg_mask(
    bucket: dict[str, Counter],
    active: np.ndarray,
    prop_proj: np.ndarray,
    f_proj: np.ndarray,
    truth_rgb: np.ndarray,
    vis: np.ndarray,
    truth_iso: np.ndarray,
    f_ok: np.ndarray,
    f_spur: int,
    f_auth: int,
) -> None:
    proj_t = np.where(active[..., None], prop_proj, f_proj)
    ok_t = np.all(proj_t == truth_rgb, axis=-1) & vis
    spur_t, auth_t = _spurious_and_authorial_1px(truth_rgb, proj_t, vis, truth_iso)
    bucket["jpeg"].update(
        edited_pixels=int(active.sum()),
        repaired=int((~f_ok & ok_t & vis).sum()),
        damaged=int((f_ok & ~ok_t & vis).sum()),
        spurious_1px_delta=spur_t - f_spur,
        authorial_1px_delta=auth_t - f_auth,
    )


def _probe_jpeg_cases(
    runner: Any,
    registry: ModelRegistry,
    pass2_entry: ModelEntry,
    base_entry: ModelEntry,
    pass2_model: Any,
    work: dict[str, Any],
    truth_rgb: np.ndarray,
    vis: np.ndarray,
    palette: np.ndarray,
    truth_iso: np.ndarray,
    ro_cache: TwoLevelCache | None,
    acc: _SuiteAccum,
) -> None:
    for case_name, case_rgb_raw in work.get("inputs", {}).items():
        if not str(case_name).startswith("jpeg"):
            continue
        case_rgb = np.ascontiguousarray(case_rgb_raw, dtype=np.uint8)
        f_raw = _get_f_raw_readonly_first(
            runner, registry, base_entry, case_rgb, palette, vis, ro_cache, acc
        )
        f_proj = project_to_palette(f_raw, palette, vis)
        f_ok = np.all(f_proj == truth_rgb, axis=-1) & vis
        f_spur, f_auth = _spurious_and_authorial_1px(truth_rgb, f_proj, vis, truth_iso)
        acc.f_baseline["jpeg"].update(
            visible=int(vis.sum()),
            correct=int(f_ok.sum()),
            spurious_1px=f_spur,
            authorial_1px=f_auth,
        )
        prob, prop = _infer_pass2(runner, pass2_entry, pass2_model, f_raw, case_rgb, vis)
        acc.prob_buckets["jpeg_f_error"].append(prob[vis & ~f_ok])
        acc.prob_buckets["jpeg_f_correct"].append(prob[f_ok])
        prop_proj = project_to_palette(prop, palette, vis)

        for t in acc.thresholds:
            _record_jpeg_mask(
                acc.sweep[f"{t:g}"],
                (prob >= t) & vis,
                prop_proj,
                f_proj,
                truth_rgb,
                vis,
                truth_iso,
                f_ok,
                f_spur,
                f_auth,
            )
        for spec in acc.hysteresis_specs:
            active = _apply_hysteresis_spec(spec, prob, vis, f_raw, prop, case_rgb)
            _record_jpeg_mask(
                acc.hysteresis_sweep[spec.name],
                active,
                prop_proj,
                f_proj,
                truth_rgb,
                vis,
                truth_iso,
                f_ok,
                f_spur,
                f_auth,
            )


def _probe_suite(
    runner: Any,
    registry: ModelRegistry,
    pass2_entry: ModelEntry,
    base_entry: ModelEntry,
    pass2_model: Any,
    suite_cfg: dict[str, Any],
    thresholds: list[float],
    *,
    hysteresis_specs: list[_HysteresisSpec],
    include_jpeg_cases: bool,
    include_arc_tip_cases: bool = False,
) -> dict[str, Any]:
    suite_path = _resolve_relative_path(runner.lab_dir, str(suite_cfg["paired_suite"]))
    ro_cache = (
        TwoLevelCache(_resolve_relative_path(runner.lab_dir, str(suite_cfg["f_raw_cache"])))
        if suite_cfg.get("f_raw_cache")
        else None
    )
    benchmark_name, source_sha256, works = load_paired_suite(suite_path)
    fingerprint = hashlib.sha256((STROKES_VERSION + source_sha256).encode())
    acc = _SuiteAccum(
        thresholds=thresholds,
        hysteresis_specs=hysteresis_specs,
        include_arc_tip_cases=include_arc_tip_cases,
    )

    for work in works:
        cases = fingerprinted_inputs(work, fingerprint)
        gap_rgb, gap_events = cases["gap"]
        rgba = work["target_rgba"]
        truth_rgb = np.ascontiguousarray(rgba[:, :, :3], dtype=np.uint8)
        vis = np.ascontiguousarray(rgba[:, :, 3] != 0, dtype=bool)
        palette = np.ascontiguousarray(work["palette_rgb"], dtype=np.uint8)
        truth_iso = isolated_single_pixel_mask(truth_rgb, vis)

        _probe_clean_case(
            runner,
            registry,
            pass2_entry,
            base_entry,
            pass2_model,
            truth_rgb,
            vis,
            palette,
            truth_iso,
            ro_cache,
            acc,
        )
        _probe_gap_case(
            runner,
            registry,
            pass2_entry,
            base_entry,
            pass2_model,
            truth_rgb,
            gap_rgb,
            gap_events,
            vis,
            palette,
            ro_cache,
            acc,
        )
        if include_arc_tip_cases:
            work_id = str(work.get("id") or work.get("name") or "")
            _probe_arc_gap_case(
                runner,
                registry,
                pass2_entry,
                base_entry,
                pass2_model,
                truth_rgb,
                vis,
                palette,
                f"arc_gaps_v1:{source_sha256}:{work_id}".encode(),
                ro_cache,
                acc,
            )
        if include_jpeg_cases:
            _probe_jpeg_cases(
                runner,
                registry,
                pass2_entry,
                base_entry,
                pass2_model,
                work,
                truth_rgb,
                vis,
                palette,
                truth_iso,
                ro_cache,
                acc,
            )

    return {
        "name": str(suite_cfg["name"]),
        "benchmark": benchmark_name,
        "source_sha256": source_sha256,
        "strokes_sha256": fingerprint.hexdigest(),
        "works": len(works),
        "f_raw_cache": {"hits": acc.f_raw_cache_hits, "misses": acc.f_raw_cache_misses},
        "edit_prob": {b: _prob_summary(vals, thresholds) for b, vals in acc.prob_buckets.items()},
        "proposal_before_gate": {
            "long_gap_missing": dict(acc.proposal_long),
            "short_gap_missing": dict(acc.proposal_short),
            **({"arc_gap_missing": dict(acc.proposal_arc)} if include_arc_tip_cases else {}),
        },
        "f_baseline": {k: dict(v) for k, v in acc.f_baseline.items()},
        "threshold_sweep": {
            t_key: {scope: dict(cnt) for scope, cnt in scopes.items()}
            for t_key, scopes in acc.sweep.items()
        },
        **(
            {
                "hysteresis_sweep": {
                    h_key: {scope: dict(cnt) for scope, cnt in scopes.items()}
                    for h_key, scopes in acc.hysteresis_sweep.items()
                }
            }
            if hysteresis_specs
            else {}
        ),
    }


def _collect_suite_target_shas(runner: Any, suites_cfg: list[dict[str, Any]]) -> set[str]:
    """Return RGB target hashes of every benchmark work across configured evaluation suites."""
    shas: set[str] = set()
    for item in suites_cfg:
        suite_path = _resolve_relative_path(runner.lab_dir, str(item["paired_suite"]))
        _, _, works = load_paired_suite(suite_path)
        for work in works:
            rgba = work["target_rgba"]
            rgb = np.ascontiguousarray(rgba[:, :, :3], dtype=np.uint8)
            shas.add(hash_rgb_bytes(rgb))
    return shas


def _validate_preflight_bounds(pf: dict[str, Any]) -> tuple[int, int, int, int, int]:
    epochs = int(pf.get("epochs", 4))
    max_works = int(pf.get("max_works", 48))
    epoch_length = int(pf.get("epoch_length", 1024))
    batch_size = int(pf.get("batch_size", 16))
    seed = int(pf.get("seed", 8905))
    for label, val, lo, hi in (
        ("epochs", epochs, 1, 12),
        ("max_works", max_works, 3, 128),
        ("epoch_length", epoch_length, 16, 3200),
        ("batch_size", batch_size, 1, 32),
    ):
        if not (lo <= val <= hi):
            raise ValueError(f"preflight_train {label} must be in {lo}..{hi}, got {val}")
    return epochs, max_works, epoch_length, batch_size, seed


def _validate_preflight_train_spec(
    runner: Any, spec: dict[str, Any], pf: dict[str, Any]
) -> tuple[Path, int, int, int, int, int]:
    if not runner.lab_dir.name.startswith("lab-9e-preflight"):
        raise ValueError(
            "preflight_train is restricted to isolated lab-9e-preflight* Lab directories"
        )
    if not spec.get("probe_only"):
        raise ValueError("preflight_train requires probe_only == true")
    if (runner.lab_dir / "wild_suite.json").exists():
        raise ValueError("preflight_train forbids wild_suite.json in the preflight folder")

    raw_manifest = str(pf.get("train_manifest") or "").strip()
    if not raw_manifest:
        raise ValueError("preflight_train requires train_manifest")
    manifest_path = _resolve_relative_path(runner.lab_dir, raw_manifest)
    lower_str = manifest_path.as_posix().lower()
    if (
        manifest_path.suffix.lower() != ".jsonl"
        or "train" not in manifest_path.name.lower()
        or any(tok in lower_str for tok in _FORBIDDEN_PREFLIGHT_TOKENS)
    ):
        raise ValueError(
            f"preflight_train train_manifest must be a train*.jsonl manifest, got {raw_manifest!r}"
        )
    if not manifest_path.is_file():
        raise ValueError(f"preflight_train train_manifest not found: {manifest_path}")

    return (manifest_path, *_validate_preflight_bounds(pf))


def _write_preflight_jsonl(
    dest_jsonl: Path, selected: list[tuple[Path, str]]
) -> tuple[int, dict[str, int]]:
    if not selected:
        raise ValueError("No eligible training works found for preflight_train")
    lines = []
    pool_counts: Counter = Counter()
    for p, pool_name in selected:
        row: dict[str, Any] = {"path": str(p.resolve())}
        if pool_name in ("art_v4", "fonts_ui"):
            row["pool"] = pool_name
        pool_counts[pool_name] += 1
        lines.append(json.dumps(row, ensure_ascii=False))
    dest_jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(selected), dict(pool_counts)


def _build_preflight_subset_manifest(
    manifest_path: Path,
    dest_jsonl: Path,
    *,
    max_works: int,
    seed: int,
    eval_target_shas: set[str],
) -> tuple[int, dict[str, int]]:
    from pixelarter.data.indexed import _decode_work

    paths, pools = resolve_pixelart_sources_with_pools(
        str(manifest_path), manifest_path=str(manifest_path)
    )
    by_pool: dict[str, list[Path]] = {"art_v4": [], "fonts_ui": [], "base": []}
    for path, pool in zip(paths, pools, strict=True):
        lower_p = path.as_posix().lower()
        if any(tok in lower_p for tok in _FORBIDDEN_PREFLIGHT_TOKENS):
            raise ValueError(f"Forbidden holdout/calib path in train_manifest: {path}")
        bucket = pool if pool in ("art_v4", "fonts_ui") else "base"
        by_pool[bucket].append(path)

    rng = py_random.Random(seed)
    for bucket_paths in by_pool.values():
        rng.shuffle(bucket_paths)

    art_quota = min(len(by_pool["art_v4"]), max(1, round(max_works * 0.45)))
    fonts_quota = min(len(by_pool["fonts_ui"]), max(1, round(max_works * 0.20)))
    base_quota = min(len(by_pool["base"]), max(1, max_works - art_quota - fonts_quota))

    selected: list[tuple[Path, str]] = []
    for pool_name, quota in (
        ("art_v4", art_quota),
        ("fonts_ui", fonts_quota),
        ("base", base_quota),
    ):
        for p in by_pool[pool_name]:
            if len([1 for _, pn in selected if pn == pool_name]) >= quota:
                break
            dec = _decode_work(p)
            rgb = dec.rgb(dec.indices)
            if hash_rgb_bytes(rgb) in eval_target_shas:
                raise ValueError(f"Holdout RGB leakage detected in preflight train work: {p}")
            selected.append((p, pool_name))

    return _write_preflight_jsonl(dest_jsonl, selected)


def _run_preflight_train(
    runner: Any,
    registry: ModelRegistry,
    spec: dict[str, Any],
    pass2_entry: ModelEntry,
    base_entry: ModelEntry,
    pf: dict[str, Any],
) -> dict[str, Any]:
    from pixelarter.training.loop import train_loop

    manifest_path, epochs, max_works, epoch_length, batch_size, seed = (
        _validate_preflight_train_spec(runner, spec, pf)
    )
    eval_shas = _collect_suite_target_shas(runner, spec.get("suites", []))
    subset_jsonl = runner.lab_dir / "preflight_train_subset.jsonl"
    subset_count, pool_counts = _build_preflight_subset_manifest(
        manifest_path,
        subset_jsonl,
        max_works=max_works,
        seed=seed,
        eval_target_shas=eval_shas,
    )
    has_art = pool_counts.get("art_v4", 0) > 0
    has_fonts = pool_counts.get("fonts_ui", 0) > 0
    has_base = pool_counts.get("base", 0) > 0

    run_dir = runner.lab_dir / "preflight_run"
    ckpt_path = run_dir / "latest_model.pth"
    if ckpt_path.exists():
        ckpt_path.unlink()

    cfg = Config(
        dataset=DatasetConfig(
            data_dir=str(subset_jsonl),
            manifest_path=str(subset_jsonl),
            input_size=int(pass2_entry.input_size),
            target_size=int(pass2_entry.target_size),
            epoch_length=epoch_length,
            source_format="pixelart",
            pixelart_cache_mib=256,
            art_v4_pool_prob=0.50 if (has_art and has_base) else 0.0,
            fonts_ui_pool_prob=0.10 if (has_fonts and has_base) else 0.0,
        ),
        dataloader=DataLoaderConfig(
            batch_size=batch_size,
            num_workers=int(pf.get("num_workers", 0)),
            shuffle=True,
            persistent_workers=False,
            pin_memory=(str(runner.device).startswith("cuda")),
            prefetch_factor=None,
        ),
        model=ModelConfig(
            name="selective_multiscale_refiner_cnn",
            in_channels=3,
            out_channels=3,
            head_type="rgb",
            base_channels=int(pass2_entry.base_channels),
            num_blocks=int(pass2_entry.num_blocks),
        ),
        training=TrainingConfig(
            epochs=epochs,
            lr=float(pf.get("lr", 0.00022)),
            device=str(runner.device),
            save_dir=str(run_dir),
            log_every_n_steps=max(1, epoch_length // max(1, batch_size * 4)),
            loss=str(pf.get("loss", "selective_refiner_v5")),
            seed=seed,
            lr_schedule="cosine" if epochs >= 2 else "constant",
            min_lr=float(pf.get("min_lr", 0.00002)),
            lr_decay_start_epoch=0,
            lr_decay_end_epoch=max(1, epochs),
            warmup_epochs=0,
            amp=str(pf.get("amp", "bf16")),
            max_grad_norm=1.0,
            checkpoint_optimizer=str(pf.get("checkpoint_optimizer", "final_weights_only")),
        ),
        degradation=DegradationConfig(
            enabled=True,
            profile=str(pf.get("profile", "unified_art_v3")),
        ),
    )

    train_loop(cfg, teacher_from=base_entry.weights_path)
    if not ckpt_path.is_file():
        raise RuntimeError(f"preflight_train failed to produce {ckpt_path}")

    ckpt_bytes = ckpt_path.stat().st_size
    ckpt_sha = sha256_file(ckpt_path)
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    metrics_json = json.loads((run_dir / "training_metrics.json").read_text(encoding="utf-8"))
    state_dict = loaded["model_state_dict"]
    all_fp32 = all(
        (not t.is_floating_point()) or t.dtype == torch.float32 for t in state_dict.values()
    )
    param_count = int(sum(t.numel() for t in state_dict.values()))
    timing_exact = loaded.get("timing") == metrics_json
    lean_keys_ok = (
        "optimizer_state_dict" not in loaded
        and "scaler_state_dict" not in loaded
        and loaded.get("epoch") == epochs - 1
    )

    pass2_entry.weights_path = str(ckpt_path)
    pass2_entry.weights_sha256 = ckpt_sha
    pass2_entry.training_metrics_path = str(run_dir / "training_metrics.json")
    runner._loaded_models.clear()
    reloaded_model = runner._get_model(pass2_entry)
    reloaded_sd = {k: v.detach().cpu() for k, v in reloaded_model.state_dict().items()}
    strict_tensors_equal = set(reloaded_sd.keys()) == set(state_dict.keys()) and all(
        torch.equal(reloaded_sd[k], state_dict[k]) for k in state_dict
    )

    steps_per_sec = float(metrics_json.get("steps_per_second") or 0.0)
    sec_per_step = round(1.0 / steps_per_sec, 4) if steps_per_sec > 0 else None
    summary = {
        "subset_works": subset_count,
        "pool_counts": pool_counts,
        "zero_eval_overlap_verified": True,
        "epochs": epochs,
        "epoch_length": epoch_length,
        "batch_size": batch_size,
        "parameter_count": param_count,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_bytes": ckpt_bytes,
        "checkpoint_sha256": ckpt_sha,
        "under_160mb_limit": ckpt_bytes < 160_000_000,
        "above_10mb_floor": ckpt_bytes > 10_000_000,
        "weights_only_load_ok": True,
        "all_floating_tensors_fp32": all_fp32,
        "lean_export_keys_ok": lean_keys_ok,
        "timing_matches_metrics_json": timing_exact,
        "strict_lab_load_exact": strict_tensors_equal,
        "peak_cuda_memory_mib": metrics_json.get("peak_cuda_memory_mib"),
        "setup_peak_cuda_memory_mib": metrics_json.get("setup_peak_cuda_memory_mib"),
        "samples_per_second": metrics_json.get("samples_per_second"),
        "steps_per_second": steps_per_sec,
        "sec_per_step": sec_per_step,
        "cumulative_train_seconds": metrics_json.get("cumulative_train_seconds"),
        "session_teacher_cache_seconds": metrics_json.get("session_teacher_cache_seconds"),
        "teacher_strokes": metrics_json.get("teacher_strokes"),
        "last_loss": metrics_json.get("last_loss"),
        "last_loss_components": metrics_json.get("last_loss_components"),
    }
    atomic_write_json(runner.lab_dir / "preflight_training_summary.json", summary)
    registry.save(runner.registry_path)
    return summary


def selector_probe_report(runner: Any, registry: ModelRegistry, spec_path: Path) -> dict[str, Any]:
    """Run Stage 9A-9E selector & proposal diagnostic from `selector_probe.json`."""
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if spec.get("version") != 1:
        raise ValueError("Expected selector_probe.json version == 1")
    pass2_entry = registry.get(str(spec["model_alias"]))
    if pass2_entry.architecture != "selective_multiscale_refiner_cnn":
        raise ValueError(
            f"Expected selective_multiscale_refiner_cnn, got {pass2_entry.architecture!r}"
        )
    base_alias = str(spec.get("base_model_alias") or pass2_entry.base_model_alias or "")
    if not base_alias:
        raise ValueError("Missing base_model_alias for Stage 9A selector probe")
    base_entry = registry.get(base_alias)

    preflight_summary: dict[str, Any] | None = None
    if spec.get("preflight_train") is not None:
        if not isinstance(spec["preflight_train"], dict):
            raise ValueError("preflight_train must be an object when present")
        preflight_summary = _run_preflight_train(
            runner, registry, spec, pass2_entry, base_entry, spec["preflight_train"]
        )

    thresholds = [float(t) for t in spec.get("thresholds", DEFAULT_THRESHOLDS)]
    hysteresis_specs = _parse_hysteresis_grid(spec.get("hysteresis_grid"))
    include_jpeg_cases = bool(spec.get("include_jpeg_cases", True))
    include_arc_tip_cases = bool(spec.get("include_arc_tip_cases", False))
    pass2_model = runner._get_model(pass2_entry)

    suites_out = [
        _probe_suite(
            runner,
            registry,
            pass2_entry,
            base_entry,
            pass2_model,
            suite_cfg,
            thresholds,
            hysteresis_specs=hysteresis_specs,
            include_jpeg_cases=include_jpeg_cases,
            include_arc_tip_cases=include_arc_tip_cases,
        )
        for suite_cfg in spec.get("suites", [])
    ]

    result = {
        "metric_set": "stage9a-selector-probe-v1",
        "device": runner.device,
        "batch_size": runner.batch_size,
        "model_alias": pass2_entry.alias,
        "model_weights_sha256": runner._weights_sha(pass2_entry),
        "base_model_alias": base_entry.alias,
        "base_weights_sha256": runner._weights_sha(base_entry),
        **({"refine_mode": pass2_entry.refine_mode} if pass2_entry.refine_mode is not None else {}),
        **({"preflight_train": preflight_summary} if preflight_summary is not None else {}),
        "thresholds": thresholds,
        **(
            {"hysteresis_grid": [s.to_dict() for s in hysteresis_specs]} if hysteresis_specs else {}
        ),
        "suites": suites_out,
    }
    atomic_write_json(runner.lab_dir / "selector_probe_result.json", result)
    return result
