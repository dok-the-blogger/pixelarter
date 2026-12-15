"""Stage 9 offline diagnostics on the frozen strokes-v1 inputs.

Run with python -m pixelarter.lab.stage9_diagnostics LAB MODEL.
Reads the original two-level Lab cache and never starts inference. A second
directory with a full paired suite can be supplied to verify an older run.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from pixelarter.data.pseudo_pixelart import _pack_rgb
from pixelarter.data.strokes import (
    _DIRECTIONS,
    Stroke,
    _interior,
    _shift,
    candidates,
)
from pixelarter.lab import runner
from pixelarter.lab.cache import TwoLevelCache, project_to_palette
from pixelarter.lab.paired import load_paired_suite
from pixelarter.lab.registry import ModelRegistry
from pixelarter.lab.strokes import VERSION, fingerprinted_inputs

LENGTHS = (3, 4, 5)


def openings(rgb, visible):
    """Return protected spans on pristine images. These are geometric probes.

    Use the standard dotted/dashed rules on flat backgrounds. Separately
    detect a channel between parallel rails and a break along a colour
    boundary where a missing stroke is indistinguishable from a real void.
    Only complete, visible supports are considered. Never infer labels
    from either prediction.
    """
    yield from candidates(rgb, visible, bridge=True, lengths=LENGTHS)
    keys = _pack_rgb(rgb)
    valid = _interior(visible)
    degree = np.zeros(keys.shape, dtype=np.uint8)
    for dy, dx in _DIRECTIONS:
        for sign in (-1, 1):
            degree += keys == _shift(keys, sign * dy, sign * dx)

    for dy, dx in _DIRECTIONS:

        def ahead(arr, n, dy=dy, dx=dx):
            return _shift(arr, n * dy, n * dx)

        a = _shift(keys, -dx, dy)
        b = _shift(keys, dx, -dy)
        rail = valid & (keys == a) & (keys == b) & (degree == 2)
        ends = valid & (degree == 1)
        start = ends & ahead(valid, -1) & (ahead(keys, -1) == keys)
        end = ends & ahead(valid, 1) & (ahead(keys, 1) == keys)
        for length in LENGTHS:
            stop = length + 1
            same = ahead(keys, stop) == keys
            boundary = start & same & ahead(end, stop)
            parallel = rail & same & ahead(rail, stop) & (dy * dx == 0)
            left, right = boundary.copy(), boundary.copy()
            for i in range(1, stop):
                centre = ahead(keys, i)
                good = ahead(valid, i) & (centre != keys)
                one, two = ahead(a, i), ahead(b, i)
                left &= good & (centre == one) & (one != two) & (two != keys)
                right &= good & (centre == two) & (one != two) & (one != keys)
                parallel &= good & (one == two) & (one == centre) & (centre == ahead(keys, 1))
            for mask, kind in ((left | right, "boundary"), (parallel, "parallel")):
                for y, x in zip(*np.nonzero(mask), strict=True):
                    yield Stroke(int(y), int(x), dy, dx, length, kind)


def _check(rgb, *arrays):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB")
    if any(a.shape != rgb.shape or a.dtype != rgb.dtype for a in arrays):
        raise ValueError("Prediction and input must match the target grid and dtype")


def score_openings(truth, projected, spans):
    """Count full bridges, partial ink intrusion and arbitrary inner edits."""
    _check(truth, projected)
    ref, pred = _pack_rgb(truth), _pack_rgb(projected)
    rows = defaultdict(Counter)
    for e in spans:
        path = e.path()
        ink = ref[path[0]]
        if ink != ref[path[-1]] or any(ref[z] == ink for z in path[1:-1]):
            raise ValueError("Expected same-colour anchors and a clear opening")
        n = sum(int(pred[z] == ink) for z in path[1:-1])
        changed = sum(int(pred[z] != ref[z]) for z in path[1:-1])
        anchors = int(pred[path[0]] != ink) + int(pred[path[-1]] != ink)
        rows[f"{e.kind}_{e.length}"].update(
            events=1,
            inner_pixels=e.length,
            changed_pixels=changed,
            void_changed=int(changed > 0),
            ink_intrusion=int(n > 0),
            filled=int(n == e.length),
            false_join=int(n == e.length and anchors == 0),
            anchors_changed=anchors,
        )
    return dict(rows)


def score_gaps(truth, damaged, raw, projected, events, palette):
    """Score long gaps per length/type, retaining the exact strokes-v1 whole-line rule."""
    _check(truth, damaged, raw, projected)
    rows = defaultdict(Counter)
    colors = {tuple(c) for c in palette}
    for e in events:
        if e.length not in LENGTHS:
            continue
        coords = tuple(np.array(e.path()).T)
        target, src, pred = truth[coords], damaged[coords], projected[coords]
        if not np.all(target == target[0]) or not np.array_equal(src[[0, -1]], target[[0, -1]]):
            raise ValueError("Inconsistent gap target or anchors")
        if np.any(np.all(src[1:-1] == target[0], axis=1)):
            raise ValueError("Unchanged inner pixel in gap")
        hits = np.all(target == pred, axis=1)
        inner = int(hits[1:-1].sum())
        lost = 2 - int(hits[[0, -1]].sum())
        before = src[1:-1].astype(np.int32) - target[0]
        after = raw[coords][1:-1].astype(np.int32) - target[0]
        d0, d1 = (before**2).sum(axis=1), (after**2).sum(axis=1)
        rows[f"{e.kind}_{e.length}"].update(
            events=1,
            inner_pixels=e.length,
            inner_hits=inner,
            any_hit=int(inner > 0),
            all_inner=int(inner == e.length),
            whole=int(hits.all()),
            anchors=2,
            anchors_changed=lost,
            failed_only_anchors=int(inner == e.length and lost > 0),
            raw_closer=int((d1 < d0).sum()),
            raw_further=int((d1 > d0).sum()),
            raw_exact=int((d1 == 0).sum()),
            target_missing_from_eval_palette=int(tuple(target[0]) not in colors),
        )
    return dict(rows)


class _RawOnly:
    """Have LabRunner form the actual cache keys, including any source-aware passes."""

    def __init__(self, cache):
        self.cache = cache

    def get_or_compute(self, raw_key, palette, visible_mask, compute_raw_fn):
        raw = self.cache.get_raw(raw_key)
        if raw is None:
            raise FileNotFoundError(f"Missing or malformed raw cache entry {raw_key.digest}")
        # The recursive lab runner consumes only the first item.
        return raw, None


def cached_reader(cache, model, batch_size=16, registry=None):
    """Lookup with no execution or writes, including when a cache entry is missing."""
    if batch_size < 1:
        raise ValueError("Expected positive batch size")
    current = model
    seen = set()
    while True:
        if current.alias in seen or not current.weights_sha256:
            raise ValueError("Expected an acyclic cascade and explicit weight digests")
        seen.add(current.alias)
        if current.architecture == "selective_multiscale_refiner_cnn":
            if not current.base_model_alias or current.architecture not in getattr(
                runner, "SOURCE_AWARE_ARCHITECTURES", ()
            ):
                raise ValueError("Stage 9 requires a source-aware LabRunner and a base model")
        if not current.base_model_alias:
            break
        if registry is None:
            raise ValueError("Pass the complete registry for a cascade")
        current = registry.get(current.base_model_alias)
    lookup = runner.LabRunner(cache.root.parent, device="cpu", batch_size=batch_size)
    lookup.cache = _RawOnly(cache)

    def read(rgb, visible=None):
        # A raw lookup never consults the target palette.
        return lookup.infer_cached(model, rgb, None, visible, registry=registry)[0]

    return read


def decision_counts(truth, raw, projected, visible):
    """Measure how often RGB-only gate labels disagree with projected correctness."""
    errors = np.max(np.abs(raw.astype(np.int16) - truth), axis=2)
    right = np.all(projected == truth, axis=2) & visible
    return Counter(
        visible=int(visible.sum()),
        raw_off=int(((errors > 0) & visible).sum()),
        projection_wrong=int((visible & ~right).sum()),
        raw_off_projected_right=int(((errors > 0) & right).sum()),
        off_one_projected_right=int(((errors == 1) & right).sum()),
    )


def _paired(truth, visible, baseline, proposed, spans, *, positive):
    """Count wins and regressions on the exact same pixels and event coordinates."""
    old = np.all(baseline == truth, axis=2)
    new = np.all(proposed == truth, axis=2)
    row = Counter(
        repaired=int((~old & new & visible).sum()),
        damaged=int((old & ~new & visible).sum()),
        won_events=0,
        lost_events=0,
        events=0,
    )
    for span in spans:
        path = span.path()
        indices = tuple(np.asarray(path if positive else path[1:-1]).T)
        before = bool(old[indices].all())
        after = bool(new[indices].all())
        row["events"] += 1
        row["won_events"] += int(after and not before)
        row["lost_events"] += int(before and not after)
    return row


def _prepare(works, source_sha256, expected):
    fingerprint = hashlib.sha256((VERSION + source_sha256).encode())
    prepared = []
    seen = set()
    for work in works:
        if work["id"] in seen:
            raise ValueError("Repeated work")
        seen.add(work["id"])
        gap, events = fingerprinted_inputs(work, fingerprint)["gap"]
        prepared.append((work, gap, events))
    if expected is not None and expected != fingerprint.hexdigest():
        raise ValueError("Unexpected strokes-v1 fingerprint")
    if not prepared:
        raise ValueError("Empty suite")
    return fingerprint, prepared


def diagnose(works, source_sha256, predict, *, expected=None, baseline=None):
    """Predict from RGB and visibility alone. The target palette is for scoring only."""
    fingerprint, prepared = _prepare(works, source_sha256, expected)
    output = []
    totals = {k: defaultdict(Counter) for k in ("gaps", "openings", "decision")}
    if baseline is not None:
        totals["paired"] = defaultdict(Counter)
    for work, gap, events in prepared:
        rgba = work["target_rgba"]
        truth, vis = rgba[:, :, :3], rgba[:, :, 3] != 0
        pal = work["palette_rgb"]
        clean = predict(truth.copy(), vis.copy())
        _check(truth, clean)
        restored = project_to_palette(clean, pal, vis)
        spans = list(openings(truth, vis))
        guards = score_openings(truth, restored, spans)
        paired = {}
        if baseline is not None:
            base_clean = baseline(truth.copy(), vis.copy())
            _check(truth, base_clean)
            paired["clean"] = _paired(
                truth,
                vis,
                project_to_palette(base_clean, pal, vis),
                restored,
                spans,
                positive=False,
            )
        decisions = {"clean": decision_counts(truth, clean, restored, vis)}
        repair = {}
        if any(e.length in LENGTHS for e in events):
            raw = predict(gap.copy(), vis.copy())
            _check(truth, raw)
            projected = project_to_palette(raw, pal, vis)
            repair = score_gaps(truth, gap, raw, projected, events, pal)
            decisions["gap"] = decision_counts(truth, raw, projected, vis)
            if baseline is not None:
                base_gap = baseline(gap.copy(), vis.copy())
                _check(truth, base_gap)
                long_events = [e for e in events if e.length in LENGTHS]
                paired["gap"] = _paired(
                    truth,
                    vis,
                    project_to_palette(base_gap, pal, vis),
                    projected,
                    long_events,
                    positive=True,
                )
        record = {"id": work["id"], "gaps": repair, "openings": guards, "decision": decisions}
        if baseline is not None:
            record["paired"] = paired
        output.append(record)
        for scope in totals:
            for label, counts in record[scope].items():
                totals[scope][label].update(counts)
    return {
        "metric_set": "stage9-long-v1",
        "strokes_sha256": fingerprint.hexdigest(),
        "source_sha256": source_sha256,
        "totals": totals,
        "works": output,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lab", type=Path)
    p.add_argument("alias")
    p.add_argument("--suite", type=Path)
    p.add_argument("--baseline", help="Compare on the same frozen work and event coordinates")
    p.add_argument("--expected-strokes-sha256")
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()
    registry = ModelRegistry.load(args.lab / "models.json")
    entry = registry.get(args.alias)
    _, digest, works = load_paired_suite(args.suite or args.lab / "paired_suite.json")
    read = cached_reader(TwoLevelCache(args.lab / "cache"), entry, args.batch_size, registry)
    baseline = None
    if args.baseline:
        base = registry.get(args.baseline)
        baseline = cached_reader(TwoLevelCache(args.lab / "cache"), base, args.batch_size, registry)
    result = diagnose(works, digest, read, expected=args.expected_strokes_sha256, baseline=baseline)
    if args.baseline:
        result.update(baseline=base.alias, baseline_weights_sha256=base.weights_sha256)
    result.update(alias=args.alias, weights_sha256=entry.weights_sha256, batch_size=args.batch_size)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
