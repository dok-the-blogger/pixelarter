"""Diagnose short breaks, false joins and line thickening on held-out paired works."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from pixelarter.data.pseudo_pixelart import _pack_rgb
from pixelarter.data.strokes import candidates, corrupt_strokes
from pixelarter.lab.cache import hash_rgb_bytes, project_to_palette
from pixelarter.lab.paired import load_paired_suite
from pixelarter.lab.runner import LabRunner, _load_rgb

VERSION = "strokes-v1"


def stroke_inputs(work):
    """Regenerate reproducible test inputs independently of model or work order."""
    target = work["target_rgba"]
    rgb, visible = target[:, :, :3], target[:, :, 3] != 0
    cases = {}
    for name in ("gap", "bridge"):
        seed = hashlib.sha256(f"{VERSION}/{work['id']}/{name}".encode()).digest()
        cases[name] = corrupt_strokes(
            rgb,
            visible,
            bridge=name == "bridge",
            rng=np.random.default_rng(int.from_bytes(seed[:8], "big")),
            limit=96,
        )
    return cases


def _record(counts, name, hit):
    counts[name + "_hits"] += int(hit)
    counts[name + "_total"] += 1


def _joins(truth, clean, events):
    """Count all natural opportunities, independent of the sampled corruptions."""
    counts = Counter()
    for e in events:
        line = e.path()
        filled = all(clean[p] == truth[line[0]] for p in line)
        _record(counts, "false_join", filled)
        _record(counts, "void_changed", any(clean[p] != truth[p] for p in line[1:-1]))
        _record(counts, f"false_join_{e.kind}", filled)
        if e.dotted:
            _record(counts, "dot_rhythm", all(clean[p] == truth[p] for p in line))
    return counts


def _score_events(truth, repaired, events, bridge):
    counts = Counter()
    for e in events:
        line = e.path()
        ink = truth[line[0]]
        whole = all(repaired[p] == truth[p] for p in line)
        if bridge:
            _record(counts, "bridge_removed", whole)
            _record(counts, f"bridge_removed_{e.kind}", whole)
        else:
            key = "gap_short" if e.length <= 2 else "gap_long"
            _record(counts, key, whole)
            _record(counts, f"{key}_{e.kind}", whole)
            for k in range(1, e.length + 1):
                for p in e.sides(k):
                    counts["thickening_hits"] += int(repaired[p] == ink)
                    counts["thickening_total"] += 1
    return counts


def score_work(runner, registry, entry, work, cases, natural):
    rgba = work["target_rgba"]
    rgb, visible = rgba[:, :, :3], rgba[:, :, 3] != 0
    truth = _pack_rgb(rgb)

    def predict(source):
        _, projected = runner.infer_cached(
            entry, source, work["palette_rgb"], visible, registry=registry
        )
        return _pack_rgb(projected)

    clean = predict(rgb)
    counts = _joins(truth, clean, natural)
    for name, (image, events) in cases.items():
        if events:
            counts.update(_score_events(truth, predict(image), events, name == "bridge"))
    return counts


def _summary(counts, *, wild=False):
    result = {}
    for key in (
        "gap_short",
        "gap_long",
        "gap_short_boundary",
        "gap_short_interior",
        "gap_long_boundary",
        "gap_long_interior",
        "bridge_removed",
        "bridge_removed_parallel",
        "bridge_removed_dashed",
        "bridge_removed_dotted",
        "void_changed",
        "false_join",
        "false_join_dashed",
        "false_join_dotted",
        "false_join_parallel",
        "dot_rhythm",
        "thickening",
    ):
        hits, total = counts[key + "_hits"], counts[key + "_total"]
        if wild and not key.startswith("false_join") and key != "void_changed":
            continue
        result[key.replace("false_join", "observed_join") if wild else key] = {
            "hits": hits,
            "total": total,
            "pct": round(100 * hits / total, 4) if total else None,
        }
    return result


def _wild_report(path, runner, registry, entries):
    """The input projection is a proxy. Wild has no annotated negative examples."""
    manifest = json.loads(path.read_text(encoding="utf-8"))
    totals = {}
    rows = []
    for work in manifest["works"]:
        palette = np.asarray(work["palette_rgb"], dtype=np.uint8)
        for mode, data in work["modes"].items():
            rgb = _load_rgb(Path(data["input_grid_path"]))
            if hash_rgb_bytes(rgb) != data["raw_input_rgb_sha256"]:
                raise ValueError(f"Changed Wild grid: {work['id']}/{mode}")
            ref = project_to_palette(rgb, palette)
            natural = list(candidates(ref, np.ones(rgb.shape[:2], dtype=bool), bridge=True))
            row = {"id": work["id"], "mode": mode, "models": {}}
            group = totals.setdefault(mode, {e.alias: Counter() for e in entries})
            for e in entries:
                _, projected = runner.infer_cached(e, rgb, palette, registry=registry)
                counts = _joins(_pack_rgb(ref), _pack_rgb(projected), natural)
                group[e.alias].update(counts)
                row["models"][e.alias] = _summary(counts, wild=True)
            rows.append(row)
    return {
        "reference": "nearest_palette_input_only",
        "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "works": rows,
        "modes": {
            mode: {a: _summary(c, wild=True) for a, c in group.items()}
            for mode, group in totals.items()
        },
    }


def stroke_report(lab_dir: Path, aliases, *, device=None, works=None, batch_size=16, wild=False):
    """Run only requested models. Never publish or change the Lab registry."""
    if len(set(aliases)) != len(aliases) or not aliases or batch_size < 1:
        raise ValueError("Supply distinct model aliases and a positive batch size")
    runner = LabRunner(lab_dir, device=device, batch_size=batch_size)
    reg = runner.load_registry()
    entries = [reg.get(name) for name in aliases]
    benchmark, digest, selected = load_paired_suite(
        lab_dir / "paired_suite.json", screen_works=works
    )
    return evaluate_strokes(
        runner,
        reg,
        entries,
        benchmark,
        digest,
        selected,
        screen=bool(works),
        wild_path=lab_dir / "wild_suite.json" if wild else None,
    )


def fingerprinted_inputs(work, fingerprint):
    """Use exactly the same frozen stroke fingerprint in preflight and scoring."""
    cases = stroke_inputs(work)
    fingerprint.update(work["id"].encode() + b"\0")
    fingerprint.update(work["target_rgba"].tobytes())
    for image, events in cases.values():
        fingerprint.update(image.tobytes())
        fingerprint.update(repr(events).encode())
    return cases


def evaluate_strokes(
    runner, reg, entries, benchmark, digest, selected, *, screen=False, wild_path=None
):
    """Score the already verified Paired works with the same registry and inference cache."""
    fingerprint = hashlib.sha256((VERSION + digest).encode())
    totals = {e.alias: Counter() for e in entries}
    details = []
    for work in selected:
        cases = fingerprinted_inputs(work, fingerprint)
        rgba = work["target_rgba"]
        natural = list(candidates(rgba[:, :, :3], rgba[:, :, 3] != 0, bridge=True))
        row = {}
        for entry in entries:
            counts = score_work(runner, reg, entry, work, cases, natural)
            totals[entry.alias].update(counts)
            row[entry.alias] = _summary(counts)
        details.append({"id": work["id"], "models": row})
    return {
        "metric_set": VERSION,
        "benchmark": benchmark,
        "scope": "screen" if screen else "full",
        "suite_sha256": fingerprint.hexdigest(),
        "source_sha256": digest,
        "models": {a: _summary(c) for a, c in totals.items()},
        "works": details,
        "wild": _wild_report(wild_path, runner, reg, entries) if wild_path is not None else None,
        "cache": runner.cache.stats(),
    }
