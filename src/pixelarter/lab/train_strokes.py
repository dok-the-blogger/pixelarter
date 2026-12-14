"""Optional local train-only diagnostic. Never mix this map into evaluation scores."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np

from ..data.indexed import _decode_work
from ..training.stroke_audit import RECIPE, probe_gradients, verified_corpus
from ..training.stroke_geometry import protection_sources
from .registry import atomic_write_json, sha256_file

# The Workspace worker exports src/pixelarter/ only. Bind a local copy to
# the very same bytes as the training recipe, before parsing any YAML.
_RECIPE_SHA256 = "ed75e49cbc0b29a272b2accb5d0f19dad93f37a6c8623a7e2182eefa978a83e4"


def _gradient_recipe(lab_dir):
    path = RECIPE if RECIPE.is_file() else lab_dir / RECIPE.name
    if not path.is_file() or sha256_file(path) != _RECIPE_SHA256:
        raise ValueError("Missing or changed Stage 8.6c recipe")
    return path


def _tile_cover(rgb, visible, side=16):
    """Coverage in disjoint target tiles, including the border cost of cropping."""
    h, w = visible.shape
    rows, cols = (h + side - 1) // side, (w + side - 1) // side

    def tiles(a):
        shape = (rows * side, cols * side, *a.shape[2:])
        padded = np.zeros(shape, dtype=a.dtype)
        padded[:h, :w] = a
        return (
            padded.reshape(rows, side, cols, side, *shape[2:])
            .swapaxes(1, 2)
            .reshape(-1, side, side, *shape[2:])
        )

    mask = np.logical_or.reduce(list(protection_sources(tiles(rgb), tiles(visible)).values()))
    return (
        mask.reshape(rows, cols, side, side)
        .swapaxes(1, 2)
        .reshape(rows * side, cols * side)[:h, :w]
    )


def _work_map(runner, entries, path):
    work = _decode_work(path)
    rgb = work.rgb(work.indices).copy()
    visible = np.ones(work.indices.shape, dtype=bool)
    if work.transparent_index is not None:
        visible = work.indices != work.transparent_index
        rgb[~visible] = 0
    palette = work.palette[np.unique(work.indices[visible])]
    if len(palette) == 0:
        raise ValueError("No opaque train pixels")

    def correct(entry):
        _, projected = runner.infer_cached(entry, rgb, palette, visible)
        return (projected == rgb).all(-1) & visible

    control = correct(entries[0])
    hard = control & ~correct(entries[1])
    counts = Counter(visible=int(visible.sum()), errors=int(hard.sum()))
    if hard.any():
        regions = protection_sources(rgb[None], visible[None])
        union = np.logical_or.reduce(list(regions.values()))[0]
        cropped = _tile_cover(rgb, visible)
        counts.update(
            covered=int((hard & union).sum()),
            in_tiles=int((hard & cropped).sum()),
            lost_at_crop=int((hard & union & ~cropped).sum()),
        )
        for key, value in regions.items():
            counts["covered_" + key] = int((hard & value[0]).sum())
    for entry in entries[2:]:
        ok = correct(entry)
        counts[entry.alias + "_recovered"] = int((hard & ok).sum())
        counts[entry.alias + "_new_errors"] = int((control & ~hard & ~ok).sum())
    return counts, np.flatnonzero(hard).tolist(), list(hard.shape)


def _checked_entry(registry, alias):
    entry = registry.get(alias)
    if (
        entry.base_model_alias
        or (entry.input_size, entry.target_size, entry.polish_strength) != (64, 16, 1.0)
        or entry.architecture != "unified_palette_cnn"
        or sha256_file(Path(entry.weights_path)) != entry.weights_sha256
    ):
        raise ValueError("Invalid or changed train audit model")
    return entry


def _signature(spec, runner, registry):
    aliases = [spec["control"], spec["challenger"], *spec.get("compare", [])]
    if len(aliases) != len(set(aliases)) or len(aliases) > 10:
        raise ValueError("Invalid model comparison")
    entries = [_checked_entry(registry, alias) for alias in aliases]
    identity = {
        "version": 1,
        "control": entries[0].weights_sha256,
        "challenger": entries[1].weights_sha256,
        "batch_size": runner.batch_size,
        "device": runner.device,
        "polish_strength": 1.0,
        "window": 64,
        "target": 16,
        "manifest_sha256": spec["manifest_sha256"],
        "corpus_sha256": spec["corpus_sha256"],
    }
    return entries, identity


def train_stroke_report(runner, registry, spec_path):
    """Persist private coordinates separately from the aggregate Lab digest."""
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    name = spec["manifest"]
    if (
        spec["version"] != 1
        or spec.get("train_only") is not True
        or Path(name).name != name
        or not name.endswith(".jsonl")
    ):
        raise ValueError("Expected a training manifest name")
    manifest = runner.lab_dir.parent / "datasets" / "merged" / name
    paths = verified_corpus(manifest, spec["manifest_sha256"], spec["corpus_sha256"])
    entries, identity = _signature(spec, runner, registry)
    out = runner.lab_dir / "train_diagnostics"
    out.mkdir(exist_ok=True)
    digest = {"identity": identity, "models": {e.alias: e.weights_sha256 for e in entries}}
    if "gradient_parent" in spec:
        atomic_write_json(out / "progress.json", {"stage": "gradient_setup"})
        recipe = _gradient_recipe(runner.lab_dir)
        parent = _checked_entry(registry, spec["gradient_parent"])
        # eval() clamps RGB in the unified network. Match training on a private
        # copy so that no cached model or its buffers change for inference.
        atomic_write_json(out / "progress.json", {"stage": "gradients"})
        probe = probe_gradients(
            deepcopy(runner._get_model(parent)).train(), manifest, config_path=recipe
        )
        digest.update(gradient_parent_sha256=parent.weights_sha256, recipe_sha256=_RECIPE_SHA256)
        gradient_report = {"branches": probe, **digest}
        atomic_write_json(out / "gradients.json", gradient_report)
        digest["gradient_sha256"] = sha256_file(out / "gradients.json")
    counts = Counter()
    frozen = {"identity": identity, "errors": []}
    atomic_write_json(out / "progress.json", {"completed": 0, "total": len(paths), "counts": {}})
    for i, path in enumerate(paths):
        delta, indices, shape = _work_map(runner, entries, path)
        counts.update(delta)
        if indices:
            frozen["errors"].append({"ordinal": i, "shape": shape, "flat": indices})
        if (i + 1) % 10 == 0 or i + 1 == len(paths):
            atomic_write_json(
                out / "progress.json",
                {"completed": i + 1, "total": len(paths), "counts": dict(counts)},
            )
    encoded = json.dumps(frozen, sort_keys=True, separators=(",", ":")).encode()
    if spec.get("expected_map") and hashlib.sha256(encoded).hexdigest() != spec["expected_map"]:
        raise ValueError("Train diagnostic map changed")
    map_id = hashlib.sha256(encoded).hexdigest()
    from .registry import atomic_write_text

    atomic_write_text(out / (map_id + ".json"), encoded.decode())
    return {**digest, "map_sha256": map_id, "works": len(paths), "counts": dict(counts)}
