"""Private desktop input materialization and CPU-only report publication."""

import hashlib
import io
import json
import re
import tempfile
from pathlib import Path

import numpy as np
import torch

from pixelarter.lab import strokes
from pixelarter.lab.cache import RawPredKey, TwoLevelCache, hash_rgb_bytes
from pixelarter.lab.paired import load_batch_suite
from pixelarter.lab.registry import ModelRegistry, atomic_write_json, sha256_file
from pixelarter.lab.runner import (
    QUASI_CASES,
    LabRunner,
    _load_rgb,
    _load_torch_model,
    load_calib45_works,
    select_quasi_works,
)

from . import wire, worker
from .wire import check


def _label(name):
    check(re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127}", name), "invalid identifier")
    return name


def _verified(path, digest):
    check(path.is_file() and sha256_file(path) == digest, f"missing or changed {path.name}")


class CacheOnly(LabRunner):
    def _get_model(self, entry):
        raise ValueError(f"missing prediction for {entry.alias}, refusing local inference")


def _inference_weights(entry):
    """Build a clean state dict with the same strict loader used by native Lab."""
    model = _load_torch_model(entry, "cpu")
    _verified(Path(entry.weights_path), entry.weights_sha256)
    buffer = io.BytesIO()
    torch.save(dict(model.state_dict()), buffer)
    return buffer.getvalue()


class Bench:
    """Local spec and resident paths never enter the worker's header."""

    def __init__(self, config, *, resident=False):
        spec = json.loads(config.read_text(encoding="utf-8-sig"))
        check(spec.keys() == {"models", "suites", "pair"})
        self.base = config.resolve().parent
        self.registry = ModelRegistry()
        self.images = {}
        self.suites = {}
        self.tensors = []
        models = []
        metadata = []
        for item in spec["models"]:
            check(
                {"alias", "job_id", "sha256"}
                <= item.keys()
                <= {
                    "alias",
                    "job_id",
                    "sha256",
                    "channels",
                    "blocks",
                    "epochs",
                    "path",
                    "loss_function",
                    "lr_schedule",
                }
            )
            alias = _label(item["alias"])
            job = _label(item["job_id"])
            path = self.base / item.get("path", f"runs/{job}/latest_model.pth")
            _verified(path, item["sha256"])
            desc = {
                "size": path.stat().st_size,
                "sha256": item["sha256"],
                "channels": item.get("channels", 128),
                "blocks": item.get("blocks", 16),
            }
            models.append(desc)
            self.registry.upsert(
                worker.entry(
                    desc,
                    path,
                    alias=alias,
                    job_id=job,
                    role="candidate" if len(models) > 1 else "baseline",
                    epochs=item.get("epochs", 0),
                    lr_schedule=item.get("lr_schedule", ""),
                    loss_function=item.get("loss_function", ""),
                )
            )
            if not resident:
                # Keep the original checkpoint hash in Lab. Only the inference archive travels.
                payload = _inference_weights(self.registry.get(alias))
                desc.update(size=len(payload), sha256=wire.sha(payload))
                self.tensors.append(payload)
        check(len(models) == len(self.registry.models), "duplicate model aliases")
        if spec["pair"] is not None:
            self.registry.set_ab_roles(*spec["pair"])
        for suite in spec["suites"]:
            metadata.append(self._suite(suite))
        check(0 < len(self.suites) <= 8)
        self.plan = {
            "version": wire.VERSION,
            "revision": wire.revision(),
            "resident": resident,
            "models": models,
            "context": wire.sha(wire.encode([spec, metadata])),
            "images": [
                {"h": h, "w": w, "sha256": sha, "second": palettes}
                for (h, w, sha), (_, palettes) in self.images.items()
            ],
        }
        self.plan_id = wire.validate(self.plan)

    def _add(self, rgb, palette=None):
        h, w, _ = rgb.shape
        key = (h, w, hash_rgb_bytes(rgb))
        _, palettes = self.images.setdefault(key, (rgb, []))
        if palette is not None and palette not in palettes:
            palettes.append(palette)

    def _suite(self, spec):
        check(
            {"name", "dir", "paired_sha256", "works"}
            <= spec.keys()
            <= {"name", "dir", "paired_sha256", "works", "wild_sha256", "strokes_sha256", "quasi"}
        )
        name = _label(spec["name"])
        check(name.lower() not in {n.lower() for n in self.suites})
        root = self.base / spec["dir"]
        paired = root / "paired_suite.json"
        _verified(paired, spec["paired_sha256"])
        benchmark, digest, works, active = load_batch_suite(paired)
        check(len(works) == spec["works"] > 0, "paired work count changed")
        check(active == ("strokes_sha256" in spec), "unexpected strokes setting")
        fingerprint = hashlib.sha256((strokes.VERSION + digest).encode())
        for work in works:
            _label(work["id"])
            for rgb in work["inputs"].values():
                self._add(rgb)
            if active:
                self._add(work["target_rgba"][:, :, :3])
                for image, events in strokes.fingerprinted_inputs(work, fingerprint).values():
                    if events:
                        self._add(image)
        if active:
            check(fingerprint.hexdigest() == spec["strokes_sha256"], "strokes-v1 mismatch")
        quasi = None
        if spec.get("quasi", False):
            quasi = LabRunner(root, device="cpu")._resolve_verified_quasi_archive()
            check(quasi is not None, "missing frozen Quasi archive")
            archive, manifest, _ = quasi
            for *_, inputs in select_quasi_works(load_calib45_works(archive), manifest):
                for case in QUASI_CASES:
                    self._add(np.asarray(inputs[case], dtype=np.uint8))
        wild = self._wild(root, spec)
        self.suites[name] = (spec, paired, quasi, wild, digest)
        return [benchmark, digest, quasi[2] if quasi else None]

    def _wild(self, root, spec):
        wild = None
        if "wild_sha256" in spec:
            wild = root / "wild_suite.json"
            _verified(wild, spec["wild_sha256"])
            data = json.loads(wild.read_text(encoding="utf-8"))
            check(data["works"], "no Wild works")
            for work in data["works"]:
                _label(str(work["id"]))
                _verified(Path(work["source_path"]), work["source_sha256"])
                palette = np.asarray(work["palette_rgb"], dtype=np.uint8).tobytes()
                check(
                    wire.sha(palette) == work["palette_sha256"] and work["modes"],
                    "Wild palette mismatch",
                )
                for mode, desc in work["modes"].items():
                    _label(mode)
                    rgb = _load_rgb(Path(desc["input_grid_path"]))
                    check(hash_rgb_bytes(rgb) == desc["raw_input_rgb_sha256"], "Wild input changed")
                    self._add(rgb, palette.hex())
        return wild

    def pack(self, stream):
        wire.put_header(stream, self.plan)
        if not self.plan["resident"]:
            for entry, data in zip(self.registry.models, self.tensors, strict=True):
                _verified(Path(entry.weights_path), entry.weights_sha256)
                stream.write(data)
        for i, (rgb, _) in enumerate(self.images.values()):
            wire.put_rgb(stream, wire.frame(self.plan_id, -1, i), rgb)

    def _receive(self, stream, cache, device):
        receipt = wire.header(stream)
        check(
            receipt.keys() == {"plan", "device", "torch"}
            and receipt["plan"] == self.plan_id
            and receipt["device"] == device
            and isinstance(receipt["torch"], str)
            and len(receipt["torch"]) <= 100,
            "wrong result plan or device",
        )
        for j, entry in enumerate(self.registry.models):
            for i, case in enumerate(self.plan["images"]):
                source = case["sha256"]
                raw = None
                for k in range(1 + len(case["second"])):
                    data = wire.read_rgb(stream, wire.frame(self.plan_id, j, i, k), case)
                    if k == 0:
                        raw = data
                    else:
                        source = hash_rgb_bytes(worker.second_input(raw, case["second"][k - 1]))
                    key = RawPredKey(
                        entry.weights_sha256,
                        source,
                        case["h"],
                        case["w"],
                        64,
                        16,
                        polish_strength=1.0,
                    )
                    previous = cache.get_raw(key)
                    check(
                        previous is None or np.array_equal(previous, data),
                        "inconsistent repeated prediction",
                    )
                    cache.put_raw(key, data)
        check(not stream.read(1), "unexpected trailing result data")
        return receipt

    def publish(self, stream, dest, *, device="cuda"):
        check(not dest.exists(), "output already exists")
        for entry in self.registry.models:
            _verified(Path(entry.weights_path), entry.weights_sha256)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            cache = TwoLevelCache(Path(tmp) / "predictions")
            receipt = self._receive(stream, cache, device)
            report = Path(tmp) / "report"
            for name, (spec, paired, quasi, wild, paired_digest) in self.suites.items():
                _verified(paired, spec["paired_sha256"])
                runner = CacheOnly(report / name, device="cpu", batch_size=16)
                runner.cache = cache
                ui = digest = q = None
                if wild:
                    _verified(wild, spec["wild_sha256"])
                    ui, digest = runner.evaluate_wild_suite(
                        self.registry, json.loads(wild.read_bytes())
                    )
                if quasi:
                    path, manifest, fingerprint = quasi
                    _verified(path, manifest["archive_sha256"])
                    q = runner.evaluate_quasi_digest(
                        self.registry, path, manifest=manifest, benchmark_sha256=fingerprint
                    )
                stats = runner.publish(
                    self.registry,
                    paired_path=paired,
                    wild_path=wild,
                    auto_quasi=False,
                    quasi_digest=q,
                    wild_ui=ui,
                    wild_digest=digest,
                )
                check(
                    not stats.model_forward_calls and not stats.raw_misses,
                    "unexpected local inference",
                )
                output = json.loads((runner.lab_dir / "ai_digest.json").read_bytes())
                # Compare the digest of the works actually scored, before the atomic rename.
                check(
                    output["paired"]["benchmark_sha256"] == paired_digest,
                    "paired reference data changed during evaluation",
                )
                if "strokes_sha256" in spec:
                    check(
                        output["strokes"]["suite_sha256"] == spec["strokes_sha256"],
                        "stroke digest changed",
                    )
                self.registry.save(runner.lab_dir / "models.json")
            atomic_write_json(
                report / "receipt.json",
                dict(
                    receipt,
                    revision=self.plan["revision"],
                    weights=[e.weights_sha256 for e in self.registry.models],
                    payloads=[m["sha256"] for m in self.plan["models"]],
                    local_model_calls=0,
                    images=len(self.images),
                    suites=list(self.suites),
                ),
            )
            check(not dest.exists(), "output already exists")
            report.rename(dest)
