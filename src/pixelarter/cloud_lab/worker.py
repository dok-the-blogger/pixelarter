"""GPU side. Input contains pixels and numeric model descriptions only."""

import tempfile
from pathlib import Path

import numpy as np
import torch

from pixelarter.lab.cache import project_to_palette
from pixelarter.lab.registry import ModelEntry, sha256_file
from pixelarter.lab.runner import _load_torch_model, _tiled_infer

from . import wire


def entry(desc, path, **meta):
    return ModelEntry(
        architecture="unified_palette_cnn",
        base_channels=desc["channels"],
        num_blocks=desc["blocks"],
        input_size=64,
        target_size=16,
        polish_strength=1.0,
        weights_path=str(path),
        weights_sha256=desc["sha256"],
        **meta,
    )


def second_input(raw, palette):
    return project_to_palette(
        raw, np.frombuffer(bytes.fromhex(palette), dtype=np.uint8).reshape(-1, 3)
    )


def _weight(stream, path, desc, resident_dir):
    if resident_dir is None:
        with path.open("xb") as output:
            left = desc["size"]
            while left:
                chunk = wire.exact(stream, min(left, 1 << 20))
                output.write(chunk)
                left -= len(chunk)
    else:
        path = resident_dir / (desc["sha256"] + ".pth")
    wire.check(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size == desc["size"]
        and sha256_file(path) == desc["sha256"],
        "checkpoint mismatch",
    )
    return path


def run(stream, output, *, device="cuda", resident_dir=None, progress=None):
    plan = wire.header(stream)
    plan_id = wire.validate(plan)
    wire.check(plan["resident"] == (resident_dir is not None), "wrong weight source")
    wire.check(device == "cpu" or (device == "cuda" and torch.cuda.is_available()), "CUDA required")
    with tempfile.TemporaryDirectory(prefix="pixelarter-") as tmp:
        paths = [
            _weight(stream, Path(tmp) / str(i), desc, resident_dir)
            for i, desc in enumerate(plan["models"])
        ]
        inputs = []
        for i, case in enumerate(plan["images"]):
            image = wire.read_rgb(stream, wire.frame(plan_id, -1, i), case)
            wire.check(wire.sha(image.tobytes()) == case["sha256"], "input mismatch")
            inputs.append(image)
        wire.check(not stream.read(1), "unexpected input bytes")
        wire.put_header(
            output, {"plan": plan_id, "device": device, "torch": str(torch.__version__)}
        )
        for j, (desc, path) in enumerate(zip(plan["models"], paths, strict=True)):
            model = _load_torch_model(
                entry(desc, path, alias=str(j), job_id=str(j), role="candidate"), device
            )
            for i, (case, image) in enumerate(zip(plan["images"], inputs, strict=True)):
                raw = _tiled_infer(model, image, 64, 16, device, batch_size=16)
                wire.put_rgb(output, wire.frame(plan_id, j, i), raw)
                for k, palette in enumerate(case["second"], 1):
                    result = _tiled_infer(
                        model, second_input(raw, palette), 64, 16, device, batch_size=16
                    )
                    wire.put_rgb(output, wire.frame(plan_id, j, i, k), result)
                if progress:
                    progress(j, i, len(inputs))
            del model
        output.flush()
