"""Measure Unified canvas inference in isolation, without reading or writing prediction caches."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from pixelarter.lab.cache import project_to_palette
from pixelarter.lab.paired import load_paired_suite
from pixelarter.lab.registry import ModelRegistry
from pixelarter.lab.runner import _load_torch_model


def profile(model, entry, work, case, device, batches, repeats):
    """Compare actual RGB cells across repeats, including the palette-projected output."""
    source = work["inputs"][case]
    visible = work["target_rgba"][:, :, 3] != 0

    def infer(batch, cache):
        return model.infer_full_canvas(
            source,
            window=entry.input_size,
            target=entry.target_size,
            device=device,
            batch_size=batch,
            stem_cache_mib=cache,
        )

    def project(raw):
        return project_to_palette(raw, work["palette_rgb"], visible)

    def changed(a, b):
        return int(np.count_nonzero(np.any(a != b, axis=-1)))

    baseline = infer(16, 0)
    projected = project(baseline)
    for batch, cache in [(16, 0), *((size, None) for size in batches)]:
        row = {"batch_size": batch, "stem_cache": "off" if cache == 0 else "auto"}
        try:
            infer(batch, cache)  # warm up this batch shape
            if device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            elapsed = []
            raw_diff = proj_diff = 0
            for _ in range(repeats):
                start = perf_counter()
                result = infer(batch, cache)
                if device == "cuda":
                    torch.cuda.synchronize()
                elapsed.append(perf_counter() - start)
                raw_diff = max(raw_diff, changed(result, baseline))
                proj_diff = max(proj_diff, changed(project(result), projected))
            row.update(
                median_seconds=round(median(elapsed), 6),
                max_raw_pixels_changed=raw_diff,
                max_projected_pixels_changed=proj_diff,
            )
            if device == "cuda":
                row["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / (1 << 20), 1)
        except torch.cuda.OutOfMemoryError:
            row["error"] = "cuda_out_of_memory"
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-dir", type=Path, required=True)
    parser.add_argument("--model", required=True, help="Registered standalone Unified alias")
    parser.add_argument("--case", default="clean")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.repeats, *args.batch_sizes) < 1:
        parser.error("batch sizes and repeats must be positive")
    entry = ModelRegistry.load(args.lab_dir / "models.json").get(args.model)
    if entry.base_model_alias or entry.architecture != "unified_palette_cnn":
        parser.error("select a standalone unified_palette_cnn")
    _, _, works = load_paired_suite(args.lab_dir / "paired_suite.json", screen_works=1)
    work = works[0]
    if args.case not in work["inputs"]:
        parser.error(f"available cases: {list(work['inputs'])}")
    model = _load_torch_model(entry, args.device)
    results = profile(model, entry, work, args.case, args.device, args.batch_sizes, args.repeats)
    report = {
        "work_id": work["id"],
        "model": args.model,
        "case": args.case,
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        "torch": torch.__version__,
        "repeats": args.repeats,
        "results": list(results),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
