"""Quick paired A/B screening. Only prediction cache entries are written."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from time import perf_counter
from typing import Any

from pixelarter.lab.paired import load_paired_suite
from pixelarter.lab.runner import LabRunner
from pixelarter.lab.selective import ScoredCase, selective_scores


def screen_report(
    lab_dir: Path,
    model_a: str | None = None,
    model_b: str | None = None,
    *,
    works: int = 5,
    device: str | None = None,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Score a deterministic slice with the same cache and projections as a full Lab build."""
    start = perf_counter()
    if batch_size < 1:
        raise ValueError("Expected a positive batch size")
    runner = LabRunner(lab_dir, device=device, batch_size=batch_size)
    registry = runner.load_registry()
    default_a, default_b = registry.resolve_ab()
    a, b = model_a or default_a, model_b or default_b
    if not a or not b or a == b:
        raise ValueError("Select two distinct model aliases")
    entries = (registry.get(a), registry.get(b))
    benchmark, digest, selected = load_paired_suite(
        lab_dir / "paired_suite.json", screen_works=works
    )

    def cases(work: dict) -> Iterator[ScoredCase]:
        visible = work["target_rgba"][:, :, 3] != 0
        for name, source in work["inputs"].items():
            pred_a, pred_b = (
                runner.infer_cached(entry, source, work["palette_rgb"], visible, registry=registry)[
                    1
                ]
                for entry in entries
            )
            yield name, source, pred_a, pred_b

    scores = selective_scores((work["target_rgba"], cases(work)) for work in selected)
    return {
        "scope": "screen",
        "metric_set": "selective-v2",
        "benchmark": benchmark,
        "benchmark_sha256": digest,
        "work_ids": [work["id"] for work in selected],
        "model_a": a,
        "model_b": b,
        "cache": runner.cache.stats(),
        "elapsed_seconds": round(perf_counter() - start, 3),
        **scores,
    }
