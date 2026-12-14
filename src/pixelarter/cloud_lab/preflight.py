"""Read-only cloud planning as an explicit CPU-only Workspace Lab report.

This entry point cannot contact SSH, create a key, start a worker or pay for a Pod.
"""

import html
import importlib.util
import json

from pixelarter.lab.registry import atomic_write_json, atomic_write_text
from pixelarter.lab.runner import BuildStats

from . import runpod, wire
from .bench import Bench


def publish(runner, registry):
    root = runner.lab_dir
    wire.check(
        root.name.startswith("lab-cloud-plan-")
        and runner.device == "cpu"
        and runner.batch_size == 16
        and not (root / "paired_suite.json").exists()
        and not (root / "wild_suite.json").exists()
        and not registry.models,
        "use a separate, empty CPU Lab for cloud planning",
    )
    private = root / "bench.cloud-lab.json"
    config = json.loads((root / "cloud-preflight.json").read_text(encoding="utf-8-sig"))
    wire.check(config.keys() == {"operation", "request"} and config["operation"] == "plan")
    bench = Bench(private)
    request, _, approval = runpod.proposal(bench, config["request"])
    report = dict(
        runpod.summary(bench, request, approval),
        kind="cloud_lab_plan",
        schema_version=1,
        scores_available=False,
        paid_start=False,
        local_model_calls=0,
        crypto_installed=importlib.util.find_spec("cryptography") is not None,
        revision=bench.plan["revision"],
    )
    # This directory contains a plan only. It must never resemble a scored benchmark.
    atomic_write_text(root / "lab-data.js", "window.CLOUD_LAB_PLAN=" + json.dumps(report) + ";\n")
    atomic_write_text(
        root / "index.html",
        '<!doctype html><meta charset="utf-8"><title>Cloud Lab · план</title>'
        "<style>body{max-width:62em;margin:4em auto;font:17px system-ui}"
        "pre{background:#f2f5fa;padding:1.4em;white-space:pre-wrap;overflow-wrap:anywhere}</style>"
        "<h1>Cloud Lab · план расчёта</h1><p>Проверены входы. Аренда не запускалась. "
        "Оценок качества пока нет.</p><pre>" + html.escape(json.dumps(report, indent=2)) + "</pre>",
    )
    atomic_write_json(root / "ai_digest.json", report)
    return BuildStats()
