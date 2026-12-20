"""Build an offline GPU planner from one or more Stage 9 BF16 training configs.

All tensors are metadata-only. No model weights, datasets, GPU or provider API needed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pixelarter.gpu_profile import completed_reference, profile

ROOT = Path(__file__).resolve().parents[1]


def render_html(data: dict) -> str:
    folder = ROOT / "web" / "gpu"
    html = (folder / "template.html").read_text(encoding="utf-8")
    for name in ("style.css", "planner.js", "ui.js"):
        html = html.replace("{{" + name + "}}", (folder / name).read_text(encoding="utf-8"))
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    return html.replace("{{data}}", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True, help="Destination .html or .json")
    parser.add_argument("--offers", type=Path, help="Optional RunPod Secure compute_offers JSON")
    parser.add_argument("--history", type=Path, help="Optional array of private time references")
    parser.add_argument(
        "--status",
        type=Path,
        action="append",
        default=[],
        help="Closed compute_matrix_status JSON, repeat newest first",
    )
    args = parser.parse_args()
    if args.output.suffix not in (".html", ".json"):
        parser.error("Use an .html or .json output")
    data = {"profiles": [profile(path) for path in args.configs]}
    if args.offers:
        catalog = json.loads(args.offers.read_text(encoding="utf-8"))
        if (catalog.get("provider"), catalog.get("product"), catalog.get("cloud")) != (
            "runpod",
            "POD",
            "SECURE",
        ):
            parser.error("Only Secure offers are supported")
        data["asOf"] = catalog["as_of"]
        data["offers"] = [
            {key: row[key] for key in ("gpu_id", "vram_gb", "availability", "usd_per_gpu_hour")}
            for row in catalog["offers"]
        ]
    if args.history:
        history = json.loads(args.history.read_text(encoding="utf-8"))
        allowed = {
            "sha256",
            "gpu",
            "mode",
            "epochSeconds",
            "observed",
            "fixedSeconds",
            "overhead",
            "disk",
            "fixedUSD",
            "deadline",
            "budget",
            "note",
        }
        if not isinstance(history, list) or any(
            not isinstance(row, dict) or not {"sha256", "gpu", "mode", "epochSeconds"} <= row.keys()
            for row in history
        ):
            parser.error("Expected time references keyed by config SHA-256, GPU and mode")
        data["history"] = [{k: v for k, v in row.items() if k in allowed} for row in history]
    for path in args.status:
        try:
            reference = completed_reference(
                json.loads(path.read_text(encoding="utf-8")), data["profiles"]
            )
        except (KeyError, ValueError, TypeError, IndexError, AttributeError) as error:
            parser.error(f"Cannot use {path.name} as a complete training reference ({error})")
        data.setdefault("history", []).append(reference)
    text = render_html(data) if args.output.suffix == ".html" else json.dumps(data, indent=2)
    args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
