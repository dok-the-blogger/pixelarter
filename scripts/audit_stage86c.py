"""Run the paired preflight without instantiating a model or renting hardware."""

import argparse
from pathlib import Path

from pixelarter.config import load_config
from pixelarter.lab.registry import atomic_write_json
from pixelarter.training.stroke_audit import RECIPE, _loader, replay, verified_corpus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--corpus-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paths = verified_corpus(args.manifest, args.manifest_sha256, args.corpus_sha256)
    if len(paths) != 883:
        raise ValueError("Expected the frozen 883-work training split")
    cfg = load_config(RECIPE)
    cfg.dataset.data_dir = str(args.manifest)
    report = replay(cfg, _loader(cfg))
    report.update(manifest_sha256=args.manifest_sha256, corpus_sha256=args.corpus_sha256)
    n = report["totals"]["bal_gaps03"]["faded_windows"]
    report["coverage_ok"] = 1000 <= n <= 1200
    atomic_write_json(args.out, report)
    print(f"Balanced trace windows {n}/40000")
    if not report["coverage_ok"]:
        raise SystemExit("Review coverage before launching")


if __name__ == "__main__":
    main()
