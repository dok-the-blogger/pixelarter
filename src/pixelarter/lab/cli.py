"""CLI subcommands for `pixelarter lab`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pixelarter.lab.paired import (
    load_paired_suite,
    write_paired_dir_suite_manifest,
    write_paired_suite_manifest,
)
from pixelarter.lab.registry import ModelEntry, ModelRegistry
from pixelarter.lab.runner import LabRunner
from pixelarter.lab.screen import screen_report
from pixelarter.lab.selective import selective_report
from pixelarter.lab.server import DEFAULT_LAB_HOST, DEFAULT_LAB_PORT, serve_lab
from pixelarter.lab.strokes import stroke_report
from pixelarter.lab.wild import import_wild_manifest


def cmd_lab_register(args: argparse.Namespace) -> None:
    lab_dir = Path(args.lab_dir)
    reg_path = lab_dir / "models.json"
    registry = ModelRegistry.load(reg_path)
    entry = ModelEntry(
        alias=args.alias,
        job_id=args.job_id,
        role=args.role,
        architecture=args.architecture,
        base_channels=args.base_channels,
        num_blocks=args.num_blocks,
        input_size=args.input_size,
        target_size=args.target_size,
        epochs=args.epochs,
        lr_schedule=args.lr_schedule,
        loss_function=args.loss_function,
        weights_path=str(args.weights) if args.weights else "",
        training_metrics_path=str(args.metrics) if args.metrics else "",
        notes=args.notes or "",
        base_model_alias=args.base_model_alias or None,
    )
    registry.upsert(entry)
    registry.save(reg_path)
    print(f"Registered model {entry.alias!r} ({entry.role}) in {reg_path}")


def cmd_lab_set_roles(args: argparse.Namespace) -> None:
    lab_dir = Path(args.lab_dir)
    reg_path = lab_dir / "models.json"
    registry = ModelRegistry.load(reg_path)
    registry.set_ab_roles(args.model_a, args.model_b)
    registry.save(reg_path)
    print(f"Updated A/B roles: A={args.model_a}, B={args.model_b}")


def cmd_lab_import_wild(args: argparse.Namespace) -> None:
    lab_dir = Path(args.lab_dir)
    out_path = lab_dir / "wild_suite.json"
    suite = import_wild_manifest(Path(args.manifest), output_manifest_path=out_path)
    print(f"Imported {len(suite['works'])} wild works into {out_path}")


def cmd_lab_import_paired(args: argparse.Namespace) -> None:
    lab_dir = Path(args.lab_dir)
    out_path = lab_dir / "paired_suite.json"
    if args.works_dir is not None:
        manifest = write_paired_dir_suite_manifest(
            Path(args.works_dir),
            out_path,
            benchmark=args.benchmark,
            preset=args.preset,
        )
    elif args.archive is not None:
        manifest = write_paired_suite_manifest(
            Path(args.archive),
            out_path,
            benchmark=args.benchmark,
            preset=args.preset,
        )
    else:
        raise ValueError("Provide either --archive or --works-dir")
    print(
        f"Configured paired suite ({manifest['benchmark']}, preset={manifest['preset']}, "
        f"{len(manifest['work_ids']) or 'all'} works × {len(manifest['cases'])} cases) in {out_path}"
    )


def cmd_lab_build(args: argparse.Namespace) -> None:
    lab_dir = Path(args.lab_dir)
    runner = LabRunner(lab_dir, device=args.device, batch_size=args.batch_size)
    registry = runner.load_registry()

    wild_ui = None
    wild_digest = None
    wild_path = Path(args.wild_suite) if args.wild_suite else (lab_dir / "wild_suite.json")
    if wild_path.is_file():
        wild_suite = json.loads(wild_path.read_text(encoding="utf-8"))
        wild_ui, wild_digest = runner.evaluate_wild_suite(
            registry, wild_suite, run_idempotency=not args.skip_idempotency
        )

    paired_ui = None
    paired_digest = None
    if not args.skip_paired:
        paired_path = (
            Path(args.paired_suite) if args.paired_suite else (lab_dir / "paired_suite.json")
        )
        if paired_path.is_file():
            benchmark_name, benchmark_sha256, paired_works = load_paired_suite(paired_path)
            paired_ui, paired_digest = runner.evaluate_paired_cases(
                registry,
                paired_works,
                benchmark_name=benchmark_name,
                benchmark_sha256=benchmark_sha256,
            )

    stats = runner.publish(
        registry,
        paired_ui=paired_ui,
        paired_digest=paired_digest,
        wild_ui=wild_ui,
        wild_digest=wild_digest,
        auto_paired=not args.skip_paired,
        auto_quasi=not args.skip_paired,
    )
    print(json.dumps(stats.__dict__, ensure_ascii=False, indent=2))


def cmd_lab_strokes(args: argparse.Namespace) -> None:
    report = stroke_report(
        args.lab_dir,
        args.models,
        works=args.works,
        device=args.device,
        batch_size=args.batch_size,
        wild=args.wild,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


def cmd_lab_screen(args: argparse.Namespace) -> None:
    report = screen_report(
        args.lab_dir,
        args.model_a,
        args.model_b,
        works=args.works,
        device=args.device,
        batch_size=args.batch_size,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


def cmd_lab_selective(args: argparse.Namespace) -> None:
    report = selective_report(args.lab_dir, args.model_a, args.model_b)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


def cmd_lab_serve(args: argparse.Namespace) -> None:
    serve_lab(
        Path(args.lab_dir),
        host=args.host,
        port=args.port,
        device=args.device,
        batch_size=args.batch_size,
        token_file=Path(args.token_file) if args.token_file else None,
        open_browser=args.open_browser,
    )


def register_lab_subcommands(subparsers: argparse._SubParsersAction) -> None:
    lab_parser = subparsers.add_parser("lab", help="Persistent Pixelarter Lab bench commands")
    lab_sub = lab_parser.add_subparsers(dest="lab_command", required=True)

    reg = lab_sub.add_parser("register", help="Register or update a model in lab/models.json")
    reg.add_argument("--lab-dir", type=Path, required=True)
    reg.add_argument("--alias", required=True)
    reg.add_argument("--job-id", required=True)
    reg.add_argument(
        "--role",
        choices=("champion", "candidate", "baseline", "control", "archived"),
        default="candidate",
    )
    reg.add_argument("--architecture", default="residual_cnn")
    reg.add_argument("--base-channels", type=int, default=128)
    reg.add_argument("--num-blocks", type=int, default=16)
    reg.add_argument("--input-size", type=int, default=64)
    reg.add_argument("--target-size", type=int, default=16)
    reg.add_argument("--epochs", type=int, default=100)
    reg.add_argument("--lr-schedule", default="cosine_60_100")
    reg.add_argument("--loss-function", default="structural_v2")
    reg.add_argument("--weights", type=Path)
    reg.add_argument("--metrics", type=Path)
    reg.add_argument("--notes", default="")
    reg.add_argument("--base-model-alias", default=None)
    reg.set_defaults(func=cmd_lab_register)

    roles = lab_sub.add_parser(
        "set-roles", help="Set default A/B comparison slots without rerunning models"
    )
    roles.add_argument("--lab-dir", type=Path, required=True)
    roles.add_argument("--model-a", required=True)
    roles.add_argument("--model-b", required=True)
    roles.set_defaults(func=cmd_lab_set_roles)

    imp = lab_sub.add_parser(
        "import-wild", help="Import a Wild JPEG manifest with verified raw RGB hashes"
    )
    imp.add_argument("--lab-dir", type=Path, required=True)
    imp.add_argument("--manifest", type=Path, required=True)
    imp.set_defaults(func=cmd_lab_import_wild)

    imp_p = lab_sub.add_parser(
        "import-paired", help="Create lab/paired_suite.json pointing to a calib43/calib45 archive"
    )
    imp_p.add_argument("--lab-dir", type=Path, required=True)
    imp_p.add_argument("--archive", type=Path, default=None)
    imp_p.add_argument("--works-dir", type=Path, default=None)
    imp_p.add_argument(
        "--benchmark",
        choices=("calib43", "calib45", "calib_art", "calib_art_quasi"),
        default="calib43",
    )
    imp_p.add_argument("--preset", choices=("compact", "full", "quasi_art"), default="compact")
    imp_p.set_defaults(func=cmd_lab_import_paired)

    bld = lab_sub.add_parser(
        "build", help="Incrementally evaluate missing cache entries and publish lab UI"
    )
    bld.add_argument("--lab-dir", type=Path, required=True)
    bld.add_argument("--wild-suite", type=Path)
    bld.add_argument("--paired-suite", type=Path)
    bld.add_argument("--skip-paired", action="store_true")
    bld.add_argument("--device", choices=("cpu", "cuda"))
    bld.add_argument("--batch-size", type=int, default=16)
    bld.add_argument("--skip-idempotency", action="store_true")
    bld.set_defaults(func=cmd_lab_build)

    strokes = lab_sub.add_parser(
        "strokes", help="Evaluate broken and dotted strokes without publishing"
    )
    strokes.add_argument("--lab-dir", type=Path, required=True)
    strokes.add_argument(
        "--models", nargs="+", required=True, help="Registered Lab aliases to compare"
    )
    strokes.add_argument(
        "--works", type=int, help="Optional area-rank screen size. Default: full suite"
    )
    strokes.add_argument("--device", choices=("cpu", "cuda"))
    strokes.add_argument("--batch-size", type=int, default=16)
    strokes.add_argument(
        "--wild", action="store_true", help="Also measure joins on untouched Wild grids"
    )
    strokes.set_defaults(func=cmd_lab_strokes)

    screen = lab_sub.add_parser(
        "screen", help="Quick A/B on a Paired subset, warming the cache without publishing"
    )
    screen.add_argument("--lab-dir", type=Path, required=True)
    screen.add_argument("--model-a", help="Alias A (default from models.json)")
    screen.add_argument("--model-b", help="Alias B (default from models.json)")
    screen.add_argument("--works", type=int, default=5, help="Number of works sampled by area rank")
    screen.add_argument("--device", choices=("cpu", "cuda"))
    screen.add_argument("--batch-size", type=int, default=16)
    screen.set_defaults(func=cmd_lab_screen)

    selective = lab_sub.add_parser(
        "selective", help="Score restoration and preservation from published Paired PNGs on CPU"
    )
    selective.add_argument("--lab-dir", type=Path, required=True)
    selective.add_argument("--model-a", help="Alias A (default from lab-data.js)")
    selective.add_argument("--model-b", help="Alias B (default from lab-data.js)")
    selective.set_defaults(func=cmd_lab_selective)

    srv = lab_sub.add_parser(
        "serve", help="Run loopback HTTP server for live Python/CUDA Wild uploads"
    )
    srv.add_argument("--lab-dir", type=Path, required=True)
    srv.add_argument("--host", default=DEFAULT_LAB_HOST, choices=(DEFAULT_LAB_HOST,))
    srv.add_argument("--port", type=int, default=DEFAULT_LAB_PORT)
    srv.add_argument("--device", choices=("cuda", "cpu"))
    srv.add_argument("--batch-size", type=int, default=16)
    srv.add_argument("--token-file", type=Path)
    srv.add_argument("--open-browser", action="store_true")
    srv.set_defaults(func=cmd_lab_serve)
