import argparse
import math
import os
import sys
from pathlib import Path

from pixelarter.config import PRESERVATION_ARMS, STROKE_ARMS, load_config
from pixelarter.training.loop import LATEST_CHECKPOINT, train_loop


def _apply_cli_overrides(config, args, parser):
    try:
        if args.stroke_loss_weight is not None:
            config = config.with_stroke_loss_weight(args.stroke_loss_weight)
        if args.stroke_arm:
            config = config.with_stroke_arm(args.stroke_arm)
        if args.stroke_protect_weight is not None:
            config = config.with_stroke_protect_weight(args.stroke_protect_weight)
        if args.preservation_arm:
            if not (args.resume or args.init_weights or config.training.init_weights):
                parser.error("Start each arm with --init-weights or resume its own checkpoint")
            config = config.with_preservation_arm(args.preservation_arm)
        if args.save_dir is not None:
            config = config.with_save_dir(str(args.save_dir))
    except ValueError as error:
        parser.error(str(error))
    return config


def main():
    parser = argparse.ArgumentParser(description="Run pixelarter baseline training.")
    parser.add_argument(
        "--config", type=str, required=True, help="Path to YAML configuration file."
    )
    parser.add_argument(
        "--resume",
        nargs="?",
        const=True,
        type=Path,
        metavar="CHECKPOINT",
        help="Continue training. With --resume alone, use latest_model.pth in training.save_dir.",
    )
    parser.add_argument(
        "--resume-state",
        type=Path,
        default=None,
        metavar="RESUME_PT",
        help="Explicit continuation state sidecar (epoch_XXXX_resume.pt or latest_resume.pt) paired with --resume.",
    )
    parser.add_argument(
        "--max-train-seconds",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Cleanly stop at an epoch boundary before exceeding this training wall-clock budget.",
    )
    parser.add_argument(
        "--init-weights",
        type=Path,
        default=None,
        metavar="CHECKPOINT",
        help="Warm-start model weights or supply a Pass-1 teacher checkpoint for Pass-2 distillation.",
    )
    parser.add_argument(
        "--teacher-weights",
        type=Path,
        default=None,
        metavar="CHECKPOINT",
        help="Optional frozen Pass-1 teacher checkpoint (preserved across --resume for Pass-2 distillation).",
    )
    parser.add_argument(
        "--tail-init-weights",
        type=Path,
        default=None,
        metavar="CHECKPOINT",
        help="Optional Stage 8.2 tail checkpoint for UnifiedPaletteCNN dual warm-start.",
    )
    arms = parser.add_mutually_exclusive_group()
    arms.add_argument(
        "--stroke-arm",
        choices=STROKE_ARMS,
        help="Run a matched stroke trial from a full parent checkpoint.",
    )
    parser.add_argument(
        "--stroke-protect-weight",
        type=float,
        default=None,
        help="Additional weight on untouched intentional spaces and junctions.",
    )
    parser.add_argument(
        "--stroke-loss-weight",
        type=float,
        default=None,
        help="Override training.stroke_loss_weight for Stage 8.6b targeted stroke-pixel supervision.",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="Override training.save_dir (applied after arm suffixing, useful for matrix sweeps).",
    )
    arms.add_argument(
        "--preservation-arm",
        choices=tuple(PRESERVATION_ARMS),
        help="Use the Stage 8.5 control, strong (2x) or soft (0.3x) ring in separate run directories.",
    )

    args = parser.parse_args()

    if args.resume_state is not None and not args.resume:
        parser.error("--resume-state requires --resume")
    if args.max_train_seconds is not None and (
        not math.isfinite(args.max_train_seconds) or args.max_train_seconds <= 0
    ):
        parser.error("--max-train-seconds must be a finite positive number")

    if not os.path.exists(args.config):
        print(f"Error: Config file not found at {args.config}")
        sys.exit(1)

    config = _apply_cli_overrides(load_config(args.config), args, parser)
    print(f"Loaded config: {config}")

    resume_from = args.resume
    if resume_from is True:
        resume_from = Path(config.training.save_dir) / LATEST_CHECKPOINT
    try:
        train_loop(
            config,
            resume_from=resume_from,
            resume_state_from=args.resume_state,
            init_from=args.init_weights,
            teacher_from=args.teacher_weights,
            tail_init_from=args.tail_init_weights,
            max_train_seconds=args.max_train_seconds,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
