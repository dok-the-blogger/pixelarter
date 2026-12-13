import argparse
import os
import sys
from pathlib import Path

from pixelarter.config import PRESERVATION_ARMS, STROKE_ARMS, load_config
from pixelarter.training.loop import LATEST_CHECKPOINT, train_loop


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
        "--stroke-arm", choices=STROKE_ARMS, help="Run one matched Stage 8.6 trial from 8.5 strong."
    )
    arms.add_argument(
        "--preservation-arm",
        choices=tuple(PRESERVATION_ARMS),
        help="Use the Stage 8.5 control, strong (2x) or soft (0.3x) ring in separate run directories.",
    )

    args = parser.parse_args()

    if not os.path.exists(args.config):
        print(f"Error: Config file not found at {args.config}")
        sys.exit(1)

    config = load_config(args.config)
    if args.stroke_arm:
        try:
            config = config.with_stroke_arm(args.stroke_arm)
        except ValueError as error:
            parser.error(str(error))
    if args.preservation_arm:
        if not (args.resume or args.init_weights or config.training.init_weights):
            parser.error("Start each arm with --init-weights or resume its own checkpoint")
        try:
            config = config.with_preservation_arm(args.preservation_arm)
        except ValueError as error:
            parser.error(str(error))
    print(f"Loaded config: {config}")

    resume_from = args.resume
    if resume_from is True:
        resume_from = Path(config.training.save_dir) / LATEST_CHECKPOINT
    try:
        train_loop(
            config,
            resume_from=resume_from,
            init_from=args.init_weights,
            teacher_from=args.teacher_weights,
            tail_init_from=args.tail_init_weights,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
