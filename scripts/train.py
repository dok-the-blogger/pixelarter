import argparse
import os
import sys
from pathlib import Path

from pixelarter.config import load_config
from pixelarter.training.loop import LATEST_CHECKPOINT, train_loop


def main():
    parser = argparse.ArgumentParser(description="Run pixelarter baseline training.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML configuration file.")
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

    args = parser.parse_args()

    if not os.path.exists(args.config):
        print(f"Error: Config file not found at {args.config}")
        sys.exit(1)

    config = load_config(args.config)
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
