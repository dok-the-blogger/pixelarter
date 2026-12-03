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
        "--resume", nargs="?", const=True, type=Path, metavar="CHECKPOINT",
        help="Continue training. With --resume alone, use latest_model.pth in training.save_dir.",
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
        train_loop(config, resume_from=resume_from)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")

if __name__ == "__main__":
    main()
