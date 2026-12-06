import argparse
import os
import sys

import torch

from pixelarter.config import load_config
from pixelarter.inference.checkpoint import load_baseline_model
from pixelarter.inference.grid import CELL_METHODS, DEFAULT_CELL_METHOD
from pixelarter.inference.pipeline import run_tiled_inference


def main():
    parser = argparse.ArgumentParser(description="Run pixelarter inference on a single image.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML configuration file.")
    parser.add_argument("--input", type=str, required=True, help="Path to input degraded image.")
    parser.add_argument("--output", type=str, required=True, help="Path to output restored image.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint.")
    parser.add_argument("--cell-size", type=int, help="Optional source pixels per logical cell side.")
    parser.add_argument("--cell-method", choices=CELL_METHODS, default=DEFAULT_CELL_METHOD,
                        help="Sampling for --cell-size (default: %(default)s)")

    args = parser.parse_args()

    if not os.path.exists(args.config):
        print(f"Error: Config file not found at {args.config}")
        sys.exit(1)

    config = load_config(args.config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading checkpoint {args.checkpoint} on {device}")

    model = load_baseline_model(args.checkpoint, config.model, device)

    run_tiled_inference(
        model=model,
        input_image_path=args.input,
        output_image_path=args.output,
        input_size=config.dataset.input_size,
        target_size=config.dataset.target_size,
        device=device,
        cell_size=args.cell_size,
        cell_method=args.cell_method,
    )

if __name__ == "__main__":
    main()
