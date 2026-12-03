from pathlib import Path
from pickle import UnpicklingError

import torch
import torch.nn as nn

from ..config import (
    Config,
    DataLoaderConfig,
    DatasetConfig,
    DegradationConfig,
    ModelConfig,
    TrainingConfig,
)
from ..models.factory import build_model


def load_checkpoint(checkpoint_path: str | Path) -> dict:
    """Read current and legacy Pixelarter checkpoints onto CPU."""
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except UnpicklingError as error:
        if not hasattr(torch.serialization, "safe_globals"):
            error.add_note("Legacy Pixelarter checkpoints containing Config require PyTorch 2.5+.")
            raise
        # Early checkpoints stored the project's config dataclasses alongside the weights.
        with torch.serialization.safe_globals(
            [
                Config,
                DatasetConfig,
                DataLoaderConfig,
                ModelConfig,
                TrainingConfig,
                DegradationConfig,
            ]
        ):
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    if not isinstance(checkpoint, dict):
        raise ValueError(f"Expected a checkpoint dictionary in {checkpoint_path}")
    return checkpoint


def load_model(
    checkpoint_path: str | Path, model_config: ModelConfig, device: str | torch.device
) -> nn.Module:
    """Restore a Pixelarter model for inference using the architecture from model_config."""
    checkpoint = load_checkpoint(checkpoint_path)
    model = build_model(model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval()


# Backward-compatible alias used by scripts/infer.py, evaluation.py, and existing tests.
load_baseline_model = load_model
