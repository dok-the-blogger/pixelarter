from pathlib import Path
from pickle import UnpicklingError

import torch

from ..config import (
    Config,
    DataLoaderConfig,
    DatasetConfig,
    DegradationConfig,
    ModelConfig,
    TrainingConfig,
)
from ..models.baseline import BaselineCNN


def load_baseline_model(
    checkpoint_path: str | Path, model_config: ModelConfig, device: str | torch.device
) -> BaselineCNN:
    """Restore the baseline for inference using the architecture from the supplied config."""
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

    model = BaselineCNN(
        in_channels=model_config.in_channels,
        out_channels=model_config.out_channels,
        head_type=model_config.head_type,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval()
