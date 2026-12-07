import torch.nn as nn

from ..config import ModelConfig
from .baseline import BaselineCNN
from .context_residual import ContextResidualCNN
from .residual import ResidualCNN

BASELINE_MODEL_NAMES = ("baseline_cnn", "baseline_unet")
SUPPORTED_MODEL_NAMES = (*BASELINE_MODEL_NAMES, "residual_cnn", "context_residual_cnn")


def canonical_model_name(name: str) -> str:
    """Normalize legacy baseline aliases while preserving distinct architecture names."""
    if name in BASELINE_MODEL_NAMES:
        return "baseline_cnn"
    if name in ("residual_cnn", "context_residual_cnn"):
        return name
    raise ValueError(
        f"Unknown model name: {name!r}. Supported models: {', '.join(SUPPORTED_MODEL_NAMES)}"
    )


def build_model(model_config: ModelConfig) -> nn.Module:
    """Instantiate a supported Pixelarter restoration model from ModelConfig."""
    arch = canonical_model_name(model_config.name)
    base_channels = getattr(model_config, "base_channels", 32)
    if arch == "baseline_cnn":
        return BaselineCNN(
            in_channels=model_config.in_channels,
            base_channels=base_channels,
            out_channels=model_config.out_channels,
            head_type=model_config.head_type,
        )
    if arch == "context_residual_cnn":
        return ContextResidualCNN(
            in_channels=model_config.in_channels,
            base_channels=base_channels,
            out_channels=model_config.out_channels,
            num_blocks=getattr(model_config, "num_blocks", 6),
            head_type=model_config.head_type,
        )
    return ResidualCNN(
        in_channels=model_config.in_channels,
        base_channels=base_channels,
        out_channels=model_config.out_channels,
        num_blocks=getattr(model_config, "num_blocks", 6),
        head_type=model_config.head_type,
    )
