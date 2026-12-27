import torch.nn as nn

from ..config import ModelConfig
from .baseline import BaselineCNN
from .context_residual import ContextResidualCNN
from .gated_residual import GatedResidualCNN
from .palette_refiner import PaletteRefinerCNN
from .polished_gated import PolishedGatedCNN
from .residual import ResidualCNN
from .selective_refiner import SelectiveMultiScaleRefinerCNN
from .unified_palette import UnifiedPaletteCNN

BASELINE_MODEL_NAMES = ("baseline_unet", "baseline_cnn")
RESIDUAL_MODEL_NAMES = (
    "residual_cnn",
    "context_residual_cnn",
    "gated_residual_cnn",
    "polished_gated_cnn",
    "palette_refiner_cnn",
    "unified_palette_cnn",
    "selective_multiscale_refiner_cnn",
)
SUPPORTED_MODEL_NAMES = (*BASELINE_MODEL_NAMES, *RESIDUAL_MODEL_NAMES)


def canonical_model_name(name: str) -> str:
    """Normalize legacy baseline aliases while preserving distinct architecture names."""
    if name in BASELINE_MODEL_NAMES:
        return "baseline_cnn"
    if name in RESIDUAL_MODEL_NAMES:
        return name
    raise ValueError(
        f"Unknown model name: {name!r}. Supported models: {', '.join(SUPPORTED_MODEL_NAMES)}"
    )


def build_model(model_config: ModelConfig) -> nn.Module:
    """Instantiate a supported Pixelarter restoration model from ModelConfig."""
    arch = canonical_model_name(model_config.name)
    base_channels = getattr(model_config, "base_channels", 32)
    num_blocks = getattr(model_config, "num_blocks", 6)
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
            num_blocks=num_blocks,
            head_type=model_config.head_type,
        )
    if arch == "gated_residual_cnn":
        return GatedResidualCNN(
            in_channels=model_config.in_channels,
            base_channels=base_channels,
            out_channels=model_config.out_channels,
            num_blocks=num_blocks,
            head_type=model_config.head_type,
        )
    if arch == "polished_gated_cnn":
        return PolishedGatedCNN(
            in_channels=model_config.in_channels,
            base_channels=base_channels,
            out_channels=model_config.out_channels,
            num_blocks=num_blocks,
            head_type=model_config.head_type,
        )
    if arch == "palette_refiner_cnn":
        return PaletteRefinerCNN(
            in_channels=model_config.in_channels,
            base_channels=base_channels,
            out_channels=model_config.out_channels,
            num_blocks=num_blocks,
            head_type=model_config.head_type,
        )
    if arch == "unified_palette_cnn":
        return UnifiedPaletteCNN(
            in_channels=model_config.in_channels,
            base_channels=base_channels,
            out_channels=model_config.out_channels,
            num_blocks=num_blocks,
            head_type=model_config.head_type,
        )
    if arch == "selective_multiscale_refiner_cnn":
        return SelectiveMultiScaleRefinerCNN(
            in_channels=model_config.in_channels,
            base_channels=base_channels,
            out_channels=model_config.out_channels,
            num_blocks=num_blocks,
            head_type=model_config.head_type,
            curve_context_blocks=getattr(model_config, "curve_context_blocks", None),
            film_conditioning=getattr(model_config, "film_conditioning", None),
            region_aware_context=getattr(model_config, "region_aware_context", None),
            multiscale_region_context=getattr(model_config, "multiscale_region_context", None),
            exterior_bg_head=getattr(model_config, "exterior_bg_head", None),
            grid_parity_input=getattr(model_config, "grid_parity_input", None),
            dither_gate_head=getattr(model_config, "dither_gate_head", None),
            gradient_checkpointing=getattr(model_config, "gradient_checkpointing", None),
        )
    return ResidualCNN(
        in_channels=model_config.in_channels,
        base_channels=base_channels,
        out_channels=model_config.out_channels,
        num_blocks=num_blocks,
        head_type=model_config.head_type,
    )
