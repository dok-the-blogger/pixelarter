import math
from dataclasses import dataclass, field
from typing import Literal

import yaml


@dataclass
class DatasetConfig:
    data_dir: str
    input_size: int = 32
    target_size: int = 16
    epoch_length: int = 1000
    source_format: Literal["auto", "pixelart", "raster"] = "auto"
    pixelart_cache_mib: int = 32
    manifest_path: str | None = None


@dataclass
class DataLoaderConfig:
    batch_size: int = 32
    num_workers: int = 4
    shuffle: bool = True


@dataclass
class ModelConfig:
    name: str = "baseline_unet"
    in_channels: int = 3
    out_channels: int = 3
    head_type: str = "rgb"
    base_channels: int = 32
    num_blocks: int = 6

    def __post_init__(self):
        if self.name not in ("baseline_unet", "baseline_cnn", "residual_cnn"):
            raise ValueError(f"Unknown model name: {self.name!r}")
        if self.base_channels < 1:
            raise ValueError(f"base_channels must be >= 1, got {self.base_channels!r}")
        if self.num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {self.num_blocks!r}")


@dataclass
class TrainingConfig:
    epochs: int = 100
    lr: float = 1e-4
    device: str = "cuda"
    save_dir: str = "runs/baseline"
    log_every_n_steps: int = 50
    loss: Literal["mse", "l1", "structural_v1", "structural_v2"] = "mse"
    seed: int | None = None
    lr_schedule: Literal["constant", "cosine"] = "constant"
    min_lr: float = 1e-5
    lr_decay_start_epoch: int = 0
    lr_decay_end_epoch: int = 100

    def __post_init__(self):
        if self.lr_schedule not in ("constant", "cosine"):
            raise ValueError(f"Unknown learning-rate schedule: {self.lr_schedule!r}")
        if self.lr_schedule == "cosine":
            if (
                type(self.lr_decay_start_epoch) is not int
                or type(self.lr_decay_end_epoch) is not int
                or not 0 <= self.lr_decay_start_epoch < self.lr_decay_end_epoch
            ):
                raise ValueError("Cosine decay requires 0 <= start epoch < end epoch")
            if not (math.isfinite(self.lr) and 0 < self.min_lr <= self.lr):
                raise ValueError("Cosine decay requires a finite 0 < min_lr <= lr")
        if self.loss not in ("mse", "l1", "structural_v1", "structural_v2"):
            raise ValueError(f"Unknown training loss: {self.loss!r}")
        if self.seed is not None and (type(self.seed) is not int or self.seed < 0):
            raise ValueError(f"training.seed must be a non-negative integer or None, got {self.seed!r}")


@dataclass
class DegradationConfig:
    enabled: bool = True
    scale_range: tuple[float, float] = (1.0, 4.0)
    noise_var_range: tuple[float, float] = (0.0, 0.005)
    color_jitter_strength: float = 0.05
    blur_prob: float = 0.3
    jpeg_prob: float = 0.2
    shift_prob: float = 0.5
    profile: Literal[
        "baseline",
        "clean_weak_mix",
        "restoration_v1",
        "near_pixelart_v1",
        "near_pixelart_hard_v1",
        "near_pixelart_rescale_v1",
        "near_pixelart_v2",
    ] = "baseline"

    def __post_init__(self):
        if self.profile not in (
            "baseline",
            "clean_weak_mix",
            "restoration_v1",
            "near_pixelart_v1",
            "near_pixelart_hard_v1",
            "near_pixelart_rescale_v1",
            "near_pixelart_v2",
        ):
            raise ValueError(f"Unknown degradation profile: {self.profile!r}")


@dataclass
class Config:
    dataset: DatasetConfig
    dataloader: DataLoaderConfig
    model: ModelConfig
    training: TrainingConfig
    degradation: DegradationConfig = field(default_factory=DegradationConfig)


def load_config(path: str) -> Config:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)

    # Simple manual mapping to dataclasses
    dataset_cfg = DatasetConfig(**data.get("dataset", {}))
    dataloader_cfg = DataLoaderConfig(**data.get("dataloader", {}))
    model_cfg = ModelConfig(**data.get("model", {}))
    training_cfg = TrainingConfig(**data.get("training", {}))

    deg_data = data.get("degradation", {})
    if "scale_range" in deg_data and isinstance(deg_data["scale_range"], list):
        deg_data["scale_range"] = tuple(deg_data["scale_range"])
    if "noise_var_range" in deg_data and isinstance(deg_data["noise_var_range"], list):
        deg_data["noise_var_range"] = tuple(deg_data["noise_var_range"])

    degradation_cfg = DegradationConfig(**deg_data)

    return Config(
        dataset=dataset_cfg,
        dataloader=dataloader_cfg,
        model=model_cfg,
        training=training_cfg,
        degradation=degradation_cfg,
    )
