import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

import yaml


@dataclass
class DatasetConfig:
    data_dir: str
    input_size: int = 32
    target_size: int = 16
    epoch_length: int = 1000
    source_format: Literal["auto", "pixelart", "raster"] = "auto"
    pixelart_cache_mib: int = 512
    manifest_path: str | None = None
    art_v4_pool_prob: float = 0.35
    fonts_ui_pool_prob: float = 0.0
    portraits_micro_pool_prob: float = 0.0
    complex_silhouettes_pool_prob: float = 0.0

    def __post_init__(self):
        for field_name in (
            "art_v4_pool_prob",
            "fonts_ui_pool_prob",
            "portraits_micro_pool_prob",
            "complex_silhouettes_pool_prob",
        ):
            val = getattr(self, field_name)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or not 0.0 <= val <= 1.0
            ):
                raise ValueError(
                    f"dataset.{field_name} must be a finite float in [0, 1], got {val!r}"
                )
        extra_total = (
            self.fonts_ui_pool_prob
            + self.portraits_micro_pool_prob
            + self.complex_silhouettes_pool_prob
        )
        if extra_total > 0.0 and extra_total + self.art_v4_pool_prob >= 1.0:
            active_names = ", ".join(
                name
                for name, val in (
                    ("fonts_ui", self.fonts_ui_pool_prob),
                    ("portraits_micro", self.portraits_micro_pool_prob),
                    ("complex_silhouettes", self.complex_silhouettes_pool_prob),
                )
                if val > 0.0
            )
            raise ValueError(
                f"Named dataset pools ({active_names}) must leave positive probability for base/other works"
            )


@dataclass
class DataLoaderConfig:
    batch_size: int = 32
    num_workers: int = 4
    shuffle: bool = True
    persistent_workers: bool = True
    pin_memory: bool = True
    prefetch_factor: int | None = 4

    def __post_init__(self):
        if self.prefetch_factor is not None and (
            type(self.prefetch_factor) is not int or self.prefetch_factor < 1
        ):
            raise ValueError(
                f"dataloader.prefetch_factor must be an int >= 1 or None, got {self.prefetch_factor!r}"
            )


@dataclass
class ModelConfig:
    name: str = "baseline_unet"
    in_channels: int = 3
    out_channels: int = 3
    head_type: str = "rgb"
    base_channels: int = 32
    num_blocks: int = 6
    curve_context_blocks: int | None = None
    film_conditioning: bool | None = None
    region_aware_context: bool | None = None
    multiscale_region_context: bool | None = None
    exterior_bg_head: bool | None = None
    grid_parity_input: bool | None = None
    dither_gate_head: bool | None = None
    gradient_checkpointing: bool | Literal["partial"] | None = None

    def __post_init__(self):
        if self.name not in (
            "baseline_unet",
            "baseline_cnn",
            "residual_cnn",
            "context_residual_cnn",
            "gated_residual_cnn",
            "polished_gated_cnn",
            "palette_refiner_cnn",
            "unified_palette_cnn",
            "selective_multiscale_refiner_cnn",
        ):
            raise ValueError(f"Unknown model name: {self.name!r}")
        if self.base_channels < 1:
            raise ValueError(f"base_channels must be >= 1, got {self.base_channels!r}")
        if self.num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {self.num_blocks!r}")
        if self.curve_context_blocks is not None and (
            type(self.curve_context_blocks) is not int or self.curve_context_blocks < 0
        ):
            raise ValueError(
                "model.curve_context_blocks must be a non-negative int or None, "
                f"got {self.curve_context_blocks!r}"
            )
        for flag_name in (
            "film_conditioning",
            "region_aware_context",
            "multiscale_region_context",
            "exterior_bg_head",
            "grid_parity_input",
            "dither_gate_head",
        ):
            val = getattr(self, flag_name)
            if val is not None and type(val) is not bool:
                raise ValueError(f"model.{flag_name} must be a bool or None, got {val!r}")
        if self.gradient_checkpointing is not None:
            if self.name != "selective_multiscale_refiner_cnn":
                raise ValueError("model.gradient_checkpointing requires a selective refiner")
            if (
                type(self.gradient_checkpointing) is not bool
                and self.gradient_checkpointing != "partial"
            ):
                raise ValueError(
                    "model.gradient_checkpointing must be true, false, partial or null"
                )


def _validate_cosine_schedule(training: "TrainingConfig") -> None:
    if (
        type(training.lr_decay_start_epoch) is not int
        or type(training.lr_decay_end_epoch) is not int
        or not 0 <= training.lr_decay_start_epoch < training.lr_decay_end_epoch
    ):
        raise ValueError("Cosine decay requires 0 <= start epoch < end epoch")
    if not (math.isfinite(training.lr) and 0 < training.min_lr <= training.lr):
        raise ValueError("Cosine decay requires a finite 0 < min_lr <= lr")
    if (
        type(training.warmup_epochs) is not int
        or training.warmup_epochs < 0
        or (training.warmup_epochs > 0 and training.warmup_epochs >= training.lr_decay_end_epoch)
    ):
        raise ValueError(
            "Cosine warmup_epochs must satisfy 0 <= warmup_epochs < lr_decay_end_epoch"
        )


LEGACY_STROKE_ARMS = ("control", "gaps", "bidirectional")
PROTECTED_ARMS = ("protected", "balanced")
STROKE_ARMS = LEGACY_STROKE_ARMS + PROTECTED_ARMS


@dataclass(frozen=True)
class StrokeSampling:
    """Stage 8.6c. Only the balanced arm changes the length mix and fading."""

    quota_steps: int
    long_probability: float
    short_trace_probability: float
    edge: tuple[float, float]
    center: tuple[float, float]
    short: tuple[float, float]

    def __post_init__(self):
        if type(self.quota_steps) is not int or not 1 <= self.quota_steps <= 64:
            raise ValueError("quota_steps must be an integer in 1..64")
        for key in ("edge", "center", "short"):
            bounds = getattr(self, key)
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                raise ValueError(f"Invalid stroke sampling range: {key}")
            object.__setattr__(self, key, tuple(bounds))
        for value in (
            self.long_probability,
            self.short_trace_probability,
            *self.edge,
            *self.center,
            *self.short,
        ):
            if type(value) not in (float, int) or not 0 < value < 1:
                raise ValueError("Stroke probabilities and fractions must be in (0,1)")
        if not (
            self.edge[0] <= self.edge[1] <= self.center[0] <= self.center[1]
            and self.short[0] <= self.short[1]
        ):
            raise ValueError("Stroke fade ranges must be ordered")


@dataclass
class TrainingConfig:
    epochs: int = 100
    lr: float = 1e-4
    device: str = "cuda"
    save_dir: str = "runs/baseline"
    log_every_n_steps: int = 50
    loss: Literal[
        "mse",
        "l1",
        "structural_v1",
        "structural_v2",
        "structural_v3",
        "structural_v4",
        "structural_v5",
        "structural_v6",
        "structural_v7",
        "selective_refiner_v1",
        "selective_refiner_v2",
        "selective_refiner_v3",
        "selective_refiner_v4",
        "selective_refiner_v5",
        "selective_refiner_v6",
        "selective_refiner_v7",
    ] = "mse"
    seed: int | None = None
    lr_schedule: Literal["constant", "cosine"] = "constant"
    min_lr: float = 1e-5
    lr_decay_start_epoch: int = 0
    lr_decay_end_epoch: int = 100
    warmup_epochs: int = 0
    init_weights: str | None = None
    tail_init_weights: str | None = None
    amp: Literal["auto", "bf16", "fp16", "off"] = "auto"
    max_grad_norm: float | None = 1.0
    stem_lr_mult: float | None = None
    preservation_weight: float = 0.0
    preservation_ring_mult: float = 1.0
    stroke_arm: str | None = None
    stroke_loss_weight: float = 0.0
    stroke_protect_weight: float = 0.0
    stroke_sampling: StrokeSampling | None = None
    checkpoint_optimizer: Literal["full", "bf16", "param_groups_only", "final_weights_only"] = (
        "full"
    )
    checkpoint_every_epochs: int | None = None

    def __post_init__(self):
        if self.lr_schedule not in ("constant", "cosine"):
            raise ValueError(f"Unknown learning-rate schedule: {self.lr_schedule!r}")
        if type(self.warmup_epochs) is not int or self.warmup_epochs < 0:
            raise ValueError(
                f"training.warmup_epochs must be a non-negative integer, got {self.warmup_epochs!r}"
            )
        if self.lr_schedule == "cosine":
            _validate_cosine_schedule(self)
        if self.loss not in (
            "mse",
            "l1",
            "structural_v1",
            "structural_v2",
            "structural_v3",
            "structural_v4",
            "structural_v5",
            "structural_v6",
            "structural_v7",
            "selective_refiner_v1",
            "selective_refiner_v2",
            "selective_refiner_v3",
            "selective_refiner_v4",
            "selective_refiner_v5",
            "selective_refiner_v6",
            "selective_refiner_v7",
        ):
            raise ValueError(f"Unknown training loss: {self.loss!r}")
        if self.seed is not None and (type(self.seed) is not int or self.seed < 0):
            raise ValueError(
                f"training.seed must be a non-negative integer or None, got {self.seed!r}"
            )
        if self.init_weights is not None and (
            not isinstance(self.init_weights, str) or not self.init_weights.strip()
        ):
            raise ValueError("training.init_weights must be a non-empty path string or None")
        if self.tail_init_weights is not None and (
            not isinstance(self.tail_init_weights, str) or not self.tail_init_weights.strip()
        ):
            raise ValueError("training.tail_init_weights must be a non-empty path string or None")
        if self.amp not in ("auto", "bf16", "fp16", "off"):
            raise ValueError(f"Unknown training.amp mode: {self.amp!r}")
        if self.max_grad_norm is not None and (
            isinstance(self.max_grad_norm, bool)
            or not isinstance(self.max_grad_norm, (int, float))
            or not math.isfinite(self.max_grad_norm)
            or self.max_grad_norm <= 0
        ):
            raise ValueError(
                "training.max_grad_norm must be a finite positive number or None, "
                f"got {self.max_grad_norm!r}"
            )
        self._validate_unified_options()

    def _validate_unified_options(self) -> None:
        if self.checkpoint_optimizer not in (
            "full",
            "bf16",
            "param_groups_only",
            "final_weights_only",
        ):
            raise ValueError(
                f"Unknown training.checkpoint_optimizer mode: {self.checkpoint_optimizer!r}"
            )
        if self.checkpoint_every_epochs is not None and (
            type(self.checkpoint_every_epochs) is not int or self.checkpoint_every_epochs < 1
        ):
            raise ValueError(
                "training.checkpoint_every_epochs must be an integer >= 1 or None, "
                f"got {self.checkpoint_every_epochs!r}"
            )
        if self.stem_lr_mult is not None and (
            isinstance(self.stem_lr_mult, bool)
            or not isinstance(self.stem_lr_mult, (int, float))
            or not math.isfinite(self.stem_lr_mult)
            or not 0.0 < self.stem_lr_mult <= 2.0
        ):
            raise ValueError(
                "training.stem_lr_mult must be a finite float in (0, 2.0] or None, "
                f"got {self.stem_lr_mult!r}"
            )
        if isinstance(self.stroke_sampling, dict):
            self.stroke_sampling = StrokeSampling(**self.stroke_sampling)
        if self.stroke_sampling is not None and not isinstance(
            self.stroke_sampling, StrokeSampling
        ):
            raise ValueError("Invalid stroke_sampling")
        for key in (
            "preservation_weight",
            "preservation_ring_mult",
            "stroke_loss_weight",
            "stroke_protect_weight",
        ):
            value = getattr(self, key)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"training.{key} must be finite and non-negative")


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
        "near_pixelart_v3",
        "near_pixelart_v4",
        "pseudo_pixelart_v1",
        "pseudo_pixelart_v2",
        "pass2_palette_v1",
        "pass2_palette_v2",
        "pass2_palette_v3",
        "unified_art_v1",
        "unified_art_v2",
        "unified_art_v3",
        "unified_art_v4",
        "unified_art_v5",
        "unified_art_v6",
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
            "near_pixelart_v3",
            "near_pixelart_v4",
            "pseudo_pixelart_v1",
            "pseudo_pixelart_v2",
            "pass2_palette_v1",
            "pass2_palette_v2",
            "pass2_palette_v3",
            "unified_art_v1",
            "unified_art_v2",
            "unified_art_v3",
            "unified_art_v4",
            "unified_art_v5",
            "unified_art_v6",
        ):
            raise ValueError(f"Unknown degradation profile: {self.profile!r}")


PRESERVATION_ARMS = {"control": 1.0, "strong": 2.0, "soft": 0.3}


@dataclass
class Config:
    dataset: DatasetConfig
    dataloader: DataLoaderConfig
    model: ModelConfig
    training: TrainingConfig
    degradation: DegradationConfig = field(default_factory=DegradationConfig)

    def __post_init__(self) -> None:
        if self.training.stroke_arm in PROTECTED_ARMS and self.training.stroke_sampling is None:
            raise ValueError("Protected trials require stroke_sampling")
        if self.training.stroke_protect_weight and self.training.stroke_arm not in PROTECTED_ARMS:
            raise ValueError("stroke_protect_weight requires a protected or balanced arm")
        if self.training.stroke_loss_weight > 0.0 and self.training.stroke_arm is None:
            raise ValueError("training.stroke_loss_weight requires training.stroke_arm")
        # Stage 8.7 fixes the arm before any CLI overrides. Keep the legacy
        # selector and all trials with additional stroke losses at 0.15.
        data_only_gaps = (
            self.training.stroke_arm == "gaps"
            and self.training.stroke_loss_weight == 0.0
            and self.training.stroke_protect_weight == 0.0
            and self.training.preservation_weight == 0.20
        )
        if self.training.stroke_arm is not None and (
            self.training.stroke_arm not in ("select", *STROKE_ARMS)
            or (self.training.preservation_weight != 0.15 and not data_only_gaps)
            or self.training.preservation_ring_mult != 2.0
            or self.training.seed is None
            or self.training.seed < 0
            or self.dataset.source_format != "pixelart"
            or not self.degradation.enabled
            or self.degradation.profile != "unified_art_v2"
        ):
            raise ValueError("Stroke trials require the indexed Stage 8.5 strong recipe and a seed")
        if self.training.preservation_weight and (
            self.model.name != "unified_palette_cnn"
            or self.model.head_type != "rgb"
            or self.training.loss != "structural_v7"
        ):
            raise ValueError(
                "preservation_weight requires unified_palette_cnn with RGB and structural_v7"
            )

    def with_stroke_arm(self, arm: str) -> "Config":
        if self.training.stroke_arm != "select" or arm not in STROKE_ARMS:
            raise ValueError("Use the Stage 8.6 recipe and a known stroke arm")
        return replace(
            self,
            training=replace(
                self.training,
                stroke_arm=arm,
                stroke_loss_weight=0.0 if arm == "control" else self.training.stroke_loss_weight,
                save_dir=f"{self.training.save_dir}_{arm}",
            ),
        )

    def with_stroke_loss_weight(self, weight: float) -> "Config":
        training = replace(self.training, stroke_loss_weight=weight)
        return Config(
            dataset=self.dataset,
            dataloader=self.dataloader,
            model=self.model,
            training=training,
            degradation=self.degradation,
        )

    def with_stroke_protect_weight(self, weight: float) -> "Config":
        return replace(self, training=replace(self.training, stroke_protect_weight=weight))

    def with_save_dir(self, save_dir: str) -> "Config":
        if not isinstance(save_dir, str) or not save_dir.strip():
            raise ValueError("training.save_dir must be a non-empty path string")
        return replace(self, training=replace(self.training, save_dir=save_dir))

    def with_preservation_arm(self, arm: str) -> "Config":
        """Derive each independent trial from the same recipe, including for non-CLI runners."""
        if (
            self.training.stroke_arm is not None
            or arm not in PRESERVATION_ARMS
            or not self.training.preservation_weight
        ):
            raise ValueError("Select a known arm and a positive training.preservation_weight")
        output = Path(self.training.save_dir)
        training = replace(
            self.training,
            preservation_weight=0.0 if arm == "control" else self.training.preservation_weight,
            preservation_ring_mult=PRESERVATION_ARMS[arm],
            save_dir=str(output.with_name(f"{output.name}_{arm}")),
        )
        return replace(self, training=training)


def load_config(path: str) -> Config:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)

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
