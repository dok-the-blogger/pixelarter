import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..config import Config, DataLoaderConfig, TrainingConfig
from ..data.dataset import PixelartDataset
from ..inference.checkpoint import load_checkpoint
from ..models.factory import build_model, canonical_model_name
from .structural_loss import (
    CraftFlatCoherentLoss,
    CraftStructuralPixelartLoss,
    HybridStructuralPixelartLoss,
    PaletteRefinerLoss,
    StructuralPixelartLoss,
)

LATEST_CHECKPOINT = "latest_model.pth"
TRAINING_METRICS_FILE = "training_metrics.json"
SELF_REFINE_EVERY_N_STEPS = 4
SELF_REFINE_IDEMPOTENCY_WEIGHT = 0.15


def cosine_lr(training: TrainingConfig, epoch: int) -> float:
    """Rate used for updates in this one-based epoch, with optional linear warmup."""
    warmup = getattr(training, "warmup_epochs", 0)
    if warmup > 0 and epoch <= warmup:
        alpha = epoch / (warmup + 1)
        return training.min_lr + alpha * (training.lr - training.min_lr)
    start, end = training.lr_decay_start_epoch, training.lr_decay_end_epoch
    if epoch <= start:
        return training.lr
    if epoch >= end:
        return training.min_lr
    fraction = (epoch - start) / (end - start)
    return training.min_lr + 0.5 * (training.lr - training.min_lr) * (
        1 + math.cos(math.pi * fraction)
    )


def _seed_rng(seed: int, device: torch.device) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def _synchronize_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _configure_cuda_backends(device: torch.device) -> None:
    if device.type == "cuda" and not torch.are_deterministic_algorithms_enabled():
        torch.backends.cudnn.benchmark = True


def _resolve_amp_dtype(
    training: TrainingConfig,
    device: torch.device,
    *,
    legacy_resume_without_amp: bool = False,
) -> torch.dtype | None:
    amp_mode = getattr(training, "amp", "auto")
    if device.type != "cuda" or amp_mode == "off":
        return None
    if amp_mode == "auto":
        if legacy_resume_without_amp:
            return None
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else None
    if amp_mode == "bf16":
        return torch.bfloat16
    if amp_mode == "fp16":
        return torch.float16
    raise ValueError(f"Unknown training.amp mode: {amp_mode!r}")


def _build_dataloader(
    dataset: PixelartDataset,
    dataloader_cfg: DataLoaderConfig,
    device: torch.device,
) -> tuple[DataLoader, bool]:
    use_workers = dataloader_cfg.num_workers > 0
    pin_memory = bool(getattr(dataloader_cfg, "pin_memory", True) and device.type == "cuda")
    persistent = bool(getattr(dataloader_cfg, "persistent_workers", True) and use_workers)
    prefetch = getattr(dataloader_cfg, "prefetch_factor", 4) if use_workers else None
    loader = DataLoader(
        dataset,
        batch_size=dataloader_cfg.batch_size,
        shuffle=dataloader_cfg.shuffle,
        num_workers=dataloader_cfg.num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
        prefetch_factor=prefetch,
    )
    return loader, pin_memory


def _is_transient_lock_error(exc: OSError) -> bool:
    return isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in {5, 32}


def _replace_with_retry(
    src: Path,
    dst: Path,
    *,
    retries: int = 5,
    base_delay: float = 0.05,
) -> None:
    """Atomically replace dst with src, retrying brief Windows file-lock contentions."""
    for attempt in range(retries + 1):
        try:
            src.replace(dst)
            return
        except OSError as exc:
            if attempt >= retries or not _is_transient_lock_error(exc):
                raise
            time.sleep(base_delay * (2**attempt))


def _write_json_atomic(path: Path, payload: dict) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    with TemporaryDirectory(dir=path.parent, ignore_cleanup_errors=True) as staging_dir:
        staged_path = Path(staging_dir) / path.name
        staged_path.write_text(text, encoding="utf-8")
        _replace_with_retry(staged_path, path)


def _save_checkpoint(
    checkpoint_path: Path,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    avg_loss: float,
    run_config: dict,
    device: torch.device,
    timing: dict | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> None:
    rng_state = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if device.type == "cuda":
        rng_state["cuda"] = torch.cuda.get_rng_state(device)
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": avg_loss,
        "last_lr": optimizer.param_groups[0]["lr"],
        "config": run_config,
        "rng_state": rng_state,
    }
    if scaler is not None and scaler.is_enabled():
        checkpoint["scaler_state_dict"] = scaler.state_dict()
    if timing is not None:
        checkpoint["timing"] = timing
    with TemporaryDirectory(dir=checkpoint_path.parent, ignore_cleanup_errors=True) as staging_dir:
        staged_path = Path(staging_dir) / checkpoint_path.name
        torch.save(checkpoint, staged_path)
        _replace_with_retry(staged_path, checkpoint_path)
    if timing is not None:
        _write_json_atomic(checkpoint_path.parent / TRAINING_METRICS_FILE, timing)


def _extract_saved_sections(saved_config: object, config: Config) -> tuple[str, str, dict]:
    model_config = config.model
    if isinstance(saved_config, Config):
        return saved_config.model.head_type, saved_config.model.name, vars(saved_config.training)
    if isinstance(saved_config, dict):
        saved_model = saved_config.get("model", {})
        return (
            saved_model.get("head_type", model_config.head_type),
            saved_model.get("name", model_config.name),
            saved_config.get("training", {}),
        )
    return model_config.head_type, model_config.name, {}


def _validate_resume_schedule(
    saved_training: dict, training: TrainingConfig, next_epoch_1b: int
) -> None:
    if saved_training.get("lr_schedule", "constant") == "cosine":
        keys = ("lr_schedule", "lr", "min_lr", "lr_decay_start_epoch", "lr_decay_end_epoch")
        if any(saved_training.get(key) != getattr(training, key) for key in keys) or (
            saved_training.get("warmup_epochs", 0) != getattr(training, "warmup_epochs", 0)
        ):
            raise ValueError("Cannot change a running cosine schedule on resume")
    elif training.lr_schedule == "cosine" and next_epoch_1b > training.lr_decay_start_epoch:
        raise ValueError("Cannot start cosine decay retroactively from a constant-rate checkpoint")


def _restore_rng_state(checkpoint: dict, device: torch.device) -> None:
    if "rng_state" not in checkpoint:
        return
    rng = checkpoint["rng_state"]
    random.setstate(rng["python"])
    torch.set_rng_state(rng["torch"])
    if device.type == "cuda" and "cuda" in rng:
        torch.cuda.set_rng_state(rng["cuda"], device)


def _extract_model_state(checkpoint: dict, path: str | Path) -> dict[str, torch.Tensor]:
    state = checkpoint.get("model_state_dict")
    if isinstance(state, dict) and state:
        return state
    if checkpoint and all(
        isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in checkpoint.items()
    ):
        return checkpoint
    raise ValueError(f"Checkpoint {path} does not contain a valid model_state_dict")


def _apply_init_weights(model: nn.Module, init_path: str | Path) -> None:
    """Warm-start model weights from a base checkpoint (freezing base if model supports adapters)."""
    checkpoint = load_checkpoint(init_path)
    state = _extract_model_state(checkpoint, init_path)
    load_base = getattr(model, "load_base_state_dict", None)
    if callable(load_base):
        load_base(state, freeze=True)
    else:
        model.load_state_dict(state, strict=True)


def _restore_training_state(
    path: str | Path,
    model: nn.Module,
    config: Config,
    optimizer: torch.optim.Adam,
    device: torch.device,
    *,
    prior_timing_out: dict | None = None,
    saved_training_out: dict | None = None,
    scaler_state_out: dict | None = None,
) -> int:
    """Restore the last completed epoch and return the next zero-based epoch."""
    checkpoint = load_checkpoint(path)
    missing = {"epoch", "model_state_dict", "optimizer_state_dict"} - checkpoint.keys()
    if missing:
        raise ValueError(f"Cannot resume {path}: missing {', '.join(sorted(missing))}")
    epoch = checkpoint["epoch"]
    if type(epoch) is not int or epoch < 0:
        raise ValueError(f"Cannot resume {path}: invalid completed epoch {epoch!r}")

    saved_head, saved_name, saved_training = _extract_saved_sections(
        checkpoint.get("config", {}), config
    )
    if saved_head != config.model.head_type:
        raise ValueError(f"Cannot resume {path}: model head_type differs from the checkpoint")
    if canonical_model_name(saved_name) != canonical_model_name(config.model.name):
        raise ValueError(f"Cannot resume {path}: model name differs from the checkpoint")
    _validate_resume_schedule(saved_training, config.training, epoch + 1)

    model.load_state_dict(checkpoint["model_state_dict"])
    if hasattr(model, "freeze_base") and any(
        len(g.get("params", [])) < sum(1 for _ in model.parameters())
        for g in checkpoint["optimizer_state_dict"].get("param_groups", [])
    ):
        model.freeze_base()
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if prior_timing_out is not None and isinstance(checkpoint.get("timing"), dict):
        prior_timing_out.update(checkpoint["timing"])
    if saved_training_out is not None and isinstance(saved_training, dict):
        saved_training_out.update(saved_training)
    if scaler_state_out is not None and isinstance(checkpoint.get("scaler_state_dict"), dict):
        scaler_state_out.update(checkpoint["scaler_state_dict"])
    _restore_rng_state(checkpoint, device)
    return epoch + 1


def _build_criterion(
    config: Config, device: torch.device
) -> tuple[nn.Module, StructuralPixelartLoss | None]:
    if config.model.head_type != "rgb":
        return nn.CrossEntropyLoss(), None
    if config.training.loss == "structural_v1":
        structural = StructuralPixelartLoss().to(device)
        return structural, structural
    if config.training.loss == "structural_v2":
        structural = HybridStructuralPixelartLoss().to(device)
        return structural, structural
    if config.training.loss == "structural_v3":
        structural = CraftStructuralPixelartLoss().to(device)
        return structural, structural
    if config.training.loss == "structural_v4":
        structural = CraftFlatCoherentLoss().to(device)
        return structural, structural
    if config.training.loss == "structural_v5":
        structural = PaletteRefinerLoss().to(device)
        return structural, structural
    if config.training.loss == "l1":
        return nn.L1Loss(), None
    return nn.MSELoss(), None


def _backward_and_step(
    loss: torch.Tensor,
    model_or_params: nn.Module | list[nn.Parameter],
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    *,
    max_grad_norm: float | None = 1.0,
) -> None:
    trainable_params = (
        [p for p in model_or_params.parameters() if p.requires_grad]
        if isinstance(model_or_params, nn.Module)
        else model_or_params
    )
    if scaler is not None and scaler.is_enabled():
        scaler.scale(loss).backward()
        if max_grad_norm is not None:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        return
    loss.backward()
    if max_grad_norm is not None:
        grad_norm = nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
        if not torch.isfinite(grad_norm):
            optimizer.zero_grad(set_to_none=True)
            return
    optimizer.step()


def _sample_batch_polish_strength(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    h_start: int,
    w_start: int,
    th: int,
    tw: int,
) -> torch.Tensor:
    """Use s=1.0 on degraded samples and U[0, 1] on clean samples to anchor slider identity."""
    center_in = inputs[:, :, h_start : h_start + th, w_start : w_start + tw]
    is_clean = (center_in == targets).all(dim=(1, 2, 3))
    s = torch.ones((inputs.shape[0], 1, 1, 1), device=inputs.device, dtype=torch.float32)
    if is_clean.any():
        rand_s = torch.rand((int(is_clean.sum().item()), 1, 1, 1), device=inputs.device)
        s[is_clean] = rand_s
    return s


def _build_second_pass_input(
    model: nn.Module,
    inputs: torch.Tensor,
    *,
    use_amp: bool,
    amp_dtype: torch.dtype | None,
) -> torch.Tensor:
    """Run detached Pass 1 at s=1.0, quantize to 8-bit RGB, and reflect outer context rim."""
    with torch.no_grad():
        with torch.amp.autocast(device_type=inputs.device.type, dtype=amp_dtype, enabled=use_amp):
            pass1 = model(inputs, polish_strength=1.0)
        pass1_q = (pass1.float().clamp(0.0, 1.0) * 255.0).round().div_(255.0)
        _, _, h, w = pass1_q.shape
        rim = min(8, (min(h, w) - 1) // 4)
        if rim > 0 and min(h, w) > 2 * rim + 2:
            core = pass1_q[:, :, rim : h - rim, rim : w - rim]
            pass1_q = F.pad(core, (rim, rim, rim, rim), mode="reflect")
    return pass1_q


def _settled_idempotency_penalty(
    cropped_pass2: torch.Tensor,
    cropped_pass1_q: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Anchor Pass 2 to Pass 1 on pixels where Pass 1 already landed within 1.5/255 of target."""
    settled = ((cropped_pass1_q - targets).abs().amax(dim=1, keepdim=True) < (1.5 / 255.0)).to(
        dtype=cropped_pass2.dtype
    )
    return (
        SELF_REFINE_IDEMPOTENCY_WEIGHT * (settled * (cropped_pass2 - cropped_pass1_q).abs()).mean()
    )


def _run_epoch(
    model: nn.Module,
    trainable_params: list[nn.Parameter],
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    structural_criterion: StructuralPixelartLoss | None,
    device: torch.device,
    epoch_desc: str,
    log_every_n_steps: int,
    *,
    amp_dtype: torch.dtype | None = None,
    scaler: torch.amp.GradScaler | None = None,
    non_blocking: bool = False,
    max_grad_norm: float | None = 1.0,
) -> tuple[float, dict[str, float] | None]:
    model.train()
    total_loss = 0.0
    comp_sums: dict[str, float] = {}
    use_amp = amp_dtype is not None
    uses_polish = bool(getattr(model, "supports_polish_strength", False))
    uses_self_refine = uses_polish and isinstance(structural_criterion, CraftFlatCoherentLoss)
    progress_bar = tqdm(dataloader, desc=epoch_desc)
    for i, (inputs, targets) in enumerate(progress_bar):
        inputs = inputs.to(device, non_blocking=non_blocking)
        targets = targets.to(device, non_blocking=non_blocking)
        _, _, in_h, in_w = inputs.shape
        th, tw = targets.shape[-2:]
        in_hs = (in_h - th) // 2
        in_ws = (in_w - tw) // 2

        do_second_pass = uses_self_refine and (
            (i + 1) % SELF_REFINE_EVERY_N_STEPS == 0 or (len(dataloader) == 1 and i == 0)
        )
        active_inputs = (
            _build_second_pass_input(model, inputs, use_amp=use_amp, amp_dtype=amp_dtype)
            if (uses_self_refine and (i + 1) % SELF_REFINE_EVERY_N_STEPS == 0)
            else inputs
        )

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            if uses_polish:
                s_batch = _sample_batch_polish_strength(
                    active_inputs, targets, in_hs, in_ws, th, tw
                )
                outputs = model(active_inputs, polish_strength=s_batch)
            else:
                outputs = model(active_inputs)

        _, _, h, w = outputs.shape
        h_start = (h - th) // 2
        w_start = (w - tw) // 2
        cropped = outputs[:, :, h_start : h_start + th, w_start : w_start + tw].float()

        if structural_criterion is not None:
            loss, batch_comps = structural_criterion.forward_with_components(cropped, targets)
            if do_second_pass and active_inputs is not inputs:
                crop1_q = active_inputs[:, :, in_hs : in_hs + th, in_ws : in_ws + tw].float()
                loss = loss + _settled_idempotency_penalty(cropped, crop1_q, targets)
            for k, v in batch_comps.items():
                comp_sums[k] = comp_sums.get(k, 0.0) + v
        else:
            loss = criterion(cropped, targets)
        _backward_and_step(loss, trainable_params, optimizer, scaler, max_grad_norm=max_grad_norm)

        total_loss += loss.item()
        if (i + 1) % log_every_n_steps == 0:
            progress_bar.set_postfix({"loss": loss.item()})

    steps = len(dataloader)
    avg_loss = float(total_loss / steps)
    avg_comps = {k: float(v / steps) for k, v in comp_sums.items()} if comp_sums else None
    return avg_loss, avg_comps


def _extract_prior_history(prior_timing: dict, start_epoch: int) -> list[dict]:
    raw_history = prior_timing.get("epoch_history")
    if not isinstance(raw_history, list):
        return []
    return [
        dict(item)
        for item in raw_history
        if isinstance(item, dict) and int(item.get("epoch", 0)) <= start_epoch
    ]


def _build_timing_summary(
    *,
    config: Config,
    device: torch.device,
    gpu_name: str | None,
    amp_dtype: torch.dtype | None,
    start_epoch: int,
    epochs_completed: int,
    samples_per_epoch: int,
    steps_per_epoch: int,
    epoch_seconds: float,
    session_train_seconds: float,
    cumulative_train_seconds: float,
    current_lr: float,
    avg_loss: float,
    avg_components: dict[str, float] | None,
    epoch_history: list[dict],
) -> dict:
    epochs_ran = epochs_completed - start_epoch
    denom = max(session_train_seconds, 1e-9)
    samples_per_sec = float((epochs_ran * samples_per_epoch) / denom)
    steps_per_sec = float((epochs_ran * steps_per_epoch) / denom)
    peak_cuda_mib = (
        round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 2)
        if device.type == "cuda"
        else None
    )
    entry: dict = {
        "epoch": epochs_completed,
        "lr": current_lr,
        "loss": avg_loss,
        "epoch_seconds": round(epoch_seconds, 4),
    }
    if avg_components is not None:
        entry["loss_components"] = {k: round(v, 6) for k, v in avg_components.items()}
    epoch_history.append(entry)
    avg_epoch_sec = float(cumulative_train_seconds / max(1, len(epoch_history)))

    return {
        "epochs_completed": epochs_completed,
        "epochs_target": int(config.training.epochs),
        "resumed_from_epoch": int(start_epoch),
        "epochs_ran_this_session": int(epochs_ran),
        "samples_per_epoch": int(samples_per_epoch),
        "steps_per_epoch": int(steps_per_epoch),
        "batch_size": int(config.dataloader.batch_size),
        "last_epoch_seconds": round(epoch_seconds, 4),
        "session_train_seconds": round(session_train_seconds, 4),
        "cumulative_train_seconds": round(cumulative_train_seconds, 4),
        "avg_epoch_seconds": round(avg_epoch_sec, 4),
        "samples_per_second": round(samples_per_sec, 2),
        "steps_per_second": round(steps_per_sec, 2),
        "peak_cuda_memory_mib": peak_cuda_mib,
        "device": str(device),
        "gpu_name": gpu_name,
        "amp_dtype": str(amp_dtype).removeprefix("torch.") if amp_dtype is not None else "float32",
        "loss_function": str(config.training.loss),
        "last_loss": avg_loss,
        "last_loss_components": avg_components,
        "epoch_history": epoch_history,
    }


def _prepare_resume(
    resume_from: str | Path | None,
    checkpoint_path: Path,
    model: nn.Module,
    config: Config,
    optimizer: torch.optim.Adam,
    device: torch.device,
) -> tuple[int | None, dict, dict, dict]:
    prior_timing: dict = {}
    saved_training: dict = {}
    scaler_state: dict = {}
    if resume_from is None:
        return 0, prior_timing, saved_training, scaler_state
    start_epoch = _restore_training_state(
        resume_from,
        model,
        config,
        optimizer,
        device,
        prior_timing_out=prior_timing,
        saved_training_out=saved_training,
        scaler_state_out=scaler_state,
    )
    if start_epoch >= config.training.epochs:
        print(
            f"Checkpoint has completed {start_epoch} epoch(s), "
            f"target is {config.training.epochs}. Nothing to train."
        )
        return None, prior_timing, saved_training, scaler_state
    if checkpoint_path.exists() and not checkpoint_path.samefile(resume_from):
        raise ValueError(
            f"{checkpoint_path} already contains a different checkpoint. "
            "Use --resume without a path to continue that run, or choose another training.save_dir."
        )
    print(f"Resuming from {resume_from} at epoch {start_epoch + 1}/{config.training.epochs}")
    return start_epoch, prior_timing, saved_training, scaler_state


def _init_amp(
    config: Config,
    device: torch.device,
    resume_from: str | Path | None,
    saved_training: dict,
    scaler_state: dict,
) -> tuple[torch.dtype | None, torch.amp.GradScaler | None]:
    legacy_without_amp = resume_from is not None and (
        "amp" not in saved_training or saved_training.get("amp") == "off"
    )
    amp_dtype = _resolve_amp_dtype(
        config.training,
        device,
        legacy_resume_without_amp=legacy_without_amp,
    )
    scaler: torch.amp.GradScaler | None = None
    if amp_dtype == torch.float16:
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        if scaler_state:
            scaler.load_state_dict(scaler_state)
    return amp_dtype, scaler


def _finalize_run_config(
    config: Config,
    optimizer: torch.optim.Optimizer,
    amp_dtype: torch.dtype | None,
    resume_from: str | Path | None,
    resolved_init: str | Path | None,
) -> dict:
    run_config = asdict(config)
    if resolved_init is not None:
        run_config["training"]["init_weights"] = None
    if config.training.lr_schedule == "constant":
        run_config["training"]["lr"] = optimizer.param_groups[0]["lr"]
    if amp_dtype is None and config.training.amp == "auto" and resume_from is not None:
        run_config["training"]["amp"] = "off"
    return run_config


def _prepare_model_and_params(
    config: Config,
    device: torch.device,
    seed: int | None,
    resume_from: str | Path | None,
    resolved_init: str | Path | None,
) -> tuple[nn.Module, list[nn.Parameter]]:
    model = build_model(config.model)
    if resolved_init is not None:
        _apply_init_weights(model, resolved_init)
    elif hasattr(model, "freeze_base") and resume_from is not None:
        peek = load_checkpoint(resume_from)
        opt_groups = peek.get("optimizer_state_dict", {}).get("param_groups", [])
        if opt_groups and len(opt_groups[0].get("params", [])) < sum(1 for _ in model.parameters()):
            model.freeze_base()
        del peek
    model = model.to(device)
    if seed is not None:
        _seed_rng(seed, device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("Model has no trainable parameters (all requires_grad are False)")
    return model, trainable_params


def train_loop(
    config: Config,
    *,
    resume_from: str | Path | None = None,
    init_from: str | Path | None = None,
):
    resolved_init = (
        init_from if init_from is not None else getattr(config.training, "init_weights", None)
    )
    if resume_from is not None and resolved_init is not None:
        raise ValueError("Cannot specify both resume_from and init_from / training.init_weights")

    device = torch.device(config.training.device if torch.cuda.is_available() else "cpu")
    _configure_cuda_backends(device)
    seed = config.training.seed if resume_from is None else None
    if seed is not None:
        _seed_rng(seed, device)

    dataset = PixelartDataset(config.dataset, config.degradation)
    dataloader, pin_memory = _build_dataloader(dataset, config.dataloader, device)
    model, trainable_params = _prepare_model_and_params(
        config, device, seed, resume_from, resolved_init
    )

    optimizer = torch.optim.Adam(trainable_params, lr=config.training.lr)
    criterion, structural_criterion = _build_criterion(config, device)
    checkpoint_path = Path(config.training.save_dir) / LATEST_CHECKPOINT
    start_epoch, prior_timing, saved_training, scaler_state = _prepare_resume(
        resume_from, checkpoint_path, model, config, optimizer, device
    )
    if start_epoch is None:
        return

    amp_dtype, scaler = _init_amp(config, device, resume_from, saved_training, scaler_state)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    run_config = _finalize_run_config(config, optimizer, amp_dtype, resume_from, resolved_init)

    base_cumulative = float(prior_timing.get("cumulative_train_seconds", 0.0) or 0.0)
    epoch_history = _extract_prior_history(prior_timing, start_epoch)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    non_blocking = device.type == "cuda" and pin_memory
    max_grad_norm = getattr(config.training, "max_grad_norm", 1.0)
    session_seconds = 0.0

    print(f"Starting training on {device} (amp={amp_dtype or 'float32'})...")
    for epoch in range(start_epoch, config.training.epochs):
        _synchronize_if_cuda(device)
        epoch_t0 = time.perf_counter()
        if config.training.lr_schedule == "cosine":
            for group in optimizer.param_groups:
                group["lr"] = cosine_lr(config.training, epoch + 1)
        current_lr = float(optimizer.param_groups[0]["lr"])
        print(f"Epoch [{epoch + 1}/{config.training.epochs}] lr={current_lr:.12g}")

        avg_loss, avg_comps = _run_epoch(
            model,
            trainable_params,
            dataloader,
            optimizer,
            criterion,
            structural_criterion,
            device,
            f"Epoch {epoch + 1}/{config.training.epochs}",
            config.training.log_every_n_steps,
            amp_dtype=amp_dtype,
            scaler=scaler,
            non_blocking=non_blocking,
            max_grad_norm=max_grad_norm,
        )
        _synchronize_if_cuda(device)
        epoch_sec = max(0.0, time.perf_counter() - epoch_t0)
        session_seconds += epoch_sec
        cumulative_seconds = base_cumulative + session_seconds

        timing = _build_timing_summary(
            config=config,
            device=device,
            gpu_name=gpu_name,
            amp_dtype=amp_dtype,
            start_epoch=start_epoch,
            epochs_completed=epoch + 1,
            samples_per_epoch=len(dataset),
            steps_per_epoch=len(dataloader),
            epoch_seconds=epoch_sec,
            session_train_seconds=session_seconds,
            cumulative_train_seconds=cumulative_seconds,
            current_lr=current_lr,
            avg_loss=avg_loss,
            avg_components=avg_comps,
            epoch_history=epoch_history,
        )
        print(f"Epoch [{epoch + 1}/{config.training.epochs}] Average Loss: {avg_loss:.4f}")
        print(
            f"Epoch [{epoch + 1}/{config.training.epochs}] Timing: "
            f"{epoch_sec:.2f}s ({timing['samples_per_second']:.1f} samples/s, "
            f"cumulative={cumulative_seconds:.2f}s)"
        )
        _save_checkpoint(
            checkpoint_path,
            epoch,
            model,
            optimizer,
            avg_loss,
            run_config,
            device,
            timing=timing,
            scaler=scaler,
        )
    print(
        f"Training complete. Session: {session_seconds:.2f}s, Cumulative: {base_cumulative + session_seconds:.2f}s."
    )
