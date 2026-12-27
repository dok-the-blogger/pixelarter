import hashlib
import json
import math
import os
import random
import shutil
import signal
import struct
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..config import Config, DataLoaderConfig, TrainingConfig
from ..data.dataset import PixelartDataset, collate_selective_refiner_batch
from ..inference.checkpoint import load_checkpoint
from ..models.factory import build_model, canonical_model_name
from ..models.selective_refiner import SelectiveRefinerLoss
from .progress import report_progress
from .strokes import StrokeTrial
from .structural_loss import (
    CraftFlatCoherentLoss,
    CraftStructuralPixelartLoss,
    HybridStructuralPixelartLoss,
    PaletteRefinerLoss,
    StructuralPixelartLoss,
    UnifiedArtDitherLoss,
    UnifiedContourArtLoss,
    preservation_loss,
    preservation_map,
    stroke_edit_loss,
)
from .teacher_cache import (
    Pass1TeacherCache,
    is_pass1_teacher_checkpoint,
    load_pass1_teacher,
)

LATEST_CHECKPOINT = "latest_model.pth"
LATEST_RESUME_STATE = "latest_resume.pt"
TRAINING_METRICS_FILE = "training_metrics.json"
STOP_STATE_FILE = "stop_state.json"
STOP_SENTINEL_FILE = ".pixelarter-stop"
EPOCH_ACK_DIR_ENV = "PIXELARTER_EPOCH_ACK_DIR"
DOK_CONTROL_DIR_ENV = "DOK_JOB_CONTROL_DIR"
RESUME_SCHEMA_VERSION = 1
RECEIPT_SCHEMA_VERSION = 1
STOP_STATE_SCHEMA_VERSION = 1
LOCAL_GENERATIONS_RETENTION = 2
SELF_REFINE_EVERY_N_STEPS = 4
SELF_REFINE_IDEMPOTENCY_WEIGHT = 0.15
EXACT_SETTLED_PRESERVATION_WEIGHT = 0.25
TEACHER_REFRESH_EVERY_N_EPOCHS = 4
TEACHER_V5_REFRESH_EVERY_N_EPOCHS = 6
UNIFIED_STEM_AUX_WEIGHT = 0.15
UNIFIED_CONTOUR_AUX_WEIGHT = 0.02
SELECTIVE_STROKE_GAP_PROB = 0.35
SELECTIVE_V2_STROKE_GAP_PROB = 0.65
SELECTIVE_V2_STROKE_LONG_PROB = 0.65
SELECTIVE_V2_STROKE_GAP_LIMIT = 12
SELECTIVE_V2_GAP_ANCHOR_PROB = 0.40
SELECTIVE_V2_OPENING_ANCHOR_PROB = 0.15
SELECTIVE_V5_STROKE_GAP_PROB = 0.70
SELECTIVE_V5_ARC_GAP_PROB = 0.80
SELECTIVE_V5_ARC_GAP_LIMIT = 10
SELECTIVE_V5_GAP_ANCHOR_PROB = 0.52
SELECTIVE_V5_OPENING_ANCHOR_PROB = 0.18
SELECTIVE_V5_ARC_ANCHOR_SHARE = 0.50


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
    np.random.seed(seed & 0xFFFFFFFF)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def _seed_dataloader_worker(_worker_id: int) -> None:
    worker_seed = int(torch.initial_seed())
    random.seed(worker_seed)
    np.random.seed(worker_seed & 0xFFFFFFFF)


def _capture_rng_state(device: torch.device) -> dict:
    np_st = np.random.get_state()
    rng_state: dict = {
        "python": random.getstate(),
        "numpy": (
            torch.from_numpy(np_st[1].astype(np.int64)),
            int(np_st[2]),
            int(np_st[3]),
            float(np_st[4]),
        ),
        "torch": torch.get_rng_state(),
    }
    if device.type == "cuda":
        rng_state["cuda"] = torch.cuda.get_rng_state(device)
    return rng_state


def _restore_rng_state(checkpoint: dict, device: torch.device) -> None:
    if "rng_state" not in checkpoint or not isinstance(checkpoint["rng_state"], dict):
        return
    rng = checkpoint["rng_state"]
    random.setstate(rng["python"])
    np_st = rng.get("numpy")
    if np_st is not None:
        if len(np_st) == 5:
            np.random.set_state(
                (
                    str(np_st[0]),
                    np.asarray(np_st[1], dtype=np.uint32),
                    int(np_st[2]),
                    int(np_st[3]),
                    float(np_st[4]),
                )
            )
        else:
            keys_t, pos, has_gauss, cached_gaussian = np_st
            keys_u32 = (
                keys_t.detach().cpu().numpy().astype(np.uint32)
                if isinstance(keys_t, torch.Tensor)
                else np.asarray(keys_t, dtype=np.uint32)
            )
            np.random.set_state(
                ("MT19937", keys_u32, int(pos), int(has_gauss), float(cached_gaussian))
            )
    torch.set_rng_state(rng["torch"])
    if device.type == "cuda" and "cuda" in rng:
        torch.cuda.set_rng_state(rng["cuda"], device)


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
    *,
    has_refreshing_teacher: bool = False,
) -> tuple[DataLoader, bool]:
    use_workers = dataloader_cfg.num_workers > 0
    pin_memory = bool(getattr(dataloader_cfg, "pin_memory", True) and device.type == "cuda")
    persistent = bool(
        getattr(dataloader_cfg, "persistent_workers", True)
        and use_workers
        and not has_refreshing_teacher
    )
    prefetch = getattr(dataloader_cfg, "prefetch_factor", 4) if use_workers else None
    collate_fn = (
        collate_selective_refiner_batch
        if getattr(dataset, "_selective_refiner_mode", False)
        else None
    )
    loader = DataLoader(
        dataset,
        batch_size=dataloader_cfg.batch_size,
        shuffle=dataloader_cfg.shuffle,
        num_workers=dataloader_cfg.num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
        prefetch_factor=prefetch,
        collate_fn=collate_fn,
        worker_init_fn=_seed_dataloader_worker if use_workers else None,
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
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    with TemporaryDirectory(dir=path.parent, ignore_cleanup_errors=True) as staging_dir:
        staged_path = Path(staging_dir) / path.name
        staged_path.write_text(text, encoding="utf-8")
        _replace_with_retry(staged_path, path)


def _save_torch_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, ignore_cleanup_errors=True) as staging_dir:
        staged_path = Path(staging_dir) / path.name
        torch.save(payload, staged_path)
        _replace_with_retry(staged_path, path)


def _copy_file_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dst.parent, ignore_cleanup_errors=True) as staging_dir:
        staged_path = Path(staging_dir) / dst.name
        shutil.copyfile(src, staged_path)
        _replace_with_retry(staged_path, dst)


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def _compute_weights_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    """Compute a canonical, device-independent 64-hex SHA-256 over FP32 model tensors."""
    hasher = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        tensor = state_dict[key].detach().cpu()
        if tensor.is_floating_point():
            tensor = tensor.to(torch.float32)
        contig = tensor.contiguous()
        header = f"{key}|{contig.dtype}|{tuple(contig.shape)}|".encode()
        hasher.update(header)
        raw_bytes = (
            contig.reshape(-1).view(torch.uint8).numpy().tobytes() if contig.numel() > 0 else b""
        )
        hasher.update(struct.pack("<Q", len(raw_bytes)))
        hasher.update(raw_bytes)
    return hasher.hexdigest()


def _cpu_optimizer_state(optimizer: torch.optim.Optimizer) -> dict:
    raw = optimizer.state_dict()
    cpu_state = {}
    for k, entry in raw.get("state", {}).items():
        if isinstance(entry, dict):
            cpu_state[k] = {
                sk: (sv.detach().cpu().clone() if isinstance(sv, torch.Tensor) else sv)
                for sk, sv in entry.items()
            }
        else:
            cpu_state[k] = entry
    return {"state": cpu_state, "param_groups": raw.get("param_groups", [])}


def _format_optimizer_state(optimizer: torch.optim.Optimizer, mode: str) -> dict:
    raw = optimizer.state_dict()
    if mode == "param_groups_only":
        return {"state": {}, "param_groups": raw.get("param_groups", [])}
    if mode == "bf16":
        bf16_state = {}
        for k, entry in raw.get("state", {}).items():
            if isinstance(entry, dict):
                bf16_state[k] = {
                    sk: (
                        sv.detach().cpu().to(torch.bfloat16)
                        if isinstance(sv, torch.Tensor) and sv.is_floating_point() and sv.ndim > 0
                        else (sv.detach().cpu() if isinstance(sv, torch.Tensor) else sv)
                    )
                    for sk, sv in entry.items()
                }
            else:
                bf16_state[k] = entry
        return {"state": bf16_state, "param_groups": raw.get("param_groups", [])}
    return raw


def _prune_old_local_generations(generations_dir: Path, keep_from_epoch_1b: int) -> None:
    if keep_from_epoch_1b <= 1 or not generations_dir.is_dir():
        return
    for old_e in range(1, keep_from_epoch_1b):
        for suffix in ("_model.pth", "_resume.pt"):
            old_path = generations_dir / f"epoch_{old_e:04d}{suffix}"
            if old_path.exists():
                old_path.unlink(missing_ok=True)


def _save_final_weights_only_generation(
    *,
    checkpoint_path: Path,
    epoch: int,
    epochs_completed: int,
    total_target: int,
    is_final_epoch: bool,
    is_milestone: bool,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    avg_loss: float,
    run_config: dict,
    device: torch.device,
    timing: dict | None,
    scaler: torch.amp.GradScaler | None,
    teacher_cache: Pass1TeacherCache | None,
) -> dict:
    save_dir = checkpoint_path.parent
    generations_dir = save_dir / "generations"
    generations_dir.mkdir(parents=True, exist_ok=True)
    fp32_state = {
        k: (
            v.detach().cpu().to(torch.float32)
            if v.is_floating_point()
            else v.detach().cpu().clone()
        )
        for k, v in model.state_dict().items()
    }
    weights_sha256 = _compute_weights_sha256(fp32_state)
    model_payload: dict = {
        "epoch": epoch,
        "model_state_dict": fp32_state,
        "loss": avg_loss,
        "last_lr": optimizer.param_groups[0]["lr"],
        "config": run_config,
    }
    if timing is not None:
        model_payload["timing"] = timing

    gen_model_rel = f"generations/epoch_{epochs_completed:04d}_model.pth"
    gen_model_path = save_dir / gen_model_rel
    _save_torch_atomic(gen_model_path, model_payload)
    model_bytes = int(gen_model_path.stat().st_size)
    model_file_sha256 = _sha256_file(gen_model_path)
    _copy_file_atomic(gen_model_path, checkpoint_path)
    if is_milestone:
        milestone_path = save_dir / "milestones" / f"epoch_{epochs_completed:04d}_model.pth"
        _copy_file_atomic(gen_model_path, milestone_path)

    latest_resume_path = save_dir / LATEST_RESUME_STATE
    if not is_final_epoch:
        resume_payload: dict = {
            "schema_version": RESUME_SCHEMA_VERSION,
            "epoch": epoch,
            "epochs_completed": epochs_completed,
            "weights_sha256": weights_sha256,
            "optimizer_state_dict": _cpu_optimizer_state(optimizer),
            "loss": avg_loss,
            "last_lr": optimizer.param_groups[0]["lr"],
            "config": run_config,
            "rng_state": _capture_rng_state(device),
            "teacher_cache_state": (
                teacher_cache.export_state() if teacher_cache is not None else None
            ),
        }
        if scaler is not None and scaler.is_enabled():
            resume_payload["scaler_state_dict"] = scaler.state_dict()
        if timing is not None:
            resume_payload["timing"] = timing

        gen_resume_rel: str | None = f"generations/epoch_{epochs_completed:04d}_resume.pt"
        gen_resume_path = save_dir / gen_resume_rel
        _save_torch_atomic(gen_resume_path, resume_payload)
        resume_bytes = int(gen_resume_path.stat().st_size)
        resume_file_sha256: str | None = _sha256_file(gen_resume_path)
        _copy_file_atomic(gen_resume_path, latest_resume_path)
    else:
        if latest_resume_path.exists():
            latest_resume_path.unlink(missing_ok=True)
        gen_resume_rel = None
        resume_bytes = 0
        resume_file_sha256 = None

    receipt = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "epoch": epoch,
        "epochs_completed": epochs_completed,
        "epochs_target": total_target,
        "is_final_epoch": bool(is_final_epoch),
        "is_milestone": is_milestone,
        "model_file": gen_model_rel,
        "model_bytes": model_bytes,
        "model_file_sha256": model_file_sha256,
        "weights_sha256": weights_sha256,
        "resume_file": gen_resume_rel,
        "resume_bytes": resume_bytes,
        "resume_file_sha256": resume_file_sha256,
    }
    _write_json_atomic(generations_dir / f"epoch_{epochs_completed:04d}_receipt.json", receipt)
    _prune_old_local_generations(
        generations_dir, epochs_completed - LOCAL_GENERATIONS_RETENTION + 1
    )
    if timing is not None:
        _write_json_atomic(save_dir / TRAINING_METRICS_FILE, timing)
    return receipt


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
    *,
    checkpoint_optimizer: str = "full",
    is_final_epoch: bool = False,
    epochs_target: int | None = None,
    checkpoint_every_epochs: int | None = None,
    teacher_cache: Pass1TeacherCache | None = None,
) -> dict:
    save_dir = checkpoint_path.parent
    save_dir.mkdir(parents=True, exist_ok=True)
    stop_state_path = save_dir / STOP_STATE_FILE
    if stop_state_path.exists():
        stop_state_path.unlink(missing_ok=True)

    epochs_completed = epoch + 1
    total_target = int(epochs_target) if epochs_target is not None else epochs_completed
    is_milestone = bool(
        is_final_epoch
        or (checkpoint_every_epochs is not None and epochs_completed % checkpoint_every_epochs == 0)
    )

    if checkpoint_optimizer == "final_weights_only":
        return _save_final_weights_only_generation(
            checkpoint_path=checkpoint_path,
            epoch=epoch,
            epochs_completed=epochs_completed,
            total_target=total_target,
            is_final_epoch=is_final_epoch,
            is_milestone=is_milestone,
            model=model,
            optimizer=optimizer,
            avg_loss=avg_loss,
            run_config=run_config,
            device=device,
            timing=timing,
            scaler=scaler,
            teacher_cache=teacher_cache,
        )

    checkpoint: dict = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": _format_optimizer_state(optimizer, checkpoint_optimizer),
        "loss": avg_loss,
        "last_lr": optimizer.param_groups[0]["lr"],
        "config": run_config,
        "rng_state": _capture_rng_state(device),
    }
    if teacher_cache is not None:
        checkpoint["teacher_cache_state"] = teacher_cache.export_state()
    if scaler is not None and scaler.is_enabled():
        checkpoint["scaler_state_dict"] = scaler.state_dict()
    if timing is not None:
        checkpoint["timing"] = timing

    _save_torch_atomic(checkpoint_path, checkpoint)
    if is_milestone and checkpoint_every_epochs is not None:
        milestone_path = save_dir / "milestones" / f"epoch_{epochs_completed:04d}_model.pth"
        _copy_file_atomic(checkpoint_path, milestone_path)
    if timing is not None:
        _write_json_atomic(save_dir / TRAINING_METRICS_FILE, timing)
    return {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "epoch": epoch,
        "epochs_completed": epochs_completed,
        "epochs_target": total_target,
        "is_final_epoch": bool(is_final_epoch),
        "is_milestone": is_milestone,
        "model_file": checkpoint_path.name,
        "model_bytes": int(checkpoint_path.stat().st_size),
        "model_file_sha256": _sha256_file(checkpoint_path),
        "weights_sha256": _compute_weights_sha256(checkpoint["model_state_dict"]),
        "resume_file": None,
        "resume_bytes": 0,
        "resume_file_sha256": None,
    }


def _read_json_file_with_retry(path: Path, label: str) -> dict:
    data = None
    for attempt in range(3):
        try:
            raw = path.read_text(encoding="utf-8").strip()
            if not raw and attempt < 2:
                time.sleep(0.02)
                continue
            data = json.loads(raw)
            break
        except (OSError, json.JSONDecodeError) as exc:
            if attempt < 2:
                time.sleep(0.02)
                continue
            raise ValueError(f"Invalid {label} {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Invalid {label} {path}: expected JSON object")
    return data


def _read_external_stop_json(ack_dir: Path | None) -> str | None:
    if ack_dir is None:
        return None
    stop_path = ack_dir / "stop.json"
    if not stop_path.is_file():
        return None
    data = _read_json_file_with_retry(stop_path, "stop.json")
    if data.get("stop") is True:
        raw_reason = data.get("reason")
        if isinstance(raw_reason, str) and raw_reason.strip():
            return raw_reason.strip()[:64]
        return "external_stop"
    return None


def _detect_stop_reason(
    *,
    save_dir: Path,
    ack_dir: Path | None,
    sigterm_received: Callable[[], bool],
    max_train_seconds: float | None = None,
    elapsed_seconds: float = 0.0,
    estimated_next_epoch_seconds: float = 0.0,
) -> str | None:
    if sigterm_received():
        return "sigterm"
    ext_reason = _read_external_stop_json(ack_dir)
    if ext_reason is not None:
        return ext_reason
    if (save_dir / STOP_SENTINEL_FILE).exists() or (Path.cwd() / STOP_SENTINEL_FILE).exists():
        return "sentinel_file"
    if max_train_seconds is not None and (
        elapsed_seconds >= max_train_seconds
        or (
            estimated_next_epoch_seconds > 0.0
            and elapsed_seconds + estimated_next_epoch_seconds > max_train_seconds
        )
    ):
        return "max_train_seconds"
    return None


def _wait_for_epoch_ack(
    *,
    ack_dir: Path,
    save_dir: Path,
    epochs_completed: int,
    expected_model_sha256: str,
    sigterm_received: Callable[[], bool],
) -> None:
    legacy_ack_path = ack_dir / f"epoch_{epochs_completed:04d}.ack"
    dok_ack_path = ack_dir / f"ack_{epochs_completed:04d}.json"
    while True:
        if (
            _detect_stop_reason(
                save_dir=save_dir,
                ack_dir=ack_dir,
                sigterm_received=sigterm_received,
            )
            is not None
        ):
            return
        ack_path = legacy_ack_path if legacy_ack_path.is_file() else (
            dok_ack_path if dok_ack_path.is_file() else None
        )
        if ack_path is not None:
            data = _read_json_file_with_retry(ack_path, "epoch ack file")
            if (
                data.get("epochs_completed") != epochs_completed
                or data.get("model_file_sha256") != expected_model_sha256
            ):
                raise ValueError(
                    f"Epoch ack mismatch in {ack_path}: expected epochs_completed={epochs_completed} "
                    f"and model_file_sha256={expected_model_sha256}, got {data!r}"
                )
            return
        time.sleep(0.05)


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
    if saved_training.get("stroke_arm") != training.stroke_arm:
        raise ValueError("Cannot change stroke_arm on resume")
    sampling = training.stroke_sampling
    if saved_training.get("stroke_sampling") != (
        asdict(sampling) if sampling is not None else None
    ):
        raise ValueError("Cannot change stroke_sampling on resume")
    if saved_training.get("stroke_protect_weight", 0.0) != training.stroke_protect_weight:
        raise ValueError("Cannot change stroke_protect_weight on resume")
    if saved_training.get("stroke_loss_weight", 0.0) != training.stroke_loss_weight:
        raise ValueError("Cannot change stroke_loss_weight on resume. Use --init-weights instead.")
    if saved_training.get("preservation_weight", 0.0) != training.preservation_weight:
        raise ValueError("Cannot change preservation_weight on resume. Use --init-weights instead.")
    if training.preservation_weight and (
        saved_training.get("preservation_ring_mult", 1.0) != training.preservation_ring_mult
    ):
        raise ValueError(
            "Cannot change preservation_ring_mult on resume. Use --init-weights instead."
        )
    if saved_training.get("lr_schedule", "constant") == "cosine":
        keys = ("lr_schedule", "lr", "min_lr", "lr_decay_start_epoch", "lr_decay_end_epoch")
        if any(saved_training.get(key) != getattr(training, key) for key in keys) or (
            saved_training.get("warmup_epochs", 0) != getattr(training, "warmup_epochs", 0)
        ):
            raise ValueError("Cannot change a running cosine schedule on resume")
    elif training.lr_schedule == "cosine" and next_epoch_1b > training.lr_decay_start_epoch:
        raise ValueError("Cannot start cosine decay retroactively from a constant-rate checkpoint")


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


def _apply_tail_init_weights(model: nn.Module, tail_init_path: str | Path) -> None:
    """Warm-start tail weights on models supporting dual warm-start (UnifiedPaletteCNN)."""
    load_tail = getattr(model, "load_tail_weights", None)
    if not callable(load_tail):
        raise ValueError(f"Model {type(model).__name__} does not support --tail-init-weights")
    checkpoint = load_checkpoint(tail_init_path)
    state = _extract_model_state(checkpoint, tail_init_path)
    load_tail(state)


def _upgrade_bf16_optimizer_state(opt_state: dict) -> dict:
    raw_state = opt_state.get("state")
    if not isinstance(raw_state, dict):
        return opt_state
    upgraded = {
        k: (
            {
                sk: (
                    sv.to(torch.float32)
                    if isinstance(sv, torch.Tensor) and sv.dtype == torch.bfloat16
                    else sv
                )
                for sk, sv in entry.items()
            }
            if isinstance(entry, dict)
            else entry
        )
        for k, entry in raw_state.items()
    }
    return {"state": upgraded, "param_groups": opt_state.get("param_groups", [])}


def _discover_sidecar_resume_path(resume_path: Path) -> Path | None:
    if resume_path.name == LATEST_CHECKPOINT:
        candidate = resume_path.parent / LATEST_RESUME_STATE
        return candidate if candidate.is_file() else None
    if resume_path.name.endswith("_model.pth"):
        prefix = resume_path.name.removesuffix("_model.pth")
        candidate = resume_path.with_name(f"{prefix}_resume.pt")
        return candidate if candidate.is_file() else None
    return None


def _validate_and_load_resume_sidecar(
    sidecar_path: str | Path,
    *,
    checkpoint_path: str | Path,
    expected_epoch: int,
    model_state_dict: dict[str, torch.Tensor],
) -> dict:
    sidecar = load_checkpoint(sidecar_path)
    if sidecar.get("schema_version") != RESUME_SCHEMA_VERSION:
        raise ValueError(
            f"Cannot resume {checkpoint_path} with {sidecar_path}: unsupported "
            f"schema_version {sidecar.get('schema_version')!r}"
        )
    if sidecar.get("epoch") != expected_epoch or sidecar.get("epochs_completed") != (
        expected_epoch + 1
    ):
        raise ValueError(
            f"Cannot resume {checkpoint_path} with {sidecar_path}: epoch mismatch "
            f"(model epoch={expected_epoch}, resume epoch={sidecar.get('epoch')!r}, "
            f"epochs_completed={sidecar.get('epochs_completed')!r})"
        )
    saved_sha = sidecar.get("weights_sha256")
    if not isinstance(saved_sha, str) or len(saved_sha) != 64:
        raise ValueError(
            f"Cannot resume {checkpoint_path} with {sidecar_path}: missing valid weights_sha256"
        )
    actual_sha = _compute_weights_sha256(model_state_dict)
    if actual_sha != saved_sha:
        raise ValueError(
            f"Cannot resume {checkpoint_path} with {sidecar_path}: weights_sha256 mismatch "
            f"(model={actual_sha}, resume_state={saved_sha})"
        )
    opt_state = sidecar.get("optimizer_state_dict")
    if not isinstance(opt_state, dict) or not opt_state:
        raise ValueError(
            f"Cannot resume {checkpoint_path} with {sidecar_path}: missing optimizer_state_dict"
        )
    return sidecar


def _is_completed_final_weights_only(checkpoint: dict, epoch: int, config: Config) -> bool:
    model_state = checkpoint.get("model_state_dict")
    if not isinstance(model_state, dict) or not model_state:
        return False
    _, _, saved_training = _extract_saved_sections(checkpoint.get("config", {}), config)
    return (
        isinstance(saved_training, dict)
        and saved_training.get("checkpoint_optimizer") == "final_weights_only"
        and epoch + 1 >= config.training.epochs
    )


def _resolve_resume_state_source(
    checkpoint: dict,
    path: str | Path,
    resume_state_from: str | Path | None,
    config: Config,
) -> dict | None:
    missing_base = {"epoch", "model_state_dict"} - checkpoint.keys()
    if missing_base:
        raise ValueError(f"Cannot resume {path}: missing {', '.join(sorted(missing_base))}")
    epoch = checkpoint["epoch"]
    if type(epoch) is not int or epoch < 0:
        raise ValueError(f"Cannot resume {path}: invalid completed epoch {epoch!r}")
    model_state = checkpoint["model_state_dict"]
    if not isinstance(model_state, dict):
        raise ValueError(f"Cannot resume {path}: invalid model_state_dict")

    if resume_state_from is not None:
        return _validate_and_load_resume_sidecar(
            resume_state_from,
            checkpoint_path=path,
            expected_epoch=epoch,
            model_state_dict=model_state,
        )
    if "optimizer_state_dict" in checkpoint:
        return checkpoint

    sidecar_candidate = _discover_sidecar_resume_path(Path(path))
    if sidecar_candidate is not None:
        return _validate_and_load_resume_sidecar(
            sidecar_candidate,
            checkpoint_path=path,
            expected_epoch=epoch,
            model_state_dict=model_state,
        )
    if _is_completed_final_weights_only(checkpoint, epoch, config):
        return None
    raise ValueError(
        f"Cannot resume {path}: missing optimizer_state_dict "
        "(pass --resume-state <epoch_XXXX_resume.pt>)"
    )


def _copy_dict_if_present(value: object, target: dict | None) -> None:
    if target is not None and isinstance(value, dict):
        target.update(value)


def _restore_training_state(
    path: str | Path,
    model: nn.Module,
    config: Config,
    optimizer: torch.optim.Adam,
    device: torch.device,
    *,
    resume_state_from: str | Path | None = None,
    prior_timing_out: dict | None = None,
    saved_training_out: dict | None = None,
    scaler_state_out: dict | None = None,
    rng_state_out: dict | None = None,
    teacher_cache_state_out: dict | None = None,
) -> int:
    """Restore the last completed epoch and return the next zero-based epoch."""
    checkpoint = load_checkpoint(path)
    state_source = _resolve_resume_state_source(checkpoint, path, resume_state_from, config)
    epoch = checkpoint["epoch"]
    meta_source = state_source if state_source is not None else checkpoint

    saved_head, saved_name, saved_training = _extract_saved_sections(
        checkpoint.get("config", meta_source.get("config", {})), config
    )
    if saved_head != config.model.head_type:
        raise ValueError(f"Cannot resume {path}: model head_type differs from the checkpoint")
    if canonical_model_name(saved_name) != canonical_model_name(config.model.name):
        raise ValueError(f"Cannot resume {path}: model name differs from the checkpoint")
    _validate_resume_schedule(saved_training, config.training, epoch + 1)

    model.load_state_dict(checkpoint["model_state_dict"])
    timing_obj = (
        checkpoint.get("timing")
        if isinstance(checkpoint.get("timing"), dict)
        else meta_source.get("timing")
    )
    _copy_dict_if_present(timing_obj, prior_timing_out)
    _copy_dict_if_present(saved_training, saved_training_out)
    if state_source is None:
        return epoch + 1

    if hasattr(model, "freeze_base") and any(
        len(g.get("params", [])) < sum(1 for _ in model.parameters())
        for g in state_source["optimizer_state_dict"].get("param_groups", [])
    ):
        model.freeze_base()
    optimizer.load_state_dict(_upgrade_bf16_optimizer_state(state_source["optimizer_state_dict"]))
    _copy_dict_if_present(state_source.get("scaler_state_dict"), scaler_state_out)
    _copy_dict_if_present(state_source.get("rng_state"), rng_state_out)
    _copy_dict_if_present(state_source.get("teacher_cache_state"), teacher_cache_state_out)
    _restore_rng_state(state_source, device)
    return epoch + 1


_STRUCTURAL_LOSS_CLASSES: dict[str, type[StructuralPixelartLoss]] = {
    "structural_v1": StructuralPixelartLoss,
    "structural_v2": HybridStructuralPixelartLoss,
    "structural_v3": CraftStructuralPixelartLoss,
    "structural_v4": CraftFlatCoherentLoss,
    "structural_v5": PaletteRefinerLoss,
    "structural_v6": UnifiedContourArtLoss,
    "structural_v7": UnifiedArtDitherLoss,
}


def _build_criterion(
    config: Config, device: torch.device
) -> tuple[nn.Module, StructuralPixelartLoss | None]:
    if config.model.head_type != "rgb":
        return nn.CrossEntropyLoss(), None
    structural_cls = _STRUCTURAL_LOSS_CLASSES.get(config.training.loss)
    if structural_cls is not None:
        structural = structural_cls().to(device)
        return structural, structural
    if config.training.loss == "selective_refiner_v1":
        return SelectiveRefinerLoss().to(device), None
    if config.training.loss == "selective_refiner_v2":
        return SelectiveRefinerLoss.v2().to(device), None
    if config.training.loss == "selective_refiner_v3":
        return SelectiveRefinerLoss.v3().to(device), None
    if config.training.loss == "selective_refiner_v4":
        return SelectiveRefinerLoss.v4().to(device), None
    if config.training.loss == "selective_refiner_v5":
        return SelectiveRefinerLoss.v5().to(device), None
    if config.training.loss == "selective_refiner_v6":
        return SelectiveRefinerLoss.v6().to(device), None
    if config.training.loss == "selective_refiner_v7":
        return SelectiveRefinerLoss.v7().to(device), None
    return nn.L1Loss() if config.training.loss == "l1" else nn.MSELoss(), None


@dataclass
class _EpochGradients:
    norms: list[float | None] = field(default_factory=list)
    skipped_steps: list[int] = field(default_factory=list)

    def record(self, norm: float, skipped: bool) -> None:
        self.norms.append(norm if math.isfinite(norm) else None)
        if skipped:
            self.skipped_steps.append(len(self.norms))

    def summary(self, limit: float | None) -> dict:
        finite = [n for n in self.norms if n is not None]
        return {
            "steps": len(self.norms),
            "grad_norm_mean": math.fsum(finite) / len(finite) if finite else None,
            "grad_norm_max": max(finite, default=None),
            "nonfinite_grad_norms": len(self.norms) - len(finite),
            "clipped_steps": sum(n > limit for n in finite) if limit is not None else 0,
            "skipped_updates": len(self.skipped_steps),
        }


def _scaled_step_skipped(scaler: torch.amp.GradScaler, optimizer: torch.optim.Optimizer) -> bool:
    skipped = True

    def on_step(*_):
        nonlocal skipped
        skipped = False

    with optimizer.register_step_post_hook(on_step):
        scaler.step(optimizer)
    scaler.update()
    return skipped


def _backward_and_step(
    loss: torch.Tensor,
    model_or_params: nn.Module | list[nn.Parameter],
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    *,
    max_grad_norm: float | None = 1.0,
) -> tuple[float, bool]:
    """Return the unscaled, pre-clipping global L2 norm and whether the update was skipped."""
    trainable_params = (
        [p for p in model_or_params.parameters() if p.requires_grad]
        if isinstance(model_or_params, nn.Module)
        else model_or_params
    )
    if scaler is not None and not scaler.is_enabled():
        scaler = None
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
    else:
        loss.backward()

    if max_grad_norm is not None:
        norm = nn.utils.clip_grad_norm_(trainable_params, max_grad_norm).item()
    else:
        norms = [torch.linalg.vector_norm(p.grad) for p in trainable_params if p.grad is not None]
        norm = torch.linalg.vector_norm(torch.stack(norms)).item() if norms else 0.0

    if scaler is not None:
        return norm, _scaled_step_skipped(scaler, optimizer)
    if max_grad_norm is not None and not math.isfinite(norm):
        optimizer.zero_grad(set_to_none=True)
        return norm, True
    optimizer.step()
    return norm, False


def _sample_batch_polish_strength(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    h_start: int,
    w_start: int,
    th: int,
    tw: int,
    fixed_draws: bool = False,
) -> torch.Tensor:
    """Use s=1.0 on degraded samples and U[0, 1] on clean samples to anchor slider identity."""
    center_in = inputs[:, :, h_start : h_start + th, w_start : w_start + tw]
    is_clean = (center_in == targets).all(dim=(1, 2, 3))
    s = torch.ones((inputs.shape[0], 1, 1, 1), device=inputs.device, dtype=torch.float32)
    if fixed_draws:
        return torch.where(is_clean[:, None, None, None], torch.rand_like(s), s)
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
    palettes: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run detached Pass 1 at s=1.0, quantize to 8-bit RGB, and reflect outer context rim."""
    with torch.no_grad():
        with torch.amp.autocast(device_type=inputs.device.type, dtype=amp_dtype, enabled=use_amp):
            if palettes is not None:
                pass1 = model(inputs, polish_strength=1.0, palette=palettes)
            else:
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


def _exact_settled_penalty(
    cropped_pred: torch.Tensor,
    center_input: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Drive snap_gate -> 0 on pixels where the Pass-1 input already equals ground truth (<0.5 LSB)."""
    exact_settled = ((center_input - targets).abs().amax(dim=1, keepdim=True) < (0.5 / 255.0)).to(
        dtype=cropped_pred.dtype
    )
    return (
        EXACT_SETTLED_PRESERVATION_WEIGHT
        * (exact_settled * (cropped_pred - center_input).abs()).mean()
    )


def _forward_train_batch(
    model: nn.Module,
    active_inputs: torch.Tensor,
    targets: torch.Tensor,
    active_palettes: torch.Tensor | None,
    *,
    in_hs: int,
    in_ws: int,
    th: int,
    tw: int,
    uses_polish: bool,
    uses_unified_aux: bool,
    fixed_draws: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    if uses_unified_aux:
        s_batch = _sample_batch_polish_strength(
            active_inputs, targets, in_hs, in_ws, th, tw, fixed_draws
        )
        outputs, rgb_mid, barrier_map = model.forward_train_aux(
            active_inputs, polish_strength=s_batch, palette=active_palettes
        )
        return outputs, rgb_mid, barrier_map
    if uses_polish:
        s_batch = _sample_batch_polish_strength(active_inputs, targets, in_hs, in_ws, th, tw)
        if active_palettes is not None:
            return (
                model(active_inputs, polish_strength=s_batch, palette=active_palettes),
                None,
                None,
            )
        return model(active_inputs, polish_strength=s_batch), None, None
    return model(active_inputs), None, None


def _target_contour_mask(targets: torch.Tensor, threshold: float = 0.02) -> torch.Tensor:
    """Binary 4-neighbor contour boundary mask `[B, 1, H, W]` from clean RGB targets."""
    t = targets.detach().float()
    diff_max = torch.zeros_like(t[:, :1])
    if t.shape[-1] > 1:
        dx = (t[:, :, :, 1:] - t[:, :, :, :-1]).abs().mean(dim=1, keepdim=True)
        diff_max[:, :, :, :-1] = torch.maximum(diff_max[:, :, :, :-1], dx)
        diff_max[:, :, :, 1:] = torch.maximum(diff_max[:, :, :, 1:], dx)
    if t.shape[-2] > 1:
        dy = (t[:, :, 1:, :] - t[:, :, :-1, :]).abs().mean(dim=1, keepdim=True)
        diff_max[:, :, :-1, :] = torch.maximum(diff_max[:, :, :-1, :], dy)
        diff_max[:, :, 1:, :] = torch.maximum(diff_max[:, :, 1:, :], dy)
    return (diff_max > threshold).to(dtype=torch.float32)


def _update_epoch_lr(
    model: nn.Module, optimizer: torch.optim.Optimizer, training: TrainingConfig, epoch_1b: int
) -> float:
    base_lr = (
        cosine_lr(training, epoch_1b) if training.lr_schedule == "cosine" else float(training.lr)
    )
    update_lrs = getattr(model, "update_optimizer_lrs", None)
    if callable(update_lrs):
        update_lrs(
            optimizer,
            base_lr,
            epoch_1b,
            stem_lr_mult=getattr(training, "stem_lr_mult", None),
        )
    elif training.lr_schedule == "cosine":
        for group in optimizer.param_groups:
            group["lr"] = base_lr
    return float(optimizer.param_groups[0]["lr"])


def _build_optimizer(
    model: nn.Module,
    trainable_params: list[nn.Parameter],
    lr: float,
    *,
    stem_lr_mult: float | None = None,
) -> torch.optim.Adam:
    build_groups = getattr(model, "build_optimizer_param_groups", None)
    if callable(build_groups):
        return torch.optim.Adam(build_groups(lr, epoch_1b=1, stem_lr_mult=stem_lr_mult))
    return torch.optim.Adam(trainable_params, lr=lr)


def _unified_rgb_auxiliary(
    criterion: CraftFlatCoherentLoss,
    pred: torch.Tensor,
    mid: torch.Tensor,
    source: torch.Tensor,
    target: torch.Tensor,
    preservation_weight: float,
    ring_mult: float,
    components: dict[str, float],
    *,
    stroke_loss_weight: float = 0.0,
    stroke_mask: torch.Tensor | None = None,
    stroke_protect_weight: float = 0.0,
    protect_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Keep the legacy stem objective and optionally protect/restore RGB outputs."""
    total = UNIFIED_STEM_AUX_WEIGHT * criterion(mid, target)
    if preservation_weight:
        weights = preservation_map(source, target, ring_mult)
        preserve = preservation_weight * (
            preservation_loss(pred, target, weights)
            + UNIFIED_STEM_AUX_WEIGHT * preservation_loss(mid, target, weights)
        )
        components["preservation"] = preserve.detach().item()
        total = total + preserve
    if stroke_loss_weight > 0.0 and stroke_mask is not None:
        stroke = stroke_loss_weight * (
            stroke_edit_loss(pred, target, stroke_mask)
            + UNIFIED_STEM_AUX_WEIGHT * stroke_edit_loss(mid, target, stroke_mask)
        )
        components["stroke"] = stroke.detach().item()
        total = total + stroke
    if stroke_protect_weight > 0.0 and protect_mask is not None:
        protect = stroke_protect_weight * (
            stroke_edit_loss(pred, target, protect_mask)
            + UNIFIED_STEM_AUX_WEIGHT * stroke_edit_loss(mid, target, protect_mask)
        )
        components["stroke_protect"] = protect.detach().item()
        total = total + protect
    return total


def _unpack_training_batch(batch, trial, device, non_blocking):
    if trial is not None:
        inputs, targets = trial.apply(*batch)
        return inputs, targets, None
    if len(batch) == 3:
        inputs, targets, palettes = batch
        return inputs, targets, palettes.to(device, non_blocking=non_blocking)
    inputs, targets = batch
    return inputs, targets, None


def _run_selective_refiner_step(
    model: nn.Module,
    trainable_params: list[nn.Parameter],
    batch: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    criterion: SelectiveRefinerLoss,
    device: torch.device,
    *,
    amp_dtype: torch.dtype | None,
    use_amp: bool,
    scaler: torch.amp.GradScaler | None,
    non_blocking: bool,
    max_grad_norm: float | None,
    comp_sums: dict[str, float],
) -> tuple[float, float, bool]:
    f_raw = batch["f_raw"].to(device, non_blocking=non_blocking)
    source_rgb = batch["source_rgb"].to(device, non_blocking=non_blocking)
    visible_full = batch["visible_full"].to(device, non_blocking=non_blocking)
    visible_target = batch["visible_target"].to(device, non_blocking=non_blocking)
    targets = batch["target_rgb"].to(device, non_blocking=non_blocking)
    cand_pal = batch["candidate_palette"].to(device, non_blocking=non_blocking)
    target_pal = batch["target_palette"].to(device, non_blocking=non_blocking)
    gap_mask = (
        batch["gap_mask"].to(device, non_blocking=non_blocking) if "gap_mask" in batch else None
    )
    opening_mask = (
        batch["opening_mask"].to(device, non_blocking=non_blocking)
        if "opening_mask" in batch
        else None
    )
    chord_mask = (
        batch["chord_mask"].to(device, non_blocking=non_blocking) if "chord_mask" in batch else None
    )
    tip_mask = (
        batch["tip_mask"].to(device, non_blocking=non_blocking) if "tip_mask" in batch else None
    )
    arc_gap_mask = (
        batch["arc_gap_mask"].to(device, non_blocking=non_blocking)
        if "arc_gap_mask" in batch
        else None
    )
    clean_arc_mask = (
        batch["clean_arc_mask"].to(device, non_blocking=non_blocking)
        if "clean_arc_mask" in batch
        else None
    )
    refine_mode = (
        batch["refine_mode"].to(device, non_blocking=non_blocking)
        if "refine_mode" in batch
        else None
    )
    is_clean_source = (
        batch["is_clean_source"].to(device, non_blocking=non_blocking)
        if "is_clean_source" in batch
        else None
    )
    bleed_mask = (
        batch["bleed_mask"].to(device, non_blocking=non_blocking)
        if "bleed_mask" in batch
        else None
    )
    bridge_split_mask = (
        batch["bridge_split_mask"].to(device, non_blocking=non_blocking)
        if "bridge_split_mask" in batch
        else None
    )
    exterior_bg_mask = (
        batch["exterior_bg_mask"].to(device, non_blocking=non_blocking)
        if "exterior_bg_mask" in batch
        else None
    )
    dither_mask = (
        batch["dither_mask"].to(device, non_blocking=non_blocking)
        if "dither_mask" in batch
        else None
    )
    isthmus_mask = (
        batch["isthmus_mask"].to(device, non_blocking=non_blocking)
        if "isthmus_mask" in batch
        else None
    )
    th, tw = targets.shape[-2:]
    _, _, in_h, in_w = f_raw.shape
    in_hs, in_ws = (in_h - th) // 2, (in_w - tw) // 2

    optimizer.zero_grad(set_to_none=True)
    want_ext_bg = bool(getattr(model, "uses_exterior_bg_head", False))
    want_dither_gate = bool(getattr(model, "uses_dither_gate_head", False))
    exterior_bg_logits: torch.Tensor | None = None
    dither_logits: torch.Tensor | None = None
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        aux_out = model.forward_train_aux(
            f_raw,
            source_rgb=source_rgb,
            visible_mask=visible_full,
            polish_strength=1.0,
            refine_mode=refine_mode,
            palette=cand_pal,
            hard_gate=False,
            return_coarse=True,
            return_exterior_bg=want_ext_bg,
            return_dither_gate=want_dither_gate,
        )
        composed_rgb, edit_logits, proposed_rgb, coarse_rgb = aux_out[:4]
        idx = 4
        if want_ext_bg:
            exterior_bg_logits = aux_out[idx]
            idx += 1
        if want_dither_gate:
            dither_logits = aux_out[idx]
    composed_c = composed_rgb[:, :, in_hs : in_hs + th, in_ws : in_ws + tw].float()
    logits_c = edit_logits[:, :, in_hs : in_hs + th, in_ws : in_ws + tw].float()
    proposed_c = proposed_rgb[:, :, in_hs : in_hs + th, in_ws : in_ws + tw].float()
    coarse_c = coarse_rgb[:, :, in_hs : in_hs + th, in_ws : in_ws + tw].float()
    ext_bg_c = (
        exterior_bg_logits[:, :, in_hs : in_hs + th, in_ws : in_ws + tw].float()
        if exterior_bg_logits is not None
        else None
    )
    dither_logits_c = (
        dither_logits[:, :, in_hs : in_hs + th, in_ws : in_ws + tw].float()
        if dither_logits is not None
        else None
    )
    f_raw_c = f_raw[:, :, in_hs : in_hs + th, in_ws : in_ws + tw].float()
    loss, batch_comps = criterion(
        composed_c,
        logits_c,
        proposed_c,
        f_raw_c,
        targets,
        visible_mask=visible_target,
        target_palette=target_pal,
        coarse_rgb=coarse_c,
        gap_mask=gap_mask,
        opening_mask=opening_mask,
        chord_mask=chord_mask,
        tip_mask=tip_mask,
        arc_gap_mask=arc_gap_mask,
        clean_arc_mask=clean_arc_mask,
        refine_mode=refine_mode,
        is_clean_source=is_clean_source,
        bleed_mask=bleed_mask,
        bridge_split_mask=bridge_split_mask,
        exterior_bg_logits=ext_bg_c,
        exterior_bg_mask=exterior_bg_mask,
        dither_mask=dither_mask,
        isthmus_mask=isthmus_mask,
        dither_logits=dither_logits_c,
    )
    for k, v in batch_comps.items():
        comp_sums[k] = comp_sums.get(k, 0.0) + v
    norm, skipped = _backward_and_step(
        loss, trainable_params, optimizer, scaler, max_grad_norm=max_grad_norm
    )
    return float(loss.item()), norm, skipped


def _accumulate_selective_exposures(
    batch: dict[str, torch.Tensor], gap_counts: torch.Tensor, counters: dict[str, int]
) -> None:
    if "sampled_gaps" in batch:
        counts = batch["sampled_gaps"]
        gap_counts += counts.sum(0)
        counters["patches_with_long"] += int((counts[:, 2:].sum(1) > 0).sum())
    if "sampled_arc_gaps" in batch:
        counters["sampled_arc_events"] += int(batch["sampled_arc_gaps"].sum())
    for key, counter_key in (
        ("arc_gap_mask", "patches_with_arc"),
        ("opening_mask", "patches_with_opening"),
        ("bleed_mask", "patches_with_bleed"),
        ("bridge_split_mask", "patches_with_split"),
        ("dither_mask", "patches_with_dither"),
        ("isthmus_mask", "patches_with_isthmus"),
    ):
        if key in batch:
            counters[counter_key] += int((batch[key].flatten(1).sum(1) > 0).sum())


def _run_selective_refiner_epoch(
    model: nn.Module,
    trainable_params: list[nn.Parameter],
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: SelectiveRefinerLoss,
    device: torch.device,
    epoch_desc: str,
    log_every_n_steps: int,
    *,
    amp_dtype: torch.dtype | None = None,
    scaler: torch.amp.GradScaler | None = None,
    non_blocking: bool = False,
    max_grad_norm: float | None = 1.0,
) -> tuple[float, dict[str, float] | None, _EpochGradients, dict[str, int]]:
    model.train()
    gradients = _EpochGradients()
    total_loss = 0.0
    comp_sums: dict[str, float] = {}
    use_amp = amp_dtype is not None
    progress_bar = tqdm(dataloader, total=len(dataloader), desc=epoch_desc)
    gap_counts = torch.zeros(5, dtype=torch.int64)
    counters = {
        "patches_with_long": 0,
        "patches_with_opening": 0,
        "patches_with_arc": 0,
        "patches_with_bleed": 0,
        "patches_with_split": 0,
        "patches_with_dither": 0,
        "patches_with_isthmus": 0,
        "sampled_arc_events": 0,
    }
    for i, batch in enumerate(progress_bar):
        _accumulate_selective_exposures(batch, gap_counts, counters)
        batch_loss, norm, skipped = _run_selective_refiner_step(
            model,
            trainable_params,
            batch,
            optimizer,
            criterion,
            device,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
            scaler=scaler,
            non_blocking=non_blocking,
            max_grad_norm=max_grad_norm,
            comp_sums=comp_sums,
        )
        gradients.record(norm, skipped)
        report_progress("steps", i + 1, len(dataloader))
        total_loss += batch_loss
        if (i + 1) % log_every_n_steps == 0:
            progress_bar.set_postfix(
                loss=batch_loss, grad_norm=norm, skipped=len(gradients.skipped_steps)
            )
    steps = len(dataloader)
    avg_loss = float(total_loss / steps)
    avg_comps = {k: float(v / steps) for k, v in comp_sums.items()} if comp_sums else None
    exposures = {f"gap_{n}px": int(v) for n, v in enumerate(gap_counts.tolist(), 1)}
    exposures["patches_with_long"] = counters["patches_with_long"]
    if getattr(criterion, "opening_protect_weight", 0.0) > 0.0:
        exposures["patches_with_opening"] = counters["patches_with_opening"]
    if getattr(criterion, "arc_proposal_weight", 0.0) > 0.0:
        exposures["patches_with_arc"] = counters["patches_with_arc"]
        exposures["arc_gap_events"] = counters["sampled_arc_events"]
    if getattr(criterion, "bleed_gate_weight", 0.0) > 0.0:
        exposures["patches_with_bleed"] = counters["patches_with_bleed"]
    if getattr(criterion, "split_gate_weight", 0.0) > 0.0:
        exposures["patches_with_split"] = counters["patches_with_split"]
    return avg_loss, avg_comps, gradients, exposures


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
    preservation_weight: float = 0.0,
    preservation_ring_mult: float = 1.0,
    stroke_trial: StrokeTrial | None = None,
    stroke_protect_weight: float = 0.0,
    stroke_loss_weight: float = 0.0,
) -> tuple[float, dict[str, float] | None, _EpochGradients]:
    model.train()
    gradients = _EpochGradients()
    total_loss = 0.0
    comp_sums: dict[str, float] = {}
    use_amp = amp_dtype is not None
    uses_polish = bool(getattr(model, "supports_polish_strength", False))
    uses_global_pal = bool(getattr(model, "uses_global_canvas_palette", False))
    uses_self_refine = uses_polish and isinstance(structural_criterion, CraftFlatCoherentLoss)
    uses_exact_settled = uses_global_pal and isinstance(structural_criterion, PaletteRefinerLoss)
    uses_unified_aux = callable(getattr(model, "forward_train_aux", None)) and isinstance(
        structural_criterion, UnifiedContourArtLoss
    )
    stem_aux_criterion = CraftFlatCoherentLoss().to(device) if uses_unified_aux else None
    stream = (
        stroke_trial.batches(dataloader, SELF_REFINE_EVERY_N_STEPS) if stroke_trial else dataloader
    )
    progress_bar = tqdm(stream, total=len(dataloader), desc=epoch_desc)
    for i, batch in enumerate(progress_bar):
        inputs, targets, palettes = _unpack_training_batch(
            batch, stroke_trial, device, non_blocking
        )
        inputs = inputs.to(device, non_blocking=non_blocking)
        targets = targets.to(device, non_blocking=non_blocking)
        _, _, in_h, in_w = inputs.shape
        th, tw = targets.shape[-2:]
        in_hs = (in_h - th) // 2
        in_ws = (in_w - tw) // 2

        do_second_pass = uses_self_refine and (
            (i + 1) % SELF_REFINE_EVERY_N_STEPS == 0 or (len(dataloader) == 1 and i == 0)
        )
        run_self_step = uses_self_refine and (i + 1) % SELF_REFINE_EVERY_N_STEPS == 0
        active_inputs = (
            _build_second_pass_input(
                model, inputs, use_amp=use_amp, amp_dtype=amp_dtype, palettes=palettes
            )
            if run_self_step
            else inputs
        )
        active_palettes = palettes

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            outputs, rgb_mid, barrier_map = _forward_train_batch(
                model,
                active_inputs,
                targets,
                active_palettes,
                in_hs=in_hs,
                in_ws=in_ws,
                th=th,
                tw=tw,
                uses_polish=uses_polish,
                uses_unified_aux=uses_unified_aux,
                fixed_draws=stroke_trial is not None,
            )

        _, _, h, w = outputs.shape
        h_start = (h - th) // 2
        w_start = (w - tw) // 2
        cropped = outputs[:, :, h_start : h_start + th, w_start : w_start + tw].float()

        if structural_criterion is not None:
            loss, batch_comps = structural_criterion.forward_with_components(cropped, targets)
            crop_in = active_inputs[:, :, in_hs : in_hs + th, in_ws : in_ws + tw].float()
            if do_second_pass and active_inputs is not inputs:
                loss = loss + _settled_idempotency_penalty(cropped, crop_in, targets)
            elif uses_exact_settled:
                loss = loss + _exact_settled_penalty(cropped, crop_in, targets)
            if stem_aux_criterion is not None and rgb_mid is not None and active_inputs is inputs:
                mid_cropped = rgb_mid[:, :, h_start : h_start + th, w_start : w_start + tw].float()
                loss = loss + _unified_rgb_auxiliary(
                    stem_aux_criterion,
                    cropped,
                    mid_cropped,
                    crop_in,
                    targets,
                    preservation_weight,
                    preservation_ring_mult,
                    batch_comps,
                    stroke_loss_weight=stroke_loss_weight,
                    stroke_mask=stroke_trial.last_mask if stroke_trial is not None else None,
                    stroke_protect_weight=stroke_protect_weight,
                    protect_mask=stroke_trial.last_protect if stroke_trial is not None else None,
                )
            if stroke_trial is not None:
                stroke_trial.finish_step(
                    applied=(
                        stem_aux_criterion is not None
                        and rgb_mid is not None
                        and active_inputs is inputs
                    ),
                    self_refine=active_inputs is not inputs,
                    active=stroke_loss_weight > 0.0,
                    protecting=stroke_protect_weight > 0.0,
                )
            if uses_unified_aux and barrier_map is not None and active_inputs is inputs:
                barrier_cropped = (
                    barrier_map[:, :, h_start : h_start + th, w_start : w_start + tw]
                    .float()
                    .clamp(1e-6, 1.0 - 1e-6)
                )
                contour_target = _target_contour_mask(targets)
                loss = loss + UNIFIED_CONTOUR_AUX_WEIGHT * nn.functional.binary_cross_entropy(
                    barrier_cropped, contour_target
                )
            for k, v in batch_comps.items():
                comp_sums[k] = comp_sums.get(k, 0.0) + v
        else:
            loss = criterion(cropped, targets)
        norm, skipped = _backward_and_step(
            loss, trainable_params, optimizer, scaler, max_grad_norm=max_grad_norm
        )
        gradients.record(norm, skipped)

        batch_loss = loss.item()
        total_loss += batch_loss
        if (i + 1) % log_every_n_steps == 0:
            progress_bar.set_postfix(
                loss=batch_loss, grad_norm=norm, skipped=len(gradients.skipped_steps)
            )

    steps = len(dataloader)
    avg_loss = float(total_loss / steps)
    avg_comps = {k: float(v / steps) for k, v in comp_sums.items()} if comp_sums else None
    return avg_loss, avg_comps, gradients


def _extract_prior_history(prior_timing: dict, start_epoch: int) -> list[dict]:
    raw_history = prior_timing.get("epoch_history")
    if not isinstance(raw_history, list):
        return []
    return [
        dict(item)
        for item in raw_history
        if isinstance(item, dict) and int(item.get("epoch", 0)) <= start_epoch
    ]


def _peak_allocated_mib(device: torch.device) -> float | None:
    if device.type != "cuda":
        return None
    return round(float(torch.cuda.max_memory_allocated(device)) / (1024 * 1024), 2)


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
    gradients: _EpochGradients,
    epoch_history: list[dict],
) -> dict:
    epochs_ran = epochs_completed - start_epoch
    denom = max(session_train_seconds, 1e-9)
    samples_per_sec = float((epochs_ran * samples_per_epoch) / denom)
    steps_per_sec = float((epochs_ran * steps_per_epoch) / denom)
    peak_cuda_mib = _peak_allocated_mib(device)
    summary = gradients.summary(config.training.max_grad_norm)
    entry: dict = {
        "epoch": epochs_completed,
        "lr": current_lr,
        "loss": avg_loss,
        "epoch_seconds": round(epoch_seconds, 4),
        "gradients": summary,
        "grad_norms": gradients.norms,
        "skipped_update_steps": gradients.skipped_steps,
    }
    if avg_components is not None:
        entry["loss_components"] = {k: round(v, 6) for k, v in avg_components.items()}
    epoch_history.append(entry)
    measured = [row["gradients"] for row in epoch_history if "gradients" in row]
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
        "preservation_weight": config.training.preservation_weight,
        "preservation_ring_mult": config.training.preservation_ring_mult,
        "stroke_loss_weight": config.training.stroke_loss_weight,
        "stroke_protect_weight": config.training.stroke_protect_weight,
        "last_loss": avg_loss,
        "last_loss_components": avg_components,
        "last_gradients": summary,
        "recorded_gradient_steps": sum(g["steps"] for g in measured),
        "recorded_skipped_updates": sum(g["skipped_updates"] for g in measured),
        "epoch_history": epoch_history,
    }


def _prepare_resume(
    resume_from: str | Path | None,
    resume_state_from: str | Path | None,
    checkpoint_path: Path,
    model: nn.Module,
    config: Config,
    optimizer: torch.optim.Adam,
    device: torch.device,
) -> tuple[int | None, dict, dict, dict, dict | None, dict | None]:
    prior_timing: dict = {}
    saved_training: dict = {}
    scaler_state: dict = {}
    rng_state: dict = {}
    teacher_cache_state: dict = {}
    if resume_from is None:
        if resume_state_from is not None:
            raise ValueError("resume_state_from requires resume_from")
        return 0, prior_timing, saved_training, scaler_state, None, None
    start_epoch = _restore_training_state(
        resume_from,
        model,
        config,
        optimizer,
        device,
        resume_state_from=resume_state_from,
        prior_timing_out=prior_timing,
        saved_training_out=saved_training,
        scaler_state_out=scaler_state,
        rng_state_out=rng_state,
        teacher_cache_state_out=teacher_cache_state,
    )
    if start_epoch >= config.training.epochs:
        print(
            f"Checkpoint has completed {start_epoch} epoch(s), "
            f"target is {config.training.epochs}. Nothing to train."
        )
        return (
            None,
            prior_timing,
            saved_training,
            scaler_state,
            rng_state or None,
            teacher_cache_state or None,
        )
    if (
        checkpoint_path.exists()
        and not checkpoint_path.samefile(resume_from)
        and _sha256_file(checkpoint_path) != _sha256_file(Path(resume_from))
    ):
        raise ValueError(
            f"{checkpoint_path} already contains a different checkpoint. "
            "Use --resume without a path to continue that run, or choose another training.save_dir."
        )
    print(f"Resuming from {resume_from} at epoch {start_epoch + 1}/{config.training.epochs}")
    return (
        start_epoch,
        prior_timing,
        saved_training,
        scaler_state,
        rng_state or None,
        teacher_cache_state or None,
    )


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
    resolved_tail_init: str | Path | None = None,
) -> dict:
    run_config = asdict(config)
    if resolved_init is not None:
        run_config["training"]["init_weights"] = None
    if resolved_tail_init is not None:
        run_config["training"]["tail_init_weights"] = None
    if config.training.lr_schedule == "constant":
        run_config["training"]["lr"] = optimizer.param_groups[0]["lr"]
    if amp_dtype is None and config.training.amp == "auto" and resume_from is not None:
        run_config["training"]["amp"] = "off"
    return run_config


def _build_selective_teacher_cache(
    teacher: nn.Module,
    t_win: int,
    t_tgt: int,
    config: Config,
    is_selective: bool,
) -> Pass1TeacherCache:
    is_v2 = is_selective and config.training.loss in (
        "selective_refiner_v2",
        "selective_refiner_v3",
        "selective_refiner_v4",
        "selective_refiner_v5",
        "selective_refiner_v6",
        "selective_refiner_v7",
    )
    is_v4 = is_selective and config.training.loss == "selective_refiner_v4"
    is_v5 = is_selective and config.training.loss in (
        "selective_refiner_v5",
        "selective_refiner_v6",
        "selective_refiner_v7",
    )
    is_v4_data = is_v5 and config.degradation.profile in (
        "unified_art_v4",
        "unified_art_v5",
        "unified_art_v6",
    )
    return Pass1TeacherCache(
        teacher,
        [],
        window=t_win,
        target=t_tgt,
        clean_teacher_prob=0.20 if is_v5 else 0.16,
        degradation_config=config.degradation if is_selective else None,
        include_source=is_selective,
        stroke_gap_prob=(
            SELECTIVE_V5_STROKE_GAP_PROB
            if is_v5
            else (
                SELECTIVE_V2_STROKE_GAP_PROB
                if is_v2
                else (SELECTIVE_STROKE_GAP_PROB if is_selective else 0.0)
            )
        ),
        stroke_long_prob=SELECTIVE_V2_STROKE_LONG_PROB if is_v2 else 0.5,
        stroke_gap_limit=SELECTIVE_V2_STROKE_GAP_LIMIT if is_v2 else 3,
        collect_protected_openings=is_v2,
        max_protected_openings=36 if is_v4_data else 24,
        include_collinear_openings=is_v4_data,
        arc_gap_prob=SELECTIVE_V5_ARC_GAP_PROB if is_v5 else (0.40 if is_v4 else 0.0),
        arc_gap_limit=SELECTIVE_V5_ARC_GAP_LIMIT if is_v5 else (4 if is_v4 else 0),
        arc_lengths=(1, 2, 3, 4) if is_v5 else (1, 2, 3),
        include_corner_arcs=is_v5,
        pre_degrade_strokes=is_v5,
        collect_clean_arcs=(is_v4 or is_v5),
        max_clean_arcs=32 if is_v5 else 24,
        collect_line_tips=(is_v4 or is_v5),
        max_line_tips=40 if is_v5 else 32,
        seed=config.training.seed,
    )


def _freeze_resumed_adapter_base_if_needed(
    model: nn.Module,
    resume_from: str | Path,
    resume_state_from: str | Path | None,
) -> None:
    peek = load_checkpoint(resume_from)
    opt_source = peek
    if "optimizer_state_dict" not in peek:
        sidecar_path = (
            Path(resume_state_from)
            if resume_state_from is not None
            else _discover_sidecar_resume_path(Path(resume_from))
        )
        if sidecar_path is not None and sidecar_path.is_file():
            opt_source = load_checkpoint(sidecar_path)
    opt_groups = opt_source.get("optimizer_state_dict", {}).get("param_groups", [])
    if opt_groups and len(opt_groups[0].get("params", [])) < sum(1 for _ in model.parameters()):
        model.freeze_base()


def _prepare_model_and_params(
    config: Config,
    device: torch.device,
    seed: int | None,
    resume_from: str | Path | None,
    resume_state_from: str | Path | None,
    resolved_init: str | Path | None,
    resolved_tail_init: str | Path | None = None,
) -> tuple[nn.Module, list[nn.Parameter], Pass1TeacherCache | None]:
    model = build_model(config.model)
    teacher_cache: Pass1TeacherCache | None = None

    if resolved_init is not None:
        peek_init = load_checkpoint(resolved_init)
        if config.training.stroke_arm:
            model.load_state_dict(_extract_model_state(peek_init, resolved_init), strict=True)
            del peek_init
        elif is_pass1_teacher_checkpoint(peek_init, config.model.name):
            del peek_init
            teacher, t_win, t_tgt = load_pass1_teacher(
                resolved_init,
                default_input_size=config.dataset.input_size,
                default_target_size=config.dataset.target_size,
            )
            is_selective = (
                canonical_model_name(config.model.name) == "selective_multiscale_refiner_cnn"
            )
            teacher_cache = _build_selective_teacher_cache(
                teacher, t_win, t_tgt, config, is_selective
            )
        else:
            del peek_init
            _apply_init_weights(model, resolved_init)
    elif hasattr(model, "freeze_base") and resume_from is not None:
        _freeze_resumed_adapter_base_if_needed(model, resume_from, resume_state_from)

    if resolved_tail_init is not None:
        _apply_tail_init_weights(model, resolved_tail_init)

    model = model.to(device)
    if seed is not None:
        _seed_rng(seed, device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("Model has no trainable parameters (all requires_grad are False)")
    return model, trainable_params, teacher_cache


def _attach_teacher_cache_to_dataset(
    dataset: PixelartDataset,
    model: nn.Module,
    teacher_cache: Pass1TeacherCache | None,
    teacher_from: str | Path | None,
    config: Config,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    *,
    saved_teacher_cache_state: dict | None = None,
) -> Pass1TeacherCache | None:
    is_selective = canonical_model_name(config.model.name) == "selective_multiscale_refiner_cnn"
    is_v2 = is_selective and config.training.loss in (
        "selective_refiner_v2",
        "selective_refiner_v3",
        "selective_refiner_v4",
        "selective_refiner_v5",
        "selective_refiner_v6",
        "selective_refiner_v7",
    )
    is_v5 = is_selective and config.training.loss in (
        "selective_refiner_v5",
        "selective_refiner_v6",
        "selective_refiner_v7",
    )
    is_v6 = is_selective and config.training.loss in (
        "selective_refiner_v6",
        "selective_refiner_v7",
    )
    if teacher_cache is None and teacher_from is not None:
        teacher, t_win, t_tgt = load_pass1_teacher(
            teacher_from,
            default_input_size=config.dataset.input_size,
            default_target_size=config.dataset.target_size,
        )
        teacher_cache = _build_selective_teacher_cache(teacher, t_win, t_tgt, config, is_selective)
    if saved_teacher_cache_state is not None and teacher_cache is None:
        raise ValueError(
            "Cannot resume Pass-2 teacher-cached training without --teacher-weights (teacher_from)"
        )
    if is_selective:
        dataset.enable_selective_refiner(
            palette_size=int(getattr(model, "palette_size", 64)),
            gap_anchor_prob=(
                SELECTIVE_V5_GAP_ANCHOR_PROB
                if is_v5
                else (SELECTIVE_V2_GAP_ANCHOR_PROB if is_v2 else 0.0)
            ),
            opening_anchor_prob=(
                SELECTIVE_V5_OPENING_ANCHOR_PROB
                if is_v5
                else (SELECTIVE_V2_OPENING_ANCHOR_PROB if is_v2 else 0.0)
            ),
            arc_anchor_share=SELECTIVE_V5_ARC_ANCHOR_SHARE if is_v5 else 0.35,
            emit_v6_masks=is_v6,
        )
    elif getattr(model, "uses_global_canvas_palette", False):
        dataset.enable_candidate_palette(palette_size=int(getattr(model, "palette_size", 64)))
    if teacher_cache is not None:
        teacher_cache.image_paths = list(dataset.image_paths)
        t_cache0 = time.perf_counter()
        if saved_teacher_cache_state is not None:
            print(
                f"Restoring Pass-1 teacher cache across {len(teacher_cache.image_paths)} work(s)..."
            )
            teacher_cache.restore_from_state(saved_teacher_cache_state, device, amp_dtype=amp_dtype)
        else:
            print(
                f"Populating Pass-1 teacher cache across {len(teacher_cache.image_paths)} work(s)..."
            )
            teacher_cache.populate_all(device, amp_dtype=amp_dtype)
        mix_prob = 1.0 if is_selective else 0.38
        dataset.set_pass1_teacher_cache(teacher_cache, real_mix_prob=mix_prob)
        print(
            f"Pass-1 teacher cache ready ({len(teacher_cache)} work(s) in "
            f"{time.perf_counter() - t_cache0:.2f}s)."
        )
    return teacher_cache


def _training_dataset(config, resume_from, resolved_init, resolved_tail_init, teacher_from):
    stroke_arm = config.training.stroke_arm
    if stroke_arm == "select":
        raise ValueError("Choose --stroke-arm for Stage 8.6")
    if stroke_arm and (not (resume_from or resolved_init) or resolved_tail_init or teacher_from):
        raise ValueError("Use one full 8.5 strong --init-weights or resume the same stroke arm")
    dataset = PixelartDataset(config.dataset, config.degradation)
    if stroke_arm:
        dataset.stroke_visibility = True
        if config.training.stroke_sampling is not None:
            dataset.indexed_dataset.enable_stroke_metadata()
    return dataset


def _resolve_ack_dir() -> Path | None:
    for env_name in (EPOCH_ACK_DIR_ENV, DOK_CONTROL_DIR_ENV):
        raw_ack_dir = os.environ.get(env_name)
        if raw_ack_dir is not None and raw_ack_dir.strip():
            ack_dir = Path(raw_ack_dir.strip())
            ack_dir.mkdir(parents=True, exist_ok=True)
            return ack_dir
    return None


@contextmanager
def _sigterm_guard() -> Iterator[Callable[[], bool]]:
    sigterm_flag = False
    if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "SIGTERM"):
        yield lambda: sigterm_flag
        return

    def _handle_sigterm(_signum, _frame):
        nonlocal sigterm_flag
        sigterm_flag = True

    prev_handler = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _handle_sigterm)
    try:
        yield lambda: sigterm_flag
    finally:
        signal.signal(signal.SIGTERM, prev_handler)


def _validate_max_train_seconds(max_train_seconds: float | None) -> None:
    if max_train_seconds is not None and (
        isinstance(max_train_seconds, bool)
        or not isinstance(max_train_seconds, (int, float))
        or not math.isfinite(max_train_seconds)
        or max_train_seconds <= 0
    ):
        raise ValueError(
            f"max_train_seconds must be a finite positive number or None, got {max_train_seconds!r}"
        )


def _write_boundary_stop_state(save_dir: Path, reason: str, epoch: int, target: int) -> None:
    stop_payload = {
        "schema_version": STOP_STATE_SCHEMA_VERSION,
        "stopped_early": True,
        "reason": reason,
        "epochs_completed": int(epoch),
        "epochs_target": int(target),
    }
    _write_json_atomic(save_dir / STOP_STATE_FILE, stop_payload)
    print(
        f"Clean boundary stop before epoch {epoch + 1}/{target} "
        f"(reason={reason}, epochs_completed={epoch})."
    )


def _run_training_epochs(
    *,
    config: Config,
    device: torch.device,
    gpu_name: str | None,
    amp_dtype: torch.dtype | None,
    scaler: torch.amp.GradScaler | None,
    dataset: PixelartDataset,
    dataloader: DataLoader,
    non_blocking: bool,
    model: nn.Module,
    trainable_params: list[nn.Parameter],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    structural_criterion: StructuralPixelartLoss | None,
    teacher_cache: Pass1TeacherCache | None,
    checkpoint_path: Path,
    ack_dir: Path | None,
    run_config: dict,
    start_epoch: int,
    base_cumulative: float,
    epoch_history: list[dict],
    cache_seconds: float,
    setup_peak_mib: float | None,
    loop_wall_t0: float,
    max_train_seconds: float | None,
    sigterm_received: Callable[[], bool],
) -> None:
    save_dir = checkpoint_path.parent
    stroke_arm = config.training.stroke_arm
    max_grad_norm = getattr(config.training, "max_grad_norm", 1.0)
    ckpt_opt_mode = getattr(config.training, "checkpoint_optimizer", "full")
    ckpt_every_epochs = getattr(config.training, "checkpoint_every_epochs", None)
    refresh_every = (
        TEACHER_V5_REFRESH_EVERY_N_EPOCHS
        if config.training.loss in ("selective_refiner_v5", "selective_refiner_v6", "selective_refiner_v7")
        else TEACHER_REFRESH_EVERY_N_EPOCHS
    )
    session_seconds = 0.0
    last_epoch_wall_sec = 0.0
    last_refresh_sec = 0.0

    print(f"Starting training on {device} (amp={amp_dtype or 'float32'})...")
    for epoch in range(start_epoch, config.training.epochs):
        epochs_ran = epoch - start_epoch
        due_refresh = teacher_cache is not None and epoch > 0 and epoch % refresh_every == 0
        est_next = (
            max(last_epoch_wall_sec, session_seconds / epochs_ran)
            + (last_refresh_sec if due_refresh else 0.0)
            if epochs_ran > 0
            else 0.0
        )
        stop_reason = _detect_stop_reason(
            save_dir=save_dir,
            ack_dir=ack_dir,
            sigterm_received=sigterm_received,
            max_train_seconds=max_train_seconds,
            elapsed_seconds=time.perf_counter() - loop_wall_t0,
            estimated_next_epoch_seconds=est_next,
        )
        if stop_reason is not None:
            _write_boundary_stop_state(save_dir, stop_reason, epoch, config.training.epochs)
            return

        if due_refresh:
            refresh_t0 = time.perf_counter()
            refreshed = teacher_cache.refresh_shard(device, fraction=0.25, amp_dtype=amp_dtype)
            last_refresh_sec = time.perf_counter() - refresh_t0
            cache_seconds += last_refresh_sec
            print(f"Refreshed Pass-1 teacher shard ({refreshed} work(s)) before epoch {epoch + 1}.")

        _synchronize_if_cuda(device)
        epoch_t0 = time.perf_counter()
        current_lr = _update_epoch_lr(model, optimizer, config.training, epoch + 1)
        print(f"Epoch [{epoch + 1}/{config.training.epochs}] lr={current_lr:.12g}")

        trial = (
            StrokeTrial(stroke_arm, config.training.seed, epoch, config.training.stroke_sampling)
            if stroke_arm
            else None
        )
        sampled = None
        if isinstance(criterion, SelectiveRefinerLoss):
            avg_loss, avg_comps, gradients, sampled = _run_selective_refiner_epoch(
                model,
                trainable_params,
                dataloader,
                optimizer,
                criterion,
                device,
                f"Epoch {epoch + 1}/{config.training.epochs}",
                config.training.log_every_n_steps,
                amp_dtype=amp_dtype,
                scaler=scaler,
                non_blocking=non_blocking,
                max_grad_norm=max_grad_norm,
            )
        else:
            avg_loss, avg_comps, gradients = _run_epoch(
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
                preservation_weight=config.training.preservation_weight,
                preservation_ring_mult=config.training.preservation_ring_mult,
                stroke_trial=trial,
                stroke_loss_weight=config.training.stroke_loss_weight,
                stroke_protect_weight=config.training.stroke_protect_weight,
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
            gradients=gradients,
            epoch_history=epoch_history,
        )
        if trial is not None:
            timing["epoch_history"][-1]["strokes"] = trial.report()
        if teacher_cache is not None and teacher_cache.include_source:
            timing["epoch_history"][-1]["sampled_strokes"] = sampled
            timing["session_teacher_cache_seconds"] = round(cache_seconds, 3)
            timing["setup_peak_cuda_memory_mib"] = setup_peak_mib
            stroke_stats = teacher_cache.stroke_report()
            timing["teacher_strokes"] = stroke_stats
            timing["epoch_history"][-1]["teacher_strokes"] = stroke_stats
        print(f"Epoch [{epoch + 1}/{config.training.epochs}] Average Loss: {avg_loss:.4f}")
        stats = timing["last_gradients"]
        print(
            f"Gradient L2: mean={stats['grad_norm_mean']}, max={stats['grad_norm_max']}, "
            f"nonfinite={stats['nonfinite_grad_norms']}, clipped={stats['clipped_steps']}, "
            f"skipped_updates={stats['skipped_updates']}/{stats['steps']}"
        )
        print(
            f"Epoch [{epoch + 1}/{config.training.epochs}] Timing: "
            f"{epoch_sec:.2f}s ({timing['samples_per_second']:.1f} samples/s, "
            f"cumulative={cumulative_seconds:.2f}s)"
        )
        is_final = epoch == config.training.epochs - 1
        save_t0 = time.perf_counter()
        receipt = _save_checkpoint(
            checkpoint_path,
            epoch,
            model,
            optimizer,
            avg_loss,
            run_config,
            device,
            timing=timing,
            scaler=scaler,
            checkpoint_optimizer=ckpt_opt_mode,
            is_final_epoch=is_final,
            epochs_target=config.training.epochs,
            checkpoint_every_epochs=ckpt_every_epochs,
            teacher_cache=teacher_cache,
        )
        last_epoch_wall_sec = epoch_sec + max(0.0, time.perf_counter() - save_t0)
        if ack_dir is not None and not is_final:
            _wait_for_epoch_ack(
                ack_dir=ack_dir,
                save_dir=save_dir,
                epochs_completed=epoch + 1,
                expected_model_sha256=receipt["model_file_sha256"],
                sigterm_received=sigterm_received,
            )
    print(
        f"Training complete. Session: {session_seconds:.2f}s, "
        f"Cumulative: {base_cumulative + session_seconds:.2f}s."
    )


def train_loop(
    config: Config,
    *,
    resume_from: str | Path | None = None,
    resume_state_from: str | Path | None = None,
    init_from: str | Path | None = None,
    teacher_from: str | Path | None = None,
    tail_init_from: str | Path | None = None,
    max_train_seconds: float | None = None,
):
    _validate_max_train_seconds(max_train_seconds)
    resolved_init = (
        init_from if init_from is not None else getattr(config.training, "init_weights", None)
    )
    resolved_tail_init = (
        tail_init_from
        if tail_init_from is not None
        else getattr(config.training, "tail_init_weights", None)
    )
    if resume_from is not None and (resolved_init is not None or resolved_tail_init is not None):
        raise ValueError("Cannot specify both resume_from and init_from / tail_init_from")

    loop_wall_t0 = time.perf_counter()
    device = torch.device(config.training.device if torch.cuda.is_available() else "cpu")
    _configure_cuda_backends(device)
    seed = config.training.seed if resume_from is None else None
    if seed is not None:
        _seed_rng(seed, device)

    dataset = _training_dataset(
        config, resume_from, resolved_init, resolved_tail_init, teacher_from
    )
    model, trainable_params, teacher_cache = _prepare_model_and_params(
        config,
        device,
        seed,
        resume_from,
        resume_state_from,
        resolved_init,
        resolved_tail_init,
    )
    optimizer = _build_optimizer(
        model,
        trainable_params,
        config.training.lr,
        stem_lr_mult=getattr(config.training, "stem_lr_mult", None),
    )
    criterion, structural_criterion = _build_criterion(config, device)
    checkpoint_path = Path(config.training.save_dir) / LATEST_CHECKPOINT
    (
        start_epoch,
        prior_timing,
        saved_training,
        scaler_state,
        saved_rng_state,
        saved_teacher_cache_state,
    ) = _prepare_resume(
        resume_from,
        resume_state_from,
        checkpoint_path,
        model,
        config,
        optimizer,
        device,
    )
    if start_epoch is None:
        return

    amp_dtype, scaler = _init_amp(config, device, resume_from, saved_training, scaler_state)
    cache_start = time.perf_counter()
    teacher_cache = _attach_teacher_cache_to_dataset(
        dataset,
        model,
        teacher_cache,
        teacher_from,
        config,
        device,
        amp_dtype,
        saved_teacher_cache_state=saved_teacher_cache_state,
    )

    cache_seconds = time.perf_counter() - cache_start
    setup_peak_mib = _peak_allocated_mib(device)
    dataloader, pin_memory = _build_dataloader(
        dataset,
        config.dataloader,
        device,
        has_refreshing_teacher=(teacher_cache is not None),
    )
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    ack_dir = _resolve_ack_dir()
    run_config = _finalize_run_config(
        config, optimizer, amp_dtype, resume_from, resolved_init, resolved_tail_init
    )
    base_cumulative = float(prior_timing.get("cumulative_train_seconds", 0.0) or 0.0)
    epoch_history = _extract_prior_history(prior_timing, start_epoch)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else None

    if saved_rng_state is not None:
        _restore_rng_state({"rng_state": saved_rng_state}, device)

    with _sigterm_guard() as sigterm_received:
        _run_training_epochs(
            config=config,
            device=device,
            gpu_name=gpu_name,
            amp_dtype=amp_dtype,
            scaler=scaler,
            dataset=dataset,
            dataloader=dataloader,
            non_blocking=(device.type == "cuda" and pin_memory),
            model=model,
            trainable_params=trainable_params,
            optimizer=optimizer,
            criterion=criterion,
            structural_criterion=structural_criterion,
            teacher_cache=teacher_cache,
            checkpoint_path=checkpoint_path,
            ack_dir=ack_dir,
            run_config=run_config,
            start_epoch=start_epoch,
            base_cumulative=base_cumulative,
            epoch_history=epoch_history,
            cache_seconds=cache_seconds,
            setup_peak_mib=setup_peak_mib,
            loop_wall_t0=loop_wall_t0,
            max_train_seconds=max_train_seconds,
            sigterm_received=sigterm_received,
        )
