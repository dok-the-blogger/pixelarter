import math
import random
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..config import Config, TrainingConfig
from ..data.dataset import PixelartDataset
from ..inference.checkpoint import load_checkpoint
from ..models.factory import build_model, canonical_model_name

LATEST_CHECKPOINT = "latest_model.pth"


def cosine_lr(training: TrainingConfig, epoch: int) -> float:
    """Rate used for updates in this one-based epoch, independent of the stop epoch."""
    start, end = training.lr_decay_start_epoch, training.lr_decay_end_epoch
    if epoch <= start:
        return training.lr
    if epoch >= end:
        return training.min_lr
    fraction = (epoch - start) / (end - start)
    return training.min_lr + 0.5 * (training.lr - training.min_lr) * (1 + math.cos(math.pi * fraction))


def _seed_rng(seed: int, device: torch.device) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def _save_checkpoint(
    checkpoint_path: Path,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    avg_loss: float,
    run_config: dict,
    device: torch.device,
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
    # Keep the previous epoch available until the new file is complete.
    with TemporaryDirectory(dir=checkpoint_path.parent) as staging_dir:
        staged_path = Path(staging_dir) / checkpoint_path.name
        torch.save(checkpoint, staged_path)
        staged_path.replace(checkpoint_path)


def _restore_training_state(
    path: str | Path,
    model: nn.Module,
    config: Config,
    optimizer: torch.optim.Adam,
    device: torch.device,
) -> int:
    """Restore the last completed epoch and return the next zero-based epoch."""
    checkpoint = load_checkpoint(path)
    missing = {"epoch", "model_state_dict", "optimizer_state_dict"} - checkpoint.keys()
    if missing:
        raise ValueError(f"Cannot resume {path}: missing {', '.join(sorted(missing))}")
    epoch = checkpoint["epoch"]
    if type(epoch) is not int or epoch < 0:
        raise ValueError(f"Cannot resume {path}: invalid completed epoch {epoch!r}")

    model_config = config.model
    saved_config = checkpoint.get("config", {})
    if isinstance(saved_config, Config):
        saved_head = saved_config.model.head_type
        saved_name = saved_config.model.name
        saved_training = vars(saved_config.training)
    else:
        saved_training = saved_config.get("training", {})
        saved_model = saved_config.get("model", {})
        saved_head = saved_model.get("head_type", model_config.head_type)
        saved_name = saved_model.get("name", model_config.name)
    if saved_head != model_config.head_type:
        raise ValueError(f"Cannot resume {path}: model head_type differs from the checkpoint")
    if canonical_model_name(saved_name) != canonical_model_name(model_config.name):
        raise ValueError(f"Cannot resume {path}: model name differs from the checkpoint")
    training = config.training
    if saved_training.get("lr_schedule", "constant") == "cosine":
        keys = ("lr_schedule", "lr", "min_lr", "lr_decay_start_epoch", "lr_decay_end_epoch")
        if any(saved_training.get(key) != getattr(training, key) for key in keys):
            raise ValueError("Cannot change a running cosine schedule on resume")
    elif training.lr_schedule == "cosine" and epoch + 1 > training.lr_decay_start_epoch:
        raise ValueError("Cannot start cosine decay retroactively from a constant-rate checkpoint")
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    # Older checkpoints have weights and Adam state but no patch-sampling RNG state.
    if "rng_state" in checkpoint:
        rng = checkpoint["rng_state"]
        random.setstate(rng["python"])
        torch.set_rng_state(rng["torch"])
        if device.type == "cuda" and "cuda" in rng:
            torch.cuda.set_rng_state(rng["cuda"], device)
    return epoch + 1


def train_loop(config: Config, *, resume_from: str | Path | None = None):
    device = torch.device(config.training.device if torch.cuda.is_available() else "cpu")

    # Seed model initialization deterministically when configured.
    if resume_from is None and config.training.seed is not None:
        _seed_rng(config.training.seed, device)

    dataset = PixelartDataset(config.dataset, config.degradation)
    dataloader = DataLoader(
        dataset,
        batch_size=config.dataloader.batch_size,
        shuffle=config.dataloader.shuffle,
        num_workers=config.dataloader.num_workers,
    )

    model = build_model(config.model).to(device)

    # Reset RNG after model construction so different architectures with the same
    # training.seed receive the exact same patch and degradation stream.
    if resume_from is None and config.training.seed is not None:
        _seed_rng(config.training.seed, device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.lr)
    if config.model.head_type == "rgb":
        criterion = nn.L1Loss() if config.training.loss == "l1" else nn.MSELoss()
    else:
        criterion = nn.CrossEntropyLoss()

    checkpoint_path = Path(config.training.save_dir) / LATEST_CHECKPOINT
    start_epoch = 0
    if resume_from is not None:
        start_epoch = _restore_training_state(resume_from, model, config, optimizer, device)
        if start_epoch >= config.training.epochs:
            print(
                f"Checkpoint has completed {start_epoch} epoch(s), "
                f"target is {config.training.epochs}. Nothing to train."
            )
            return
        if checkpoint_path.exists() and not checkpoint_path.samefile(resume_from):
            raise ValueError(
                f"{checkpoint_path} already contains a different checkpoint. "
                "Use --resume without a path to continue that run, or choose another training.save_dir."
            )
        print(f"Resuming from {resume_from} at epoch {start_epoch + 1}/{config.training.epochs}")

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    run_config = asdict(config)
    if config.training.lr_schedule == "constant":
        run_config["training"]["lr"] = optimizer.param_groups[0]["lr"]
    print(f"Starting training on {device}...")
    for epoch in range(start_epoch, config.training.epochs):
        if config.training.lr_schedule == "cosine":
            for group in optimizer.param_groups:
                group["lr"] = cosine_lr(config.training, epoch + 1)
        print(f"Epoch [{epoch+1}/{config.training.epochs}] lr={optimizer.param_groups[0]['lr']:.12g}")
        model.train()
        total_loss = 0.0

        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{config.training.epochs}")
        for i, (inputs, targets) in enumerate(progress_bar):
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)

            # Models output the full input size (e.g. 32x32); match the center crop (e.g. 16x16).
            _, _, h, w = outputs.shape
            th, tw = targets.shape[-2:]
            h_start = (h - th) // 2
            w_start = (w - tw) // 2
            cropped_outputs = outputs[:, :, h_start:h_start+th, w_start:w_start+tw]

            loss = criterion(cropped_outputs, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            if (i + 1) % config.training.log_every_n_steps == 0:
                progress_bar.set_postfix({"loss": loss.item()})

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{config.training.epochs}] Average Loss: {avg_loss:.4f}")
        _save_checkpoint(checkpoint_path, epoch, model, optimizer, avg_loss, run_config, device)
    print("Training complete.")
