import random
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..config import Config
from ..data.dataset import PixelartDataset
from ..inference.checkpoint import load_checkpoint
from ..models.baseline import BaselineCNN

LATEST_CHECKPOINT = "latest_model.pth"


def _restore_training_state(
    path: str | Path, model: BaselineCNN, optimizer: torch.optim.Adam, device: torch.device
) -> int:
    """Restore the last completed epoch and return the next zero-based epoch."""
    checkpoint = load_checkpoint(path)
    missing = {"epoch", "model_state_dict", "optimizer_state_dict"} - checkpoint.keys()
    if missing:
        raise ValueError(f"Cannot resume {path}: missing {', '.join(sorted(missing))}")
    epoch = checkpoint["epoch"]
    if type(epoch) is not int or epoch < 0:
        raise ValueError(f"Cannot resume {path}: invalid completed epoch {epoch!r}")

    saved_config = checkpoint.get("config", {})
    if isinstance(saved_config, Config):
        saved_head = saved_config.model.head_type
    else:
        saved_head = saved_config.get("model", {}).get("head_type", model.head_type)
    if saved_head != model.head_type:
        raise ValueError(f"Cannot resume {path}: model head_type differs from the checkpoint")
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

    # Dataset & DataLoader
    dataset = PixelartDataset(config.dataset, config.degradation)
    dataloader = DataLoader(
        dataset,
        batch_size=config.dataloader.batch_size,
        shuffle=config.dataloader.shuffle,
        num_workers=config.dataloader.num_workers
    )

    # Model
    model = BaselineCNN(
        in_channels=config.model.in_channels,
        out_channels=config.model.out_channels,
        head_type=config.model.head_type
    ).to(device)

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.lr)

    # Loss
    if config.model.head_type == 'rgb':
        criterion = nn.MSELoss()
    else:
        # CrossEntropy for classification in future palette mode
        criterion = nn.CrossEntropyLoss()

    checkpoint_path = Path(config.training.save_dir) / LATEST_CHECKPOINT
    start_epoch = 0
    if resume_from is not None:
        start_epoch = _restore_training_state(resume_from, model, optimizer, device)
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
    run_config["training"]["lr"] = optimizer.param_groups[0]["lr"]
    print(f"Starting training on {device}...")
    for epoch in range(start_epoch, config.training.epochs):
        model.train()
        total_loss = 0.0

        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{config.training.epochs}")
        for i, (inputs, targets) in enumerate(progress_bar):
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)

            # Crop output to target size for loss calculation
            # By default, BaselineCNN outputs the full input size (e.g. 32x32).
            # We take the center crop (e.g. 16x16) to match the target.
            b, c, h, w = outputs.shape
            th, tw = targets.shape[-2:]

            h_start = (h - th) // 2
            w_start = (w - tw) // 2

            cropped_outputs = outputs[:, :, h_start:h_start+th, w_start:w_start+tw]

            loss = criterion(cropped_outputs, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if (i + 1) % config.training.log_every_n_steps == 0:
                progress_bar.set_postfix({'loss': loss.item()})

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{config.training.epochs}] Average Loss: {avg_loss:.4f}")

        rng_state = {"python": random.getstate(), "torch": torch.get_rng_state()}
        if device.type == "cuda":
            rng_state["cuda"] = torch.cuda.get_rng_state(device)
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss,
            'config': run_config,
            'rng_state': rng_state,
        }
        # Keep the previous epoch available until the new file is complete.
        with TemporaryDirectory(dir=checkpoint_path.parent) as staging_dir:
            staged_path = Path(staging_dir) / checkpoint_path.name
            torch.save(checkpoint, staged_path)
            staged_path.replace(checkpoint_path)
    print("Training complete.")
