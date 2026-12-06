import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from pixelarter.config import load_config
from pixelarter.training.loop import TRAINING_METRICS_FILE, _replace_with_retry, train_loop
from pixelarter.training.structural_loss import StructuralPixelartLoss, srgb_to_oklab


def _write_sample_image(root: Path) -> None:
    data = root / "data"
    data.mkdir()
    grid = np.arange(41 * 47 * 3, dtype=np.uint16).reshape(41, 47, 3)
    Image.fromarray((grid % 251).astype(np.uint8)).save(data / "target.png")


def _write_cfg(root: Path, *, epochs: int = 1, run: str = "run", loss: str = "structural_v1") -> Path:
    path = root / f"{run}.yaml"
    cfg = {
        "dataset": {"data_dir": str(root / "data"), "epoch_length": 4, "input_size": 32, "target_size": 16},
        "dataloader": {"batch_size": 2, "num_workers": 0},
        "model": {"name": "residual_cnn", "base_channels": 8, "num_blocks": 2, "head_type": "rgb"},
        "training": {"device": "cpu", "epochs": epochs, "save_dir": str(root / run), "loss": loss, "seed": 42},
    }
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_structural_loss_pupil_invariants():
    """Verify DOK's 3 authorial single-pixel rules: exact=0, erased>0, added_dot>0, blurred step->pupil."""
    loss_fn = StructuralPixelartLoss()
    cheek_color = torch.tensor([0.92, 0.76, 0.64]).view(1, 3, 1, 1)
    pupil_red = torch.tensor([0.85, 0.12, 0.15])

    cheek_only = cheek_color.expand(1, 3, 16, 16).clone()
    target_with_pupil = cheek_only.clone()
    target_with_pupil[0, :, 8, 8] = pupil_red

    # 1. Exact target match with unique 1px red pupil: strictly zero loss and zero gradient.
    exact_pred = target_with_pupil.clone().requires_grad_(True)
    exact_loss, exact_comps = loss_fn.forward_with_components(exact_pred, target_with_pupil)
    exact_loss.backward()
    assert exact_loss.item() == pytest.approx(0.0, abs=1e-9)
    assert exact_comps["pixel"] == pytest.approx(0.0, abs=1e-9)
    assert exact_comps["pair"] == pytest.approx(0.0, abs=1e-9)
    assert exact_comps["pal"] == pytest.approx(0.0, abs=1e-9)
    assert torch.isfinite(exact_pred.grad).all()
    assert exact_pred.grad.abs().max().item() == pytest.approx(0.0, abs=1e-9)

    # 2. Erased pupil on cheek: strictly positive pixel and pairwise penalties.
    erased_loss, erased_comps = loss_fn.forward_with_components(cheek_only.clone(), target_with_pupil)
    assert erased_loss.item() > 0.01
    assert erased_comps["pixel"] > 0.0
    assert erased_comps["pair"] > 0.0

    # 3. Spurious dot added onto a uniform cheek: strictly positive pixel, pairwise, and palette penalties.
    spurious_loss, spurious_comps = loss_fn.forward_with_components(target_with_pupil.clone(), cheek_only)
    assert spurious_loss.item() > 0.005
    assert spurious_comps["pixel"] > 0.0
    assert spurious_comps["pair"] > 0.0
    assert spurious_comps["pal"] > 0.0

    # 4. Blurred 1px pupil (75% cheek + 25% red): negative gradient points toward red pupil, not cheek.
    blurred = target_with_pupil.clone()
    blurred[0, :, 8, 8] = 0.75 * cheek_only[0, :, 8, 8] + 0.25 * pupil_red
    blurred.requires_grad_(True)
    blur_loss = loss_fn(blurred, target_with_pupil)
    blur_loss.backward()
    step_dir = -blurred.grad[0, :, 8, 8]
    desired_dir = pupil_red - blurred.detach()[0, :, 8, 8]
    cos_sim = F.cosine_similarity(step_dir.unsqueeze(0), desired_dir.unsqueeze(0)).item()
    assert cos_sim > 0.90


def test_oklab_gradients_finite_at_black_and_unconstrained_overshoots():
    x = torch.tensor(
        [[-0.25, -0.05, 0.0], [0.0, 0.0, 0.0], [0.04045, 0.5, 0.2], [1.25, 1.05, 1.0]],
        requires_grad=True,
    )
    ok = srgb_to_oklab(x)
    ok.sum().backward()
    assert torch.isfinite(ok).all()
    assert torch.isfinite(x.grad).all()
    # Gradient at pure black [0, 0, 0] must not vanish.
    assert x.grad[1].abs().sum().item() > 1.0


def test_structural_loss_suppresses_alien_midtone_under_uncertainty():
    loss_fn = StructuralPixelartLoss()
    color_a = torch.tensor([0.10, 0.12, 0.20]).view(1, 3, 1, 1).expand(1, 3, 8, 8).clone()
    color_b = torch.tensor([0.90, 0.86, 0.24]).view(1, 3, 1, 1).expand(1, 3, 8, 8).clone()
    alien_mid = torch.tensor([0.48, 0.47, 0.22])
    palette = torch.stack(
        [torch.tensor([0.10, 0.12, 0.20]), torch.tensor([0.90, 0.86, 0.24]), alien_mid]
    )

    yhat = torch.full((1, 3, 8, 8), 0.5, requires_grad=True)
    opt = torch.optim.Adam([yhat], lr=0.03)
    for _ in range(250):
        opt.zero_grad()
        loss = 0.60 * loss_fn(yhat, color_a) + 0.40 * loss_fn(yhat, color_b)
        loss.backward()
        opt.step()

    center_rgb = yhat.detach()[0, :, 4, 4]
    nearest = (center_rgb.unsqueeze(0) - palette).square().sum(dim=-1).argmin().item()
    assert nearest == 0


def test_training_timing_telemetry_and_resume(tmp_path):
    _write_sample_image(tmp_path)
    cfg1_path = _write_cfg(tmp_path, epochs=1, run="struct_run", loss="structural_v1")
    train_loop(load_config(str(cfg1_path)))

    run_dir = tmp_path / "struct_run"
    ckpt_path = run_dir / "latest_model.pth"
    metrics_path = run_dir / TRAINING_METRICS_FILE
    assert ckpt_path.is_file()
    assert metrics_path.is_file()

    ckpt1 = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    metrics1 = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert ckpt1["timing"] == metrics1
    assert metrics1["epochs_completed"] == 1
    assert metrics1["epochs_ran_this_session"] == 1
    assert metrics1["loss_function"] == "structural_v1"
    assert metrics1["session_train_seconds"] >= 0.0
    assert metrics1["cumulative_train_seconds"] >= metrics1["session_train_seconds"]
    assert metrics1["samples_per_second"] > 0.0
    assert set(metrics1["last_loss_components"].keys()) == {"pixel", "pair", "pal", "mse"}
    assert len(metrics1["epoch_history"]) == 1

    # Resume to epoch 2 and verify cumulative timing & history append cleanly.
    cfg2_path = _write_cfg(tmp_path, epochs=2, run="struct_run", loss="structural_v1")
    train_loop(load_config(str(cfg2_path)), resume_from=ckpt_path)
    ckpt2 = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    metrics2 = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert ckpt2["timing"] == metrics2
    assert metrics2["epochs_completed"] == 2
    assert metrics2["resumed_from_epoch"] == 1
    assert metrics2["epochs_ran_this_session"] == 1
    assert metrics2["cumulative_train_seconds"] >= metrics1["cumulative_train_seconds"]
    assert [e["epoch"] for e in metrics2["epoch_history"]] == [1, 2]


def test_replace_with_retry_allow_and_deny(tmp_path, monkeypatch):
    """Two-sided ALLOW/DENY test for transient vs permanent Windows PermissionError on replace."""
    src = tmp_path / "staged.pth"
    dst = tmp_path / "latest_model.pth"
    src.write_bytes(b"new-checkpoint")
    dst.write_bytes(b"old-checkpoint")

    real_replace = Path.replace
    attempts = {"count": 0}

    def flaky_replace(self: Path, target: Path):
        attempts["count"] += 1
        if attempts["count"] <= 2:
            raise PermissionError(13, "Transient file lock")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", flaky_replace)
    _replace_with_retry(src, dst, retries=4, base_delay=0.001)
    assert attempts["count"] == 3
    assert dst.read_bytes() == b"new-checkpoint"

    # DENY / persistent lock: must raise PermissionError and leave existing dst intact.
    src2 = tmp_path / "staged2.pth"
    src2.write_bytes(b"blocked-checkpoint")

    def always_locked(self: Path, target: Path):
        raise PermissionError(13, "Permanent file lock")

    monkeypatch.setattr(Path, "replace", always_locked)
    with pytest.raises(PermissionError):
        _replace_with_retry(src2, dst, retries=2, base_delay=0.001)
    assert dst.read_bytes() == b"new-checkpoint"
