"""Stage 8.5 mask, loss, and isolation from legacy/self-refinement training."""

import json
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from pixelarter.config import TrainingConfig, load_config
from pixelarter.data.pseudo_pixelart import apply_systemic_contour_defects
from pixelarter.inference.checkpoint import load_checkpoint, load_model
from pixelarter.models.factory import build_model
from pixelarter.training import loop
from pixelarter.training.structural_loss import preservation_loss, preservation_map

CONFIG = "configs/unified_palette_stage85_train.yaml"


def test_contour_draws_follow_the_training_rng_and_explicit_lab_rng():
    y, x = np.indices((64, 64))
    art = np.zeros((64, 64, 3), dtype=np.uint8)
    art[x > y] = 180
    saved = random.getstate()
    try:
        random.seed(42)
        a = apply_systemic_contour_defects(art)
        random.seed(42)
        b = apply_systemic_contour_defects(art)
        assert np.any(a != art)
        np.testing.assert_array_equal(a, b)
        before = random.getstate()
        lab = apply_systemic_contour_defects(art, np.random.default_rng(7))
        assert before == random.getstate()
        np.testing.assert_array_equal(
            lab, apply_systemic_contour_defects(art, np.random.default_rng(7))
        )
    finally:
        random.setstate(saved)


def test_map_uses_exact_rgb_and_protects_intact_neighbors_without_stacking():
    target = torch.ones(1, 3, 7, 7)
    target[0, 2, 2, 2] = 254 / 255  # one LSB, isolated
    target[0, 2, 4, 4] = target[0, 2, 5, 5] = 254 / 255  # diagonal pair
    target[0, 1, 0, 6] = 0  # crop boundary, isolation undetermined
    source = target.clone()
    source[0, 0, 3, 3] = 254 / 255
    source[0, 2, 0, 0] -= 0.1 / 255  # rounds back to the same RGB
    source.requires_grad_()
    target.requires_grad_()
    weights = preservation_map(source, target, 2.0)
    expected = torch.ones(1, 1, 7, 7)
    expected[:, :, 2:5, 2:5] = 2
    expected[:, :, 2, 2] = 3
    expected[:, :, 3, 3] = 0
    torch.testing.assert_close(weights, expected)
    soft = preservation_map(source, target, 0.3)
    torch.testing.assert_close(soft, torch.where(expected == 2, 0.3, expected))
    assert not weights.requires_grad

    pred = (target.detach() - 0.1).requires_grad_()
    loss = preservation_loss(pred, target, weights)
    loss.backward()
    torch.testing.assert_close(pred.grad, -expected.expand_as(pred) / pred.numel())
    assert source.grad is None and target.grad is None


def test_preservation_zero_on_correct_output_and_fully_changed_batch():
    t = torch.zeros(2, 3, 4, 3)
    for x, y in ((t, t), (t + 1 / 255, t + 0.2)):
        p = y.clone().requires_grad_()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = preservation_loss(p, t, preservation_map(x, t, 2.0))
        loss.backward()
        assert loss.item() == 0.0
        assert torch.count_nonzero(p.grad) == 0


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, "1", True, None])
def test_weight_validation(value):
    with pytest.raises(ValueError, match="preservation_weight"):
        TrainingConfig(preservation_weight=value)


def test_recipe_and_legacy_resume():
    cfg = load_config(CONFIG)
    old = load_config("configs/unified_palette_stage84_train.yaml")
    assert old.training.preservation_weight == 0
    assert cfg.model == old.model and cfg.degradation == old.degradation
    assert cfg.dataset == old.dataset and cfg.dataloader == old.dataloader
    assert cfg.training.epochs == cfg.training.lr_decay_end_epoch == 8
    assert cfg.training.preservation_weight == 0.15
    assert cfg.training.preservation_ring_mult == 2.0
    assert cfg.training.save_dir != old.training.save_dir
    with pytest.raises(ValueError, match="preservation_weight"):
        replace(cfg, model=replace(cfg.model, name="residual_cnn"))
    with pytest.raises(ValueError, match="preservation_weight"):
        replace(cfg, training=replace(cfg.training, loss="mse"))
    loop._validate_resume_schedule({}, TrainingConfig(), 1)
    with pytest.raises(ValueError, match="preservation_weight"):
        loop._validate_resume_schedule({}, cfg.training, 1)


def test_ablation_arms_only_change_the_penalty_and_output_path():
    base = load_config(CONFIG)
    for arm, weight, mult in (("control", 0.0, 1.0), ("strong", 0.15, 2.0), ("soft", 0.15, 0.3)):
        trial = base.with_preservation_arm(arm)
        assert trial.training == replace(
            base.training,
            preservation_weight=weight,
            preservation_ring_mult=mult,
            save_dir=str(Path("runs") / f"unified_palette_stage85_{arm}"),
        )
        assert replace(trial, training=base.training) == base
    assert base == load_config(CONFIG)
    with pytest.raises(ValueError, match="preservation_weight"):
        load_config("configs/unified_palette_stage84_train.yaml").with_preservation_arm("strong")
    with pytest.raises(ValueError, match="known arm"):
        base.with_preservation_arm("unknown")


def test_training_from_unified_weights_and_resume(tmp_path: Path, monkeypatch):
    cfg = load_config(CONFIG)
    cfg.model.base_channels = 16
    cfg.model.num_blocks = 2
    cfg.dataset.data_dir = str(tmp_path)
    cfg.dataset.source_format = "raster"
    cfg.dataset.epoch_length = 4
    cfg.dataset.input_size = 32
    cfg.dataloader.batch_size = 1
    cfg.dataloader.num_workers = 0
    cfg.training.save_dir = str(tmp_path / "stage85")
    cfg.training.device = "cpu"
    cfg.training.epochs = 1
    cfg.degradation.enabled = False
    arr = np.zeros((40, 40, 3), dtype=np.uint8)
    arr[::2, ::2] = [10, 15, 120]
    Image.fromarray(arr).save(tmp_path / "image.png")
    parent = tmp_path / "stage84.pth"
    torch.save({"model_state_dict": build_model(cfg.model).state_dict(), "epoch": 54}, parent)
    penalties = []
    original = loop.preservation_loss

    def record(*args):
        value = original(*args)
        penalties.append(value.item())
        return value

    monkeypatch.setattr(loop, "preservation_loss", record)
    loop.train_loop(cfg, init_from=parent)
    saved = Path(cfg.training.save_dir) / loop.LATEST_CHECKPOINT
    model = load_model(saved, cfg.model, "cpu")
    assert set(model.state_dict()) == set(load_checkpoint(parent)["model_state_dict"])
    timing = json.loads((saved.parent / loop.TRAINING_METRICS_FILE).read_text())
    assert timing["preservation_weight"] == 0.15
    assert timing["recorded_skipped_updates"] == 0
    assert timing["recorded_gradient_steps"] == 4
    assert len(penalties) == 6  # output and stem on three steps, never on g(g(x))
    expected = (
        0.15 * (sum(penalties[::2]) + loop.UNIFIED_STEM_AUX_WEIGHT * sum(penalties[1::2])) / 4
    )
    assert expected > 0
    assert timing["last_loss_components"]["preservation"] == pytest.approx(expected)
    cfg.training.epochs = 2
    loop.train_loop(cfg, resume_from=saved)
    assert load_checkpoint(saved)["timing"]["recorded_gradient_steps"] == 8
    cfg.training.preservation_ring_mult = 0.3
    with pytest.raises(ValueError, match="preservation_ring_mult"):
        loop.train_loop(cfg, resume_from=saved)
    cfg.training.preservation_weight = 0
    with pytest.raises(ValueError, match="preservation_weight"):
        loop.train_loop(cfg, resume_from=saved)
