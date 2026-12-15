"""Stage 8.7 recipe checks, without a dataset, checkpoint or optimizer."""

import hashlib
import json
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import pytest
import torch

from pixelarter.config import STROKE_ARMS, load_config
from pixelarter.training import loop

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "configs/unified_palette_stage87_train.yaml"


def test_fixed_gaps_recipe():
    cfg = load_config(RECIPE)
    t = cfg.training
    assert t.stroke_arm == "gaps"
    assert (t.stroke_loss_weight, t.stroke_protect_weight) == (0.0, 0.0)
    assert (t.preservation_weight, t.preservation_ring_mult) == (0.20, 2.0)
    assert t.loss == "structural_v7" and t.init_weights is None
    assert (t.seed, t.amp, t.epochs, t.warmup_epochs) == (8603, "bf16", 24, 1)
    assert (cfg.dataset.epoch_length, cfg.dataloader.batch_size) == (5000, 16)
    assert cfg.dataset.art_v4_pool_prob == 0.5
    rates = [loop.cosine_lr(t, epoch) for epoch in range(1, t.epochs + 1)]
    assert rates[0] == pytest.approx(8.25e-6)
    assert rates[1] == max(rates) == 1.5e-5
    assert rates[-1] == 1.5e-6
    assert all(a > b for a, b in pairwise(rates[1:]))


@pytest.mark.parametrize("arm", [a for a in ("select", *STROKE_ARMS) if a != "gaps"])
def test_stronger_preservation_rejects_other_stroke_arms(arm):
    cfg = load_config(RECIPE)
    with pytest.raises(ValueError, match="Stroke trials"):
        replace(cfg, training=replace(cfg.training, stroke_arm=arm))


def test_fixed_gaps_cannot_enable_extra_losses_or_reselect():
    cfg = load_config(RECIPE)
    with pytest.raises(ValueError):
        cfg.with_stroke_arm("control")
    with pytest.raises(ValueError):
        cfg.with_stroke_loss_weight(0.005)
    with pytest.raises(ValueError):
        cfg.with_stroke_protect_weight(0.01)
    for field, value in (
        ("preservation_weight", 0.21),
        ("preservation_ring_mult", 1.0),
    ):
        with pytest.raises(ValueError):
            replace(cfg, training=replace(cfg.training, **{field: value}))
    legacy = load_config(ROOT / "configs/unified_palette_stage86c_train.yaml")
    old = legacy.with_stroke_arm("gaps").with_stroke_loss_weight(0.03)
    assert old.training.preservation_weight == 0.15


def test_only_preservation_term_scales():
    cfg = load_config(RECIPE)
    t = cfg.training
    target = torch.zeros(1, 3, 16, 16)
    pred = torch.full_like(target, 0.25)
    source = target.clone()
    source[:, :, 5, 5] = 1.0

    def auxiliary(weight):
        metrics = {}
        value = loop._unified_rgb_auxiliary(
            torch.nn.L1Loss(),
            pred,
            pred,
            source,
            target,
            weight,
            t.preservation_ring_mult,
            metrics,
            stroke_loss_weight=t.stroke_loss_weight,
            stroke_protect_weight=t.stroke_protect_weight,
        )
        assert set(metrics) == {"preservation"}
        return value.item(), metrics["preservation"]

    total, preserve = auxiliary(t.preservation_weight)
    old_total, old_preserve = auxiliary(0.15)
    assert old_preserve > 0
    assert preserve == pytest.approx(old_preserve * 4 / 3)
    assert total - preserve == pytest.approx(old_total - old_preserve)


def test_stage87_manifest_tracks_one_fixed_recipe():
    manifest = json.loads((ROOT / "configs/experiments/stage87.json").read_text(encoding="utf-8"))
    assert ROOT / manifest["config"] == RECIPE
    assert hashlib.sha256(RECIPE.read_bytes()).hexdigest() == manifest["config_sha256"]
    previous = json.loads((ROOT / "configs/experiments/stage86c.json").read_text(encoding="utf-8"))
    for key in ("parent_sha256", "parent_bytes"):
        assert manifest[key] == previous[key]
    cfg = load_config(RECIPE)
    assert manifest["epochs"] == cfg.training.epochs
    (arm,) = manifest["arms"]
    assert manifest["match"] == []
    assert arm["name"] == "gaps0"
    assert arm["args"] == [
        "--stroke-loss-weight",
        "0.0",
        "--stroke-protect-weight",
        "0.0",
        "--save-dir",
        "run_gaps0",
    ]
    assert arm["output"] == "run_gaps0/latest_model.pth"


def test_fonts05_only_changes_sampling_and_paths():
    base = load_config(RECIPE)
    fonts = load_config(RECIPE.with_name("unified_palette_stage87_fonts05_train.yaml"))
    assert base.dataset.fonts_ui_pool_prob == 0.0
    assert fonts.dataset.fonts_ui_pool_prob == 0.05
    assert fonts.dataset.data_dir != base.dataset.data_dir
    assert fonts.training.save_dir != base.training.save_dir
    assert (
        replace(
            fonts,
            dataset=replace(fonts.dataset, data_dir=base.dataset.data_dir, fonts_ui_pool_prob=0),
            training=replace(fonts.training, save_dir=base.training.save_dir),
        )
        == base
    )


def test_fonts05_manifest_matches_the_control_arm_and_parent():
    folder = ROOT / "configs/experiments"
    control = json.loads((folder / "stage87.json").read_text(encoding="utf-8"))
    fonts = json.loads((folder / "stage87_fonts05.json").read_text(encoding="utf-8"))
    recipe = RECIPE.with_name("unified_palette_stage87_fonts05_train.yaml")
    assert ROOT / fonts["config"] == recipe
    assert hashlib.sha256(recipe.read_bytes()).hexdigest() == fonts["config_sha256"]
    assert {k for k in control if control[k] != fonts[k]} == {
        "config",
        "config_sha256",
        "pixelarter_ref",
    }
    assert control.keys() == fonts.keys()
