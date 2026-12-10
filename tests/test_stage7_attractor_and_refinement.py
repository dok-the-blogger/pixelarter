"""Tests for Stage 7: anisotropic contour attractors, flat near-tone dust, Stage 6->7 warm-start, structural_v4, and 2-pass Self-Refinement."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from pixelarter.config import (
    Config,
    DataLoaderConfig,
    DatasetConfig,
    DegradationConfig,
    ModelConfig,
    TrainingConfig,
    load_config,
)
from pixelarter.data.degradations import DegradationPipeline
from pixelarter.data.pseudo_pixelart import (
    _pack_rgb,
    _same_8_neighbor_counts,
    apply_anisotropic_contour_attractor,
    apply_flat_fill_neartone_dust,
    apply_pseudo_pixelart_v2_defects,
)
from pixelarter.models import GatedResidualCNN, PolishedGatedCNN, is_polish_param_name
from pixelarter.training.loop import (
    LATEST_CHECKPOINT,
    TRAINING_METRICS_FILE,
    _build_second_pass_input,
    train_loop,
)
from pixelarter.training.structural_loss import (
    CraftFlatCoherentLoss,
    CraftStructuralPixelartLoss,
)


def _rich_stage7_canvas() -> tuple[np.ndarray, list[tuple[int, int]]]:
    """64x64 synthetic pixel-art work with curved contour, near-tone palette slots, dither, and 1px stars."""
    canvas = np.full((64, 64, 3), [215, 196, 178], dtype=np.uint8)
    # Close beige palette slot in lower-right region (Delta RGB = 1, 3, 5 -> L1 = 9)
    canvas[36:60, 34:60] = [214, 193, 173]
    # Curved dark hat/cloak silhouette arc
    yy, xx = np.mgrid[0:64, 0:64]
    arc = (yy - 32) ** 2 + (xx - 26) ** 2 <= 15**2
    canvas[arc] = [45, 54, 50]
    # High-contrast authorial 1px accents (stars / eye highlights) that MUST stay locked
    stars = [(5, 8), (9, 52), (55, 10), (30, 24), (48, 48)]
    for sy, sx in stars:
        canvas[sy, sx] = [255, 36, 92]
    return canvas, stars


def test_stage7_yaml_config_loads_cleanly() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(str(repo_root / "configs" / "polished_gated_stage7_train.yaml"))
    assert cfg.model.name == "polished_gated_cnn"
    assert cfg.model.base_channels == 128
    assert cfg.model.num_blocks == 16
    assert cfg.training.epochs == 32
    assert cfg.training.loss == "structural_v4"
    assert cfg.training.warmup_epochs == 2
    assert cfg.training.lr == pytest.approx(1.2e-4)
    assert cfg.degradation.profile == "pseudo_pixelart_v2"


def test_stage6_to_stage7_warm_start_preserves_trained_polish_weights_allow_deny() -> None:
    torch.manual_seed(77)
    stage5 = GatedResidualCNN(base_channels=16, num_blocks=3)
    with torch.no_grad():
        for p in stage5.parameters():
            p.normal_(0.0, 0.12)
    stage5.eval()

    stage6 = PolishedGatedCNN(base_channels=16, num_blocks=3)
    stage6.load_base_state_dict(stage5.state_dict(), freeze=True)
    with torch.no_grad():
        for name, p in stage6.named_parameters():
            if is_polish_param_name(name):
                p.normal_(0.0, 0.22)
    stage6.eval()

    # ALLOW: warm-starting Stage 7 from Stage 6 carries BOTH frozen Stage 5 base and trained polish_*!
    stage7 = PolishedGatedCNN(base_channels=16, num_blocks=3)
    stage7.load_base_state_dict(stage6.state_dict(), freeze=True)
    stage7.eval()

    for name, p in stage7.named_parameters():
        assert p.requires_grad is is_polish_param_name(name)

    x = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        y5 = stage5(x)
        y6 = stage6(x, polish_strength=1.0)
        y7_s1 = stage7(x, polish_strength=1.0)
        y7_s0 = stage7(x, polish_strength=0.0)
    assert torch.equal(y7_s1, y6)
    assert not torch.allclose(y7_s1, y5, atol=1e-3)
    assert torch.equal(y7_s0, y5)

    # DENY: malformed polish key or polish shape mismatch is rejected explicitly.
    bad_polish = dict(stage6.state_dict())
    bad_polish["polish_head.weight"] = torch.zeros(3, 8, 3, 3)
    with pytest.raises(ValueError, match="Shape mismatch on polish parameter"):
        stage7.load_base_state_dict(bad_polish)

    extra_polish = dict(stage6.state_dict())
    extra_polish["polish_extra_ghost.weight"] = torch.zeros(1)
    with pytest.raises(ValueError, match="Incompatible PolishedGatedCNN checkpoint"):
        stage7.load_base_state_dict(extra_polish)


def test_anisotropic_attractor_and_neartone_dust_respect_strict_1px_lock() -> None:
    random.seed(12345)
    np.random.seed(12345)
    canvas, stars = _rich_stage7_canvas()
    orig_locked = _same_8_neighbor_counts(_pack_rgb(canvas)) == 0
    for sy, sx in stars:
        assert orig_locked[sy, sx]

    changed_attractor = 0
    changed_dust = 0
    changed_v2 = 0
    for trial in range(25):
        random.seed(1000 + trial)
        a_out = apply_anisotropic_contour_attractor(canvas)
        d_out = apply_flat_fill_neartone_dust(canvas)
        v2_out = np.asarray(apply_pseudo_pixelart_v2_defects(Image.fromarray(canvas, mode="RGB")))

        # Every locked 1px detail MUST remain bit-exact across all Stage 7 operators!
        assert np.array_equal(a_out[orig_locked], canvas[orig_locked])
        assert np.array_equal(d_out[orig_locked], canvas[orig_locked])
        assert np.array_equal(v2_out[orig_locked], canvas[orig_locked])

        changed_attractor += int(not np.array_equal(a_out, canvas))
        changed_dust += int(not np.array_equal(d_out, canvas))
        changed_v2 += int(not np.array_equal(v2_out, canvas))

    assert changed_attractor >= 20
    assert changed_dust >= 20
    assert changed_v2 >= 23

    pipe = DegradationPipeline(DegradationConfig(enabled=True, profile="pseudo_pixelart_v2"))
    assert pipe.uses_detail_oversampling()
    assert pipe.uses_reflect_mcu_context()
    assert pipe.sparse_replacement_prob() == pytest.approx(0.06)
    img = Image.fromarray(canvas, mode="RGB")
    outs = [np.asarray(pipe.apply(img)) for _ in range(20)]
    assert all(o.shape == canvas.shape and o.dtype == np.uint8 for o in outs)
    assert any(not np.array_equal(o, canvas) for o in outs)


def test_craft_flat_coherent_loss_zero_on_clean_and_stronger_on_neartone_flat_dust() -> None:
    canvas, _ = _rich_stage7_canvas()
    tgt = (
        torch.from_numpy(canvas[:16, :16].copy())
        .permute(2, 0, 1)
        .unsqueeze(0)
        .float()
        .div(255.0)
    )
    loss_v3 = CraftStructuralPixelartLoss()
    loss_v4 = CraftFlatCoherentLoss()

    # Exact identity & zero-gradient invariant L(T, T) == 0, grad L(T, T) == 0 (even with 1px stars!)
    pred_clean = tgt.clone().requires_grad_(True)
    val_clean, comps_clean = loss_v4.forward_with_components(pred_clean, tgt)
    val_clean.backward()
    assert val_clean.item() == pytest.approx(0.0, abs=1e-7)
    assert pred_clean.grad is not None
    assert pred_clean.grad.abs().max().item() == pytest.approx(0.0, abs=1e-6)
    assert set(comps_clean.keys()) == {"pixel", "pair", "pal", "mse"}

    # Inject a subtle 3/255 near-tone dust speck inside the flat [215, 196, 178] background at (10, 10)
    dusty_v3 = tgt.clone()
    dusty_v3[0, :, 10, 10] = torch.tensor([214 / 255.0, 193 / 255.0, 173 / 255.0])
    dusty_v3.requires_grad_(True)
    loss_v3(dusty_v3, tgt).backward()

    dusty_v4 = dusty_v3.detach().clone().requires_grad_(True)
    val_v4, comps_v4 = loss_v4.forward_with_components(dusty_v4, tgt)
    val_v4.backward()

    assert set(comps_v4.keys()) == {"pixel", "pair", "pal", "mse"}
    assert dusty_v4.grad is not None and dusty_v3.grad is not None
    grad_v3_norm = dusty_v3.grad[0, :, 10, 10].norm().item()
    grad_v4_norm = dusty_v4.grad[0, :, 10, 10].norm().item()
    # structural_v4 applies a substantially stronger restoring gradient on subtle flat-fill dust!
    assert grad_v4_norm > grad_v3_norm * 1.35


def test_stage7_two_pass_self_refinement_train_loop_end_to_end(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    canvas, _ = _rich_stage7_canvas()
    Image.fromarray(canvas, mode="RGB").save(data_dir / "sample.png")

    # Save a Stage 6 parent checkpoint with non-zero polish weights
    parent_model = PolishedGatedCNN(base_channels=16, num_blocks=2)
    with torch.no_grad():
        for p in parent_model.parameters():
            p.normal_(0.0, 0.08)
    parent_ckpt = tmp_path / "stage6_parent.pth"
    torch.save({"model_state_dict": parent_model.state_dict()}, parent_ckpt)

    # Verify _build_second_pass_input produces discrete 8-bit values in [0, 1] with reflected rim
    x = torch.rand(2, 3, 32, 32)
    x2 = _build_second_pass_input(parent_model, x, use_amp=False, amp_dtype=None)
    assert x2.shape == x.shape
    scaled_255 = x2 * 255.0
    assert torch.allclose(scaled_255, scaled_255.round(), atol=1e-5)

    save_dir = tmp_path / "run_stage7"
    cfg = Config(
        dataset=DatasetConfig(
            data_dir=str(data_dir),
            input_size=32,
            target_size=16,
            epoch_length=16,
            source_format="raster",
        ),
        dataloader=DataLoaderConfig(
            batch_size=4,
            num_workers=0,
            persistent_workers=False,
            pin_memory=False,
            prefetch_factor=None,
        ),
        model=ModelConfig(name="polished_gated_cnn", base_channels=16, num_blocks=2),
        training=TrainingConfig(
            epochs=2,
            lr=1.2e-4,
            min_lr=1e-5,
            lr_schedule="cosine",
            warmup_epochs=1,
            lr_decay_start_epoch=1,
            lr_decay_end_epoch=2,
            loss="structural_v4",
            device="cpu",
            save_dir=str(save_dir),
            seed=42,
        ),
        degradation=DegradationConfig(enabled=True, profile="pseudo_pixelart_v2"),
    )

    # 16 samples / batch_size 4 = 4 steps per epoch -> step 4 triggers 2-pass Self-Refinement!
    train_loop(cfg, init_from=parent_ckpt)

    ckpt_path = save_dir / LATEST_CHECKPOINT
    metrics_path = save_dir / TRAINING_METRICS_FILE
    assert ckpt_path.is_file()
    assert metrics_path.is_file()

    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for name, val in parent_model.state_dict().items():
        if not is_polish_param_name(name):
            # Frozen Stage 5 base weights remain bit-exact!
            assert torch.equal(saved["model_state_dict"][name], val)

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["epochs_completed"] == 2
    assert metrics["loss_function"] == "structural_v4"
    assert set(metrics["last_loss_components"].keys()) == {"pixel", "pair", "pal", "mse"}
