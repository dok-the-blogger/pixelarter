"""Tests for Stage 6: PolishedGatedCNN (s in [0, 1]), pseudo_pixelart_v1, structural_v3, warm-start, and Lab."""

from __future__ import annotations

import random
import time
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
    apply_broken_dither_and_chatter,
    apply_cluster_encroach,
    apply_l_doubles_and_jaggies,
    apply_muddy_banding,
    apply_pseudo_pixelart_defects,
)
from pixelarter.lab.cache import RawPredKey
from pixelarter.lab.registry import ModelEntry
from pixelarter.lab.runner import LabRunner, _load_torch_model
from pixelarter.models import (
    SUPPORTED_MODEL_NAMES,
    GatedResidualCNN,
    PolishedGatedCNN,
    build_model,
    canonical_model_name,
    is_polish_param_name,
)
from pixelarter.training.loop import cosine_lr, train_loop
from pixelarter.training.structural_loss import CraftStructuralPixelartLoss


def _make_nontrivial_stage5(base_channels: int = 16, num_blocks: int = 3) -> GatedResidualCNN:
    torch.manual_seed(2026)
    stage5 = GatedResidualCNN(base_channels=base_channels, num_blocks=num_blocks)
    with torch.no_grad():
        for p in stage5.parameters():
            p.normal_(0.0, 0.15)
    stage5.eval()
    return stage5


def test_polished_gated_cnn_factory_zero_init_and_bit_exact_s0_allow_deny() -> None:
    assert "polished_gated_cnn" in SUPPORTED_MODEL_NAMES
    assert canonical_model_name("polished_gated_cnn") == "polished_gated_cnn"

    stage5 = _make_nontrivial_stage5(base_channels=16, num_blocks=3)
    stage6 = build_model(ModelConfig(name="polished_gated_cnn", base_channels=16, num_blocks=3))
    assert isinstance(stage6, PolishedGatedCNN)

    # ALLOW: load Stage 5 state_dict into PolishedGatedCNN base and freeze base weights.
    stage6.load_base_state_dict(stage5.state_dict(), freeze=True)
    for name, p in stage6.named_parameters():
        assert p.requires_grad is is_polish_param_name(name)

    stage6.eval()
    x = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        y5 = stage5(x)
        # Before training (zero-init polish outputs), even s=1.0 equals Stage 5 verbatim.
        y6_init = stage6(x, polish_strength=1.0)
    assert torch.equal(y6_init, y5)

    # Randomize polish_* weights (simulating post-training) and verify s=0.0 STILL reproduces Stage 5 bit-for-bit!
    with torch.no_grad():
        for name, p in stage6.named_parameters():
            if is_polish_param_name(name):
                p.normal_(0.0, 0.25)
        y6_s0_float = stage6(x, polish_strength=0.0)
        y6_s0_tensor = stage6(x, polish_strength=torch.zeros(2, 1, 1, 1))
        y6_s1 = stage6(x, polish_strength=1.0)

    assert torch.equal(y6_s0_float, y5)
    assert torch.allclose(y6_s0_tensor, y5, atol=1e-7)
    assert not torch.allclose(y6_s1, y5, atol=1e-3)

    # DENY: mismatched depth or missing base key must be rejected explicitly.
    wrong_depth = _make_nontrivial_stage5(base_channels=16, num_blocks=2)
    with pytest.raises(ValueError, match="Incompatible Stage 5 base checkpoint"):
        stage6.load_base_state_dict(wrong_depth.state_dict())

    wrong_width = _make_nontrivial_stage5(base_channels=32, num_blocks=3)
    with pytest.raises(ValueError, match="Shape mismatch on base parameter"):
        stage6.load_base_state_dict(wrong_width.state_dict())


def test_polished_gated_cnn_step1_gradient_flows_to_polish_only() -> None:
    stage5 = _make_nontrivial_stage5(base_channels=16, num_blocks=3)
    stage6 = PolishedGatedCNN(base_channels=16, num_blocks=3)
    stage6.load_base_state_dict(stage5.state_dict(), freeze=True)
    stage6.train()

    x = torch.rand(2, 3, 32, 32)
    target = torch.rand(2, 3, 16, 16)
    loss_fn = CraftStructuralPixelartLoss()

    # Step 1: output projections (polish_conv2, polish_body_conv, polish_head, polish_stem.2) receive non-zero grads.
    out1 = stage6(x, polish_strength=1.0)[:, :, 8:24, 8:24]
    loss1 = loss_fn(out1, target)
    loss1.backward()

    for name, p in stage6.named_parameters():
        if not is_polish_param_name(name):
            assert p.grad is None
    assert stage6.polish_head.weight.grad is not None
    assert stage6.polish_head.weight.grad.abs().max().item() > 0.0
    assert stage6.blocks[0].polish_conv2.weight.grad is not None
    assert stage6.blocks[0].polish_conv2.weight.grad.abs().max().item() > 0.0


def _synthetic_pixelart_canvas() -> np.ndarray:
    """Create a 64x64 synthetic clean pixel-art patch with a 1px diagonal, 2x2 dither, edge, and 1px stars."""
    canvas = np.full((64, 64, 3), [28, 32, 52], dtype=np.uint8)
    # Crisp color block
    canvas[12:48, 28:56] = [210, 140, 80]
    # 2x2 checkerboard dithering band
    for y in range(20, 36):
        for x in range(20, 28):
            canvas[y, x] = [210, 140, 80] if (y + x) % 2 == 0 else [28, 32, 52]
    # Crisp 1px diagonal stroke
    for k in range(8, 52):
        canvas[k, k] = [240, 245, 250]
    # Isolated 1px high-contrast stars (must never be overwritten into oblivion!)
    stars = [(6, 50), (10, 18), (54, 12), (58, 44)]
    for sy, sx in stars:
        canvas[sy, sx] = [255, 40, 90]
    return canvas


def test_pseudo_pixelart_v1_operators_preserve_isolated_1px_and_modify_craft() -> None:
    canvas = _synthetic_pixelart_canvas()
    stars = [(6, 50), (10, 18), (54, 12), (58, 44)]
    random.seed(1234)

    for op in (
        apply_cluster_encroach,
        apply_l_doubles_and_jaggies,
        apply_muddy_banding,
        apply_broken_dither_and_chatter,
    ):
        corrupted = op(canvas)
        assert corrupted.shape == canvas.shape
        assert corrupted.dtype == np.uint8
        assert not np.array_equal(corrupted, canvas), f"{op.__name__} produced no change"
        for sy, sx in stars:
            assert tuple(corrupted[sy, sx]) == (255, 40, 90), f"{op.__name__} overwrote 1px star"

    cfg = DegradationConfig(enabled=True, profile="pseudo_pixelart_v1")
    pipe = DegradationPipeline(cfg)
    assert pipe.uses_sparse_replacements()
    assert pipe.uses_detail_oversampling()
    assert pipe.uses_reflect_mcu_context()

    pil_img = Image.fromarray(canvas, mode="RGB")
    t0 = time.perf_counter()
    changed_count = 0
    for _ in range(16):
        out = pipe.apply_local(pil_img)
        assert out.size == (64, 64)
        if not np.array_equal(np.asarray(out), canvas):
            changed_count += 1
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 16.0
    assert changed_count >= 10
    assert avg_ms < 80.0

    direct = np.asarray(apply_pseudo_pixelart_defects(pil_img))
    assert not np.array_equal(direct, canvas)


def test_structural_v3_zero_on_clean_and_penalizes_muddy_midpoint() -> None:
    loss_fn = CraftStructuralPixelartLoss()
    clean = torch.full((1, 3, 16, 16), 0.15)
    clean[:, :, 4:12, 8:] = 0.85
    # Single-pixel authorial highlight
    clean[:, :, 3, 3] = torch.tensor([0.98, 0.2, 0.3])

    pred_exact = clean.clone().requires_grad_(True)
    val, comps = loss_fn.forward_with_components(pred_exact, clean)
    val.backward()
    assert val.item() == pytest.approx(0.0, abs=1e-7)
    assert comps["pal"] == pytest.approx(0.0, abs=1e-7)
    assert pred_exact.grad is not None and pred_exact.grad.abs().max().item() == pytest.approx(
        0.0, abs=1e-6
    )

    # Out-of-palette muddy halftone on the boundary incurs strictly positive palette penalty.
    muddy = clean.clone()
    muddy[:, :, 4:12, 8] = 0.50
    _, muddy_comps = loss_fn.forward_with_components(muddy, clean)
    assert muddy_comps["pal"] > 0.0


def test_warmup_cosine_lr_and_warm_start_train_loop_preserves_frozen_base(tmp_path: Path) -> None:
    cfg = load_config("configs/polished_gated_stage6_train.yaml")
    assert cfg.model.name == "polished_gated_cnn"
    assert cfg.training.loss == "structural_v3"
    assert cfg.degradation.profile == "pseudo_pixelart_v1"
    assert cfg.training.warmup_epochs == 2

    lr1 = cosine_lr(cfg.training, 1)
    lr2 = cosine_lr(cfg.training, 2)
    lr3 = cosine_lr(cfg.training, 3)
    lr40 = cosine_lr(cfg.training, 40)
    assert cfg.training.min_lr < lr1 < lr2 < lr3 == pytest.approx(cfg.training.lr)
    assert lr40 == pytest.approx(cfg.training.min_lr)

    # Save a miniature Stage 5 checkpoint and run 2 epochs of Stage 6 warm-start fine-tuning.
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    Image.fromarray(_synthetic_pixelart_canvas(), mode="RGB").save(data_dir / "sample.png")

    stage5 = _make_nontrivial_stage5(base_channels=16, num_blocks=2)
    stage5_ckpt = tmp_path / "stage5.pth"
    torch.save({"model_state_dict": stage5.state_dict(), "epoch": 99}, stage5_ckpt)

    save_dir = tmp_path / "run_stage6"
    run_cfg = Config(
        dataset=DatasetConfig(
            data_dir=str(data_dir),
            input_size=32,
            target_size=16,
            epoch_length=8,
            source_format="raster",
        ),
        dataloader=DataLoaderConfig(
            batch_size=4,
            num_workers=0,
            pin_memory=False,
            persistent_workers=False,
            prefetch_factor=None,
        ),
        model=ModelConfig(name="polished_gated_cnn", base_channels=16, num_blocks=2),
        training=TrainingConfig(
            epochs=2,
            lr=2e-4,
            min_lr=1e-5,
            lr_schedule="cosine",
            warmup_epochs=1,
            lr_decay_start_epoch=1,
            lr_decay_end_epoch=2,
            loss="structural_v3",
            device="cpu",
            save_dir=str(save_dir),
            seed=7,
        ),
        degradation=DegradationConfig(enabled=True, profile="pseudo_pixelart_v1"),
    )

    with pytest.raises(ValueError, match="Cannot specify both resume_from and init_from"):
        train_loop(run_cfg, resume_from=stage5_ckpt, init_from=stage5_ckpt)

    train_loop(run_cfg, init_from=stage5_ckpt)
    saved = torch.load(save_dir / "latest_model.pth", map_location="cpu", weights_only=True)
    assert saved["epoch"] == 1
    assert saved["config"]["training"]["init_weights"] is None

    # Base Stage 5 tensors must remain bit-for-bit identical, while polish_* weights updated!
    s5_state = stage5.state_dict()
    s6_state = saved["model_state_dict"]
    polish_changed = False
    for k, v5 in s5_state.items():
        assert torch.equal(s6_state[k], v5), f"Frozen Stage 5 base key {k} mutated!"
    for k, v6 in s6_state.items():
        if is_polish_param_name(k) and v6.abs().max().item() > 0:
            polish_changed = True
    assert polish_changed


def test_lab_polish_strength_preserves_legacy_cache_and_separates_strengths(tmp_path: Path) -> None:
    k_legacy = RawPredKey(
        weights_sha256="abc123",
        input_rgb_sha256="def456",
        height=32,
        width=32,
        window=64,
        target=16,
    )
    # Verify exact backward-compatible SHA-256 formula when polish_strength is None.
    import hashlib
    import json

    expected_legacy = hashlib.sha256(
        json.dumps(
            {
                "weights_sha256": "abc123",
                "input_rgb_sha256": "def456",
                "height": 32,
                "width": 32,
                "window": 64,
                "target": 16,
                "infer_version": "lab-raw-v1",
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    assert k_legacy.digest == expected_legacy

    k_s0 = RawPredKey(
        weights_sha256="abc123",
        input_rgb_sha256="def456",
        height=32,
        width=32,
        window=64,
        target=16,
        polish_strength=0.0,
    )
    k_s1 = RawPredKey(
        weights_sha256="abc123",
        input_rgb_sha256="def456",
        height=32,
        width=32,
        window=64,
        target=16,
        polish_strength=1.0,
    )
    assert len({k_legacy.digest, k_s0.digest, k_s1.digest}) == 3

    # Verify LabRunner evaluates s=0.0 vs s=1.0 distinctly from a single weights.pth file.
    stage5 = _make_nontrivial_stage5(base_channels=16, num_blocks=2)
    stage6 = PolishedGatedCNN(base_channels=16, num_blocks=2)
    stage6.load_base_state_dict(stage5.state_dict(), freeze=True)
    with torch.no_grad():
        for name, p in stage6.named_parameters():
            if is_polish_param_name(name):
                p.normal_(0.0, 0.3)
    weights_file = tmp_path / "stage6_weights.pth"
    torch.save({"model_state_dict": stage6.state_dict()}, weights_file)

    e0 = ModelEntry(
        alias="stage6-s0",
        job_id="00000000-0000-4000-8000-000000000006",
        role="control",
        architecture="polished_gated_cnn",
        base_channels=16,
        num_blocks=2,
        input_size=32,
        target_size=16,
        weights_path=str(weights_file),
        polish_strength=0.0,
    )
    e1 = ModelEntry.from_dict({**e0.to_dict(), "alias": "stage6-s1", "polish_strength": 1.0})
    assert "polish_strength" not in ModelEntry.from_dict({**e0.to_dict(), "polish_strength": None}).to_dict()

    m0 = _load_torch_model(e0, "cpu")
    m1 = _load_torch_model(e1, "cpu")
    assert m0.default_polish_strength == pytest.approx(0.0)
    assert m1.default_polish_strength == pytest.approx(1.0)

    runner = LabRunner(tmp_path / "lab", device="cpu", batch_size=4)
    img = _synthetic_pixelart_canvas()[:32, :32]
    pal = np.array([[28, 32, 52], [210, 140, 80], [240, 245, 250], [255, 40, 90]], dtype=np.uint8)
    raw0, _ = runner.infer_cached(e0, img, pal)
    raw1, _ = runner.infer_cached(e1, img, pal)
    assert runner.model_forward_calls == 2
    assert not np.array_equal(raw0, raw1)
