"""Phase 3 tests: Stage 10 Region-Aware Refiner architecture, warm-start parity, and GPU profiling."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from pixelarter.config import ModelConfig, load_config
from pixelarter.gpu_profile import trace as gpu_trace
from pixelarter.models.factory import build_model
from pixelarter.models.selective_refiner import SelectiveMultiScaleRefinerCNN


def test_stage10_yaml_config_and_param_budget():
    cfg = load_config(Path("configs/selective_refiner_stage10_train.yaml"))
    assert cfg.model.name == "selective_multiscale_refiner_cnn"
    assert cfg.model.base_channels == 224
    assert cfg.model.num_blocks == 24
    assert cfg.model.region_aware_context is True
    assert cfg.degradation.profile == "unified_art_v4"
    assert cfg.training.loss == "selective_refiner_v5"

    model = build_model(cfg.model)
    assert isinstance(model, SelectiveMultiScaleRefinerCNN)
    assert model.uses_region_aware_context is True
    params = sum(p.numel() for p in model.parameters())
    fp32_mb = params * 4 / (1024 * 1024)
    # Must remain comfortably under the 160 MB RunPod FP32 weights contract.
    assert 30_500_000 < params < 34_000_000
    assert fp32_mb < 140.0


def test_stage10_warm_start_from_stage9e_is_bit_exact_at_step_0():
    torch.manual_seed(17)
    m9e = SelectiveMultiScaleRefinerCNN(
        base_channels=32,
        num_blocks=4,
        curve_context_blocks=2,
        film_conditioning=True,
        region_aware_context=False,
        gradient_checkpointing=False,
    ).eval()
    m10 = SelectiveMultiScaleRefinerCNN(
        base_channels=32,
        num_blocks=4,
        curve_context_blocks=2,
        film_conditioning=True,
        region_aware_context=True,
        gradient_checkpointing=False,
    ).eval()

    # Warm-start Stage 10 from Stage 9E state_dict with strict=True via pre-hook backfill.
    m10.load_state_dict(m9e.state_dict(), strict=True)

    # Cover both mod-8 residues where (-h)%4 == (-h)%8 (53x71, 64x64)
    # and mod-8 residues 1..4 where naive mult=8 padding diverges from Stage 9E.
    for h, w in ((53, 71), (52, 68), (49, 65), (50, 66), (51, 67), (64, 64)):
        f_raw = torch.rand(2, 3, h, w)
        src = torch.rand(2, 3, h, w)
        vis = torch.ones(2, 1, h, w)
        with torch.no_grad():
            c9, l9, p9 = m9e.forward_train_aux(
                f_raw, source_rgb=src, visible_mask=vis, refine_mode=0.0
            )
            c10, l10, p10 = m10.forward_train_aux(
                f_raw, source_rgb=src, visible_mask=vis, refine_mode=0.0
            )
        assert torch.allclose(c9, c10, atol=1e-6), f"comp mismatch at {h}x{w}"
        assert torch.allclose(l9, l10, atol=1e-6), f"logits mismatch at {h}x{w}"
        assert torch.allclose(p9, p10, atol=1e-6), f"prop mismatch at {h}x{w}"


def test_stage10_forward_backward_gradient_flow_and_non_mult8_canvas():
    torch.manual_seed(23)
    m10 = SelectiveMultiScaleRefinerCNN(
        base_channels=32,
        num_blocks=4,
        curve_context_blocks=2,
        film_conditioning=True,
        region_aware_context=True,
        gradient_checkpointing=False,
    ).train()

    f_raw = torch.rand(2, 3, 45, 59)
    src = torch.rand(2, 3, 45, 59)
    vis = torch.ones(2, 1, 45, 59)
    comp, logits, prop = m10.forward_train_aux(
        f_raw, source_rgb=src, visible_mask=vis, refine_mode=0.0
    )
    loss = comp.mean() + logits.mean() + prop.mean()
    loss.backward()

    # Zero-init projections must receive non-zero gradients so Stage 10 learns immediately.
    assert m10.up_eighth_proj is not None
    assert m10.up_eighth_proj.weight.grad is not None
    assert float(m10.up_eighth_proj.weight.grad.abs().max()) > 0.0
    assert m10.region_boundary_gate is not None
    assert m10.region_boundary_gate.net[-1].weight.grad is not None
    assert float(m10.region_boundary_gate.net[-1].weight.grad.abs().max()) > 0.0


def test_stage10_deny_invalid_config_and_preserve_stage9e_default():
    with pytest.raises(ValueError, match="region_aware_context"):
        ModelConfig(
            name="selective_multiscale_refiner_cnn",
            base_channels=32,
            num_blocks=4,
            region_aware_context="yes",  # type: ignore[arg-type]
        )

    m_default = build_model(
        ModelConfig(name="selective_multiscale_refiner_cnn", base_channels=32, num_blocks=4)
    )
    assert isinstance(m_default, SelectiveMultiScaleRefinerCNN)
    assert m_default.uses_region_aware_context is False
    assert not any(k.startswith("region_attn.") for k in m_default.state_dict())


def test_stage10_gpu_profile_trace_supported():
    cfg = load_config(Path("configs/selective_refiner_stage10_train.yaml"))
    small_mc = ModelConfig(
        name=cfg.model.name,
        base_channels=64,
        num_blocks=8,
        curve_context_blocks=2,
        film_conditioning=True,
        region_aware_context=True,
    )
    for mode in ("full", "partial", "off"):
        info = gpu_trace(small_mc, batch=2, size=64, mode=mode)
        assert info["savedBytes"] > 0
        assert len(info["groups"]) > 0


def test_stage10_warmstart_yaml_and_differential_lr_groups(tmp_path: Path):
    from pixelarter.training.loop import (
        _apply_init_weights,
        _build_optimizer,
        _update_epoch_lr,
    )

    cfg = load_config(Path("configs/selective_refiner_stage10_warmstart_train.yaml"))
    assert cfg.training.epochs == 24
    assert cfg.training.lr == pytest.approx(1.5e-4)
    assert cfg.training.stem_lr_mult == pytest.approx(0.2)
    assert cfg.model.region_aware_context is True
    assert cfg.degradation.profile == "unified_art_v4"

    m9e = SelectiveMultiScaleRefinerCNN(
        base_channels=32,
        num_blocks=4,
        curve_context_blocks=2,
        film_conditioning=True,
        region_aware_context=False,
        gradient_checkpointing=False,
    )
    m10 = SelectiveMultiScaleRefinerCNN(
        base_channels=32,
        num_blocks=4,
        curve_context_blocks=2,
        film_conditioning=True,
        region_aware_context=True,
        gradient_checkpointing=False,
    )
    ckpt_path = tmp_path / "stage9e_mock.pt"
    torch.save({"model_state_dict": m9e.state_dict()}, ckpt_path)
    _apply_init_weights(m10, ckpt_path)

    # Single group when stem_lr_mult is None.
    trainable = [param for param in m10.parameters() if param.requires_grad]
    opt_single = _build_optimizer(m10, trainable, cfg.training.lr, stem_lr_mult=None)
    assert len(opt_single.param_groups) == 1
    assert len(opt_single.param_groups[0]["params"]) == len(trainable)

    # Two groups when stem_lr_mult=0.2, covering all trainable params with exact 5x LR ratio.
    opt_diff = _build_optimizer(m10, trainable, cfg.training.lr, stem_lr_mult=cfg.training.stem_lr_mult)
    assert len(opt_diff.param_groups) == 2
    assert opt_diff.param_groups[0]["group_name"] == "region_and_heads"
    assert opt_diff.param_groups[1]["group_name"] == "backbone"
    total_grouped = sum(len(g["params"]) for g in opt_diff.param_groups)
    assert total_grouped == len(trainable)
    assert opt_diff.param_groups[0]["lr"] == pytest.approx(1.5e-4)
    assert opt_diff.param_groups[1]["lr"] == pytest.approx(3.0e-5)

    # Cosine schedule updates both groups while preserving exact 0.2 backbone ratio.
    lr_ep3 = _update_epoch_lr(m10, opt_diff, cfg.training, epoch_1b=3)
    assert lr_ep3 == pytest.approx(1.5e-4)
    assert opt_diff.param_groups[1]["lr"] == pytest.approx(lr_ep3 * 0.2)
    lr_ep12 = _update_epoch_lr(m10, opt_diff, cfg.training, epoch_1b=12)
    assert lr_ep12 < lr_ep3
    assert opt_diff.param_groups[1]["lr"] == pytest.approx(lr_ep12 * 0.2)
