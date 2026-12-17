"""Stage 9C heavy surgical Pass-2 refiner tests (160x16, selective_refiner_v3, v1/v2 parity)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from pixelarter.config import load_config
from pixelarter.data.single_pixel import isolated_single_pixel_mask
from pixelarter.models.factory import build_model
from pixelarter.models.selective_refiner import (
    SelectiveMultiScaleRefinerCNN,
    SelectiveRefinerLoss,
    _isolated_single_pixel_mask_torch,
)
from pixelarter.training.loop import _build_criterion, _build_selective_teacher_cache

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_stage9c_config_loads_and_wires_v3_criterion() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "selective_refiner_stage9c_train.yaml")
    assert cfg.model.name == "selective_multiscale_refiner_cnn"
    assert cfg.model.base_channels == 160
    assert cfg.model.num_blocks == 16
    assert cfg.training.epochs == 48
    assert cfg.training.loss == "selective_refiner_v3"
    assert cfg.training.warmup_epochs == 2
    assert cfg.training.seed == 8903

    crit, structural = _build_criterion(cfg, torch.device("cpu"))
    assert structural is None
    assert isinstance(crit, SelectiveRefinerLoss)
    assert crit.gap_focal_boost == 3.0
    assert crit.false_gate_margin == 0.12
    assert crit.false_gate_margin_weight == 50.0
    assert crit.auth1px_proposal_weight == 1.25
    assert crit.auth1px_gate_weight == 1.0

    teacher = torch.nn.Identity()
    cache = _build_selective_teacher_cache(teacher, 64, 16, cfg, is_selective=True)
    assert cache.collect_protected_openings is True
    assert cache.stroke_gap_prob > 0.5


def test_isolated_single_pixel_mask_torch_matches_numpy_reference() -> None:
    rng = np.random.default_rng(9003)
    palette = np.array([[0, 0, 0], [255, 255, 255], [220, 40, 40], [40, 180, 90]], dtype=np.uint8)
    rgb = np.zeros((12, 12, 3), dtype=np.uint8)
    rgb[:] = palette[0]
    # Single isolated pixel in center
    rgb[5, 5] = palette[2]
    # 2-pixel pair (neither is isolated)
    rgb[2, 2] = palette[1]
    rgb[2, 3] = palette[1]
    # Diagonal neighbors (8-connected, so neither is isolated)
    rgb[8, 8] = palette[3]
    rgb[9, 9] = palette[3]
    # Border isolated pixel
    rgb[0, 11] = palette[2]
    vis = rng.random((12, 12)) > 0.15
    vis[5, 5] = True
    vis[5, 4] = True

    ref = isolated_single_pixel_mask(rgb, vis)
    t_rgb = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    t_vis = torch.from_numpy(vis).unsqueeze(0).unsqueeze(0).float()
    got = _isolated_single_pixel_mask_torch(t_rgb, t_vis).squeeze(0).squeeze(0).numpy() > 0.5
    assert np.array_equal(got, ref)


def test_v3_focal_gap_spine_and_auth1px_gradients() -> None:
    b, h, w = 1, 16, 16
    target = torch.zeros((b, 3, h, w), dtype=torch.float32)
    f_raw = torch.zeros_like(target)
    # Place a 4px gap error at row 4 and an isolated 1px authorial detail at (10, 10)
    target[:, 0, 4, 4:8] = 1.0
    target[:, 1, 10, 10] = 1.0
    gap_mask = torch.zeros((b, 1, h, w), dtype=torch.float32)
    gap_mask[:, :, 4, 4:8] = 1.0

    # Low confidence on mid-gap pixels (5, 6), high confidence on ends (4, 7)
    logits_base = torch.full((b, 1, h, w), -3.0)
    logits_base[:, :, 4, 4] = 3.0
    logits_base[:, :, 4, 7] = 3.0
    logits_base[:, :, 4, 5] = -0.2
    logits_base[:, :, 4, 6] = -0.2
    logits_base[:, :, 10, 10] = -1.0

    proposed = target.clone().requires_grad_(True)
    coarse = target.clone().requires_grad_(True)
    logits = logits_base.clone().requires_grad_(True)
    composed = f_raw + torch.sigmoid(logits) * (proposed - f_raw)

    loss_v3 = SelectiveRefinerLoss.v3()
    total, metrics = loss_v3(
        composed,
        logits,
        proposed,
        f_raw,
        target,
        coarse_rgb=coarse,
        gap_mask=gap_mask,
    )
    assert torch.isfinite(total)
    assert metrics["auth1px_f_error_pixels"] == 1.0
    assert metrics["gap_f_error_pixels"] == 4.0
    total.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    # Mid-gap sagging pixels must receive strictly larger negative logit gradient than high-confidence ends
    grad_mid = abs(float(logits.grad[0, 0, 4, 5].item()))
    grad_end = abs(float(logits.grad[0, 0, 4, 4].item()))
    assert grad_mid > grad_end * 5.0
    # Authorial 1px pixel must receive a strong gate gradient
    assert float(logits.grad[0, 0, 10, 10].item()) < -0.05


def test_stage9c_160x16_model_forward_backward_and_v2_parity() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "selective_refiner_stage9c_train.yaml")
    model = build_model(cfg.model)
    assert isinstance(model, SelectiveMultiScaleRefinerCNN)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params > 10_000_000  # strictly heavier than 96x8 (~2.6M)

    x = torch.rand((1, 3, 32, 32))
    src = torch.rand((1, 3, 32, 32))
    pal = torch.rand((1, 16, 3))
    comp, logits, prop, coarse = model.forward_train_aux(
        x, source_rgb=src, palette=pal, return_coarse=True
    )
    assert comp.shape == (1, 3, 32, 32)
    assert logits.shape == (1, 1, 32, 32)
    assert prop.shape == (1, 3, 32, 32)
    assert coarse.shape == (1, 3, 32, 32)

    # Verify v2 still works identically with zero auth1px/focal side-effects
    v2 = SelectiveRefinerLoss.v2()
    assert v2.gap_focal_boost == 0.0
    assert v2.auth1px_proposal_weight == 0.0
    assert v2.auth1px_gate_weight == 0.0
    loss_v2, m_v2 = v2(comp, logits, prop, x, x, coarse_rgb=coarse)
    assert torch.isfinite(loss_v2)
    assert "auth1px_f_error_pixels" not in m_v2
