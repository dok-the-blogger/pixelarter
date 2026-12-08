"""Tests for Stage 5: GatedResidualCNN, fast_grid_downsample, near_pixelart_v4, and Lab compat."""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from pixelarter.config import (
    DegradationConfig,
    ModelConfig,
    load_config,
)
from pixelarter.data.degradations import (
    DegradationPipeline,
    _quasi_medoid_v4,
    fast_grid_downsample,
)
from pixelarter.inference.grid import sample_grid
from pixelarter.lab.registry import ModelEntry
from pixelarter.lab.runner import _load_torch_model
from pixelarter.models import (
    SUPPORTED_MODEL_NAMES,
    GatedResidualBlock,
    GatedResidualCNN,
    build_model,
    canonical_model_name,
)
from pixelarter.training.structural_loss import HybridStructuralPixelartLoss


def test_gated_residual_cnn_identity_init_and_factory() -> None:
    assert "gated_residual_cnn" in SUPPORTED_MODEL_NAMES
    assert canonical_model_name("gated_residual_cnn") == "gated_residual_cnn"

    cfg = ModelConfig(name="gated_residual_cnn", base_channels=32, num_blocks=4)
    model = build_model(cfg)
    assert isinstance(model, GatedResidualCNN)

    model.eval()
    x = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        out = model(x)
    assert torch.allclose(out, x, atol=1e-7)

    # Verify the initial gate value is centered at exact 1.0 (zero-initialized gate_expand).
    block = GatedResidualBlock(16)
    feat = torch.randn(1, 16, 16, 16)
    h = block.act(block.conv1(feat))
    ctx = torch.nn.functional.gelu(block.dw_block(h) + block.dw_mcu(h))
    gate = 2.0 * torch.sigmoid(block.gate_expand(torch.nn.functional.gelu(block.gate_reduce(ctx))))
    assert torch.allclose(gate, torch.ones_like(gate), atol=1e-7)


def test_gated_residual_cnn_bounded_stability_at_large_weight_scale() -> None:
    torch.manual_seed(123)
    model = GatedResidualCNN(base_channels=64, num_blocks=16)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2 and p.abs().max() > 0:
                p.mul_(3.5)
            elif p.abs().max() == 0:
                p.normal_(0.0, 0.5)

    x = torch.rand(2, 3, 64, 64, requires_grad=True)
    out = model(x)
    assert torch.isfinite(out).all()
    loss = out.square().mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for p in model.parameters():
        assert p.grad is None or torch.isfinite(p.grad).all()


@pytest.mark.parametrize("cell_size", [2, 3, 4, 5])
@pytest.mark.parametrize("method", ["medoid", "mean"])
def test_fast_grid_downsample_matches_sample_grid_bit_exact(cell_size: int, method: str) -> None:
    rng = np.random.default_rng(100 + cell_size)
    # Include both uniform cells and tied/noisy RGB blocks to exercise tie-break semantics.
    arr = rng.integers(0, 256, size=(12 * cell_size, 14 * cell_size, 3), dtype=np.uint8)
    arr[: 3 * cell_size, : 4 * cell_size] = [214, 193, 173]
    img = Image.fromarray(arr, mode="RGB")

    fast_rgb = np.asarray(fast_grid_downsample(img, cell_size, method=method))
    ref_rgba, _ = sample_grid(img, cell_size, method=method)
    ref_rgb = np.asarray(ref_rgba)[:, :, :3]
    assert np.array_equal(fast_rgb, ref_rgb)


def test_fast_grid_downsample_center_subwindow_8_to_4() -> None:
    rng = np.random.default_rng(77)
    arr = rng.integers(0, 256, size=(8 * 8, 10 * 8, 3), dtype=np.uint8)
    # Paint a known constant color in the central 4x4 of cell (0, 0) while outer ring is noisy.
    arr[2:6, 2:6] = [42, 128, 220]
    img = Image.fromarray(arr, mode="RGB")

    out = np.asarray(fast_grid_downsample(img, 8, method="medoid", sample_side=4))
    assert out.shape == (8, 10, 3)
    assert tuple(out[0, 0]) == (42, 128, 220)


def test_near_pixelart_v4_pipeline_flags_and_throughput() -> None:
    cfg = DegradationConfig(enabled=True, profile="near_pixelart_v4")
    pipe = DegradationPipeline(cfg)
    assert pipe.uses_sparse_replacements()
    assert pipe.sparse_replacement_prob() == pytest.approx(0.08)
    assert pipe.uses_detail_oversampling()
    assert pipe.uses_reflect_mcu_context()

    rng = np.random.default_rng(9)
    patch = Image.fromarray(rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8), mode="RGB")
    random.seed(42)

    t0 = time.perf_counter()
    for _ in range(12):
        out = _quasi_medoid_v4(patch)
        assert out.size == (64, 64)
        assert out.mode == "RGB"
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 12.0
    assert avg_ms < 80.0

    for _ in range(20):
        local_out = pipe.apply_local(patch)
        assert local_out.size == (64, 64)


def test_stage5_yaml_and_loss_pair_weight_and_lab_loader(tmp_path: Path) -> None:
    cfg = load_config("configs/gated_residual_stage5_train.yaml")
    assert cfg.model.name == "gated_residual_cnn"
    assert cfg.degradation.profile == "near_pixelart_v4"
    assert cfg.dataset.epoch_length == 5000

    loss_fn = HybridStructuralPixelartLoss()
    assert loss_fn.pair_weight == pytest.approx(0.09)
    clean = torch.full((1, 3, 16, 16), 0.75)
    clean[:, :, 8, 8] = torch.tensor([0.95, 0.1, 0.1])
    pred = clean.clone().requires_grad_(True)
    val, _ = loss_fn.forward_with_components(pred, clean)
    val.backward()
    assert val.item() == pytest.approx(0.0, abs=1e-7)
    assert pred.grad is not None and pred.grad.abs().max().item() == pytest.approx(0.0, abs=1e-6)

    # Verify Pixelarter Lab loads gated_residual_cnn checkpoints cleanly via ModelEntry.
    model = GatedResidualCNN(base_channels=16, num_blocks=2)
    weights_file = tmp_path / "weights.pth"
    torch.save({"model_state_dict": model.state_dict()}, weights_file)
    entry = ModelEntry(
        alias="stage5-gated-test",
        job_id="c366d809-128c-4016-8064-500000000100",
        role="candidate",
        architecture="gated_residual_cnn",
        base_channels=16,
        num_blocks=2,
        weights_path=str(weights_file),
    )
    loaded = _load_torch_model(entry, "cpu")
    assert isinstance(loaded, GatedResidualCNN)
