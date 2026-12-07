"""Tests for Stage 4: ContextResidualCNN block-context architecture and near_pixelart_v3 profile."""

from __future__ import annotations

import io
import random
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image, ImageFilter

from pixelarter.calib45.evaluator import load_model as eval_load_model
from pixelarter.config import (
    Config,
    DataLoaderConfig,
    DatasetConfig,
    DegradationConfig,
    ModelConfig,
    TrainingConfig,
    load_config,
)
from pixelarter.data.dataset import PixelartDataset
from pixelarter.data.degradations import DegradationPipeline, _jpeg_with_phase, reflect_coords
from pixelarter.data.indexed import IndexedPixelartDataset
from pixelarter.formats.pixelart import save_pixelart
from pixelarter.inference.checkpoint import load_model
from pixelarter.inference.pipeline import restore_tiled
from pixelarter.models import ContextResidualCNN, ResidualCNN, build_model, canonical_model_name
from pixelarter.models.pixelart import PixelArtImage
from pixelarter.training.loop import (
    LATEST_CHECKPOINT,
    TRAINING_METRICS_FILE,
    _backward_and_step,
    train_loop,
)
from pixelarter.training.structural_loss import HybridStructuralPixelartLoss

ROOT = Path(__file__).resolve().parents[1]


def _jpeg_bytes(img: Image.Image, quality: int, subsampling: int) -> Image.Image:
    with io.BytesIO() as buf:
        img.save(buf, format="JPEG", quality=quality, subsampling=subsampling)
        buf.seek(0)
        with Image.open(buf) as dec:
            return dec.convert("RGB")


def test_context_residual_cnn_exact_identity_and_zero_structural_loss_at_init() -> None:
    model = build_model(
        ModelConfig(name="context_residual_cnn", base_channels=32, num_blocks=4, head_type="rgb")
    )
    assert isinstance(model, ContextResidualCNN)
    assert canonical_model_name("context_residual_cnn") == "context_residual_cnn"

    model.eval()
    x = torch.zeros(2, 3, 64, 64)
    x[:, :, 0::2, 0::2] = 0.85
    x[:, 0, 32, 32] = 0.97  # isolated 1px authorial highlight
    x[:, 1, 32, 32] = 0.04
    out = model(x)
    assert out.shape == x.shape
    torch.testing.assert_close(out, x, atol=0.0, rtol=0.0)

    loss_fn = HybridStructuralPixelartLoss()
    target = x[:, :, 24:40, 24:40].clone()
    model.train()
    pred = model(x)[:, :, 24:40, 24:40]
    loss, comps = loss_fn.forward_with_components(pred, target)
    assert loss.item() == pytest.approx(0.0, abs=1e-7)
    assert comps["mse"] == pytest.approx(0.0, abs=1e-7)


def test_context_residual_cnn_validation_palette_head_and_bf16_precision() -> None:
    with pytest.raises(ValueError, match="num_blocks"):
        ContextResidualCNN(num_blocks=0)
    with pytest.raises(ValueError, match="Unknown head_type"):
        ContextResidualCNN(head_type="invalid")
    with pytest.raises(ValueError, match="in_channels >= out_channels"):
        ContextResidualCNN(in_channels=2, out_channels=3, head_type="rgb")

    pal = ContextResidualCNN(
        base_channels=16, out_channels=12, num_blocks=3, head_type="palette_classification"
    )
    x = torch.randn(2, 3, 48, 48)
    assert pal(x).shape == (2, 12, 48, 48)

    rgb_net = ContextResidualCNN(base_channels=16, num_blocks=3, head_type="rgb").eval()
    clean = torch.full((1, 3, 64, 64), 37.0 / 255.0, dtype=torch.float32)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = rgb_net(clean)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, clean, atol=0.0, rtol=0.0)


def test_context_residual_cnn_outer_window_erf_dramatically_exceeds_plain_residual() -> None:
    torch.manual_seed(123)
    res = ResidualCNN(base_channels=32, num_blocks=8)
    torch.manual_seed(123)
    ctx = ContextResidualCNN(base_channels=32, num_blocks=8)
    nn.init.normal_(res.head.weight, std=0.02)
    nn.init.normal_(ctx.head.weight, std=0.02)

    base_inp = torch.rand(1, 3, 64, 64)
    x_res = base_inp.clone().requires_grad_(True)
    res(x_res)[0, :, 24:40, 24:40].sum().backward()
    g_res = x_res.grad.abs()
    ratio_res = g_res[0, :, 0:16, :].mean().item() / g_res[0, :, 24:40, :].mean().item()

    x_ctx = base_inp.clone().requires_grad_(True)
    ctx(x_ctx)[0, :, 24:40, 24:40].sum().backward()
    g_ctx = x_ctx.grad.abs()
    ratio_ctx = g_ctx[0, :, 0:16, :].mean().item() / g_ctx[0, :, 24:40, :].mean().item()

    assert ratio_ctx > ratio_res * 50.0


def test_context_residual_cnn_bounded_glu_gate_stays_finite_under_amplified_weights() -> None:
    """Regression test: 16 unnormalized blocks must stay finite when block weights grow >2x."""
    torch.manual_seed(42)
    net = ContextResidualCNN(base_channels=64, num_blocks=16)
    with torch.no_grad():
        for param in net.blocks.parameters():
            if param.ndim >= 2:
                param.mul_(2.25)
        nn.init.normal_(net.head.weight, std=0.05)

    x = torch.rand(2, 3, 64, 64)
    target = x[:, :, 24:40, 24:40].clone()
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = net(x)
    assert torch.isfinite(out).all()
    loss_fn = HybridStructuralPixelartLoss()
    loss, _ = loss_fn.forward_with_components(out[:, :, 24:40, 24:40], target)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_training_max_grad_norm_clips_outlier_and_skips_nonfinite_step() -> None:
    assert TrainingConfig().max_grad_norm == 1.0
    assert TrainingConfig(max_grad_norm=None).max_grad_norm is None
    for invalid in (0, -0.5, True, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max_grad_norm"):
            TrainingConfig(max_grad_norm=invalid)  # type: ignore[arg-type]

    # Positive (ALLOW) path: large finite gradient is clipped cleanly to max_grad_norm and steps.
    layer = nn.Linear(4, 2, bias=False)
    nn.init.constant_(layer.weight, 1.0)
    optimizer = torch.optim.Adam(layer.parameters(), lr=1e-2)
    x = torch.full((2, 4), 100.0)
    optimizer.zero_grad(set_to_none=True)
    loss = (layer(x) ** 2).sum()
    _backward_and_step(loss, layer, optimizer, scaler=None, max_grad_norm=0.5)
    assert layer.weight.grad is not None
    clipped_norm = torch.linalg.vector_norm(layer.weight.grad).item()
    assert clipped_norm == pytest.approx(0.5, rel=1e-4)
    assert torch.isfinite(layer.weight).all()
    assert not torch.allclose(layer.weight, torch.ones_like(layer.weight))

    # Protective (DENY) path: non-finite gradient step is skipped without poisoning weights/Adam.
    saved_weight = layer.weight.detach().clone()
    optimizer.zero_grad(set_to_none=True)
    bad_loss = (layer(torch.full((2, 4), float("inf"))) ** 2).sum()
    _backward_and_step(bad_loss, layer, optimizer, scaler=None, max_grad_norm=0.5)
    torch.testing.assert_close(layer.weight, saved_weight, atol=0.0, rtol=0.0)
    assert layer.weight.grad is None


@pytest.mark.parametrize(
    ("draws", "operation", "expected_sub", "use_shifted_phase"),
    [
        ([0.0], "clean", None, False),
        ([0.11999], "clean", None, False),
        ([0.12], "blur", None, False),
        ([0.31999], "blur", None, False),
        ([0.32, 0.20, 0.90], "jpeg", 2, False),
        ([0.57999, 0.80, 0.10], "jpeg", 0, True),
        ([0.58, 0.40, 0.80], "compound", 2, False),
        ([0.99999, 0.90, 0.05], "compound", 0, True),
    ],
)
def test_near_pixelart_v3_selects_expected_local_operations_and_phase(
    monkeypatch: pytest.MonkeyPatch,
    draws: list[float],
    operation: str,
    expected_sub: int | None,
    use_shifted_phase: bool,
) -> None:
    pixels = np.arange(32 * 32 * 3, dtype=np.uint16).reshape(32, 32, 3)
    image = Image.fromarray(((pixels * 17) % 251).astype(np.uint8))
    pipeline = DegradationPipeline(DegradationConfig(profile="near_pixelart_v3"))
    assert pipeline.uses_reflect_mcu_context()
    assert pipeline.uses_detail_oversampling()
    assert pipeline.uses_sparse_replacements()
    assert pipeline.sparse_replacement_prob() == pytest.approx(0.08)

    draw_iter = iter(draws)
    monkeypatch.setattr(random, "random", lambda: next(draw_iter))

    def fake_uniform(low: float, high: float) -> float:
        if operation == "blur":
            assert (low, high) == (0.40, 0.95)
            return 0.60
        assert operation == "compound"
        assert (low, high) == (0.35, 0.85)
        return 0.50

    int_calls: list[tuple[int, int]] = []

    def fake_randint(low: int, high: int) -> int:
        int_calls.append((low, high))
        if (low, high) == (0, 15):
            return 5 if len(int_calls) % 2 == 0 else 3
        if operation == "jpeg":
            assert (low, high) == (50, 85)
            return 70
        assert operation == "compound"
        assert (low, high) == (52, 82)
        return 70

    monkeypatch.setattr(random, "uniform", fake_uniform)
    monkeypatch.setattr(random, "randint", fake_randint)

    result = pipeline.apply_local(image)
    assert list(draw_iter) == []
    assert result.size == image.size

    phase = (5, 3) if use_shifted_phase else (0, 0)
    if operation == "clean":
        assert result is image
    elif operation == "blur":
        assert result.tobytes() == image.filter(ImageFilter.GaussianBlur(0.60)).tobytes()
    elif operation == "jpeg":
        expected = _jpeg_with_phase(image, 70, subsampling=expected_sub, phase=phase)
        assert result.tobytes() == expected.tobytes()
        if use_shifted_phase:
            unshifted = _jpeg_bytes(image, 70, expected_sub)
            assert result.tobytes() != unshifted.tobytes()
    else:
        blurred = image.filter(ImageFilter.GaussianBlur(0.50))
        expected = _jpeg_with_phase(blurred, 70, subsampling=expected_sub, phase=phase)
        assert result.tobytes() == expected.tobytes()


@pytest.mark.parametrize(
    ("height", "width", "transparent"),
    [(16, 16, 1), (24, 36, 2), (64, 80, None), (160, 160, None)],
)
def test_near_pixelart_v3_mcu_subwindow_matches_full_work_degradation_and_reflect_padding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    height: int,
    width: int,
    transparent: int | None,
) -> None:
    rng = np.random.default_rng(height * 100 + width)
    palette = ["#182438", "#e85030", "#48b870", "#f0d878", "#7060c8", "#f8f8f8"]
    indices = rng.integers(0, len(palette), size=(height, width), dtype=np.int32)
    work_dir = tmp_path / f"w_{height}_{width}"
    work_dir.mkdir()
    art = PixelArtImage(width, height, "embedded", None, palette, transparent, indices)
    save_pixelart(art, str(work_dir / "scene.pixelart"))

    deg_cfg = DegradationConfig(profile="near_pixelart_v3")
    ds = IndexedPixelartDataset(
        DatasetConfig(data_dir=str(work_dir), input_size=64, target_size=16, epoch_length=4),
        deg_cfg,
    )
    # Force compound blur(0.5) + JPEG(70, 4:2:0) at natural whole-work (0, 0) MCU phase,
    # identical to calib45's blur05_jpeg70_420 case.
    monkeypatch.setattr(
        ds.pipeline,
        "apply_local",
        lambda img: _jpeg_bytes(img.filter(ImageFilter.GaussianBlur(0.5)), 70, 2),
    )
    monkeypatch.setattr(ds.pipeline, "sample_rescale_size", lambda size: None)
    monkeypatch.setattr(ds.pipeline, "sparse_replacement_prob", lambda: 0.0)
    monkeypatch.setattr(ds.pipeline, "uses_detail_oversampling", lambda: False)

    decoded = ds._cache.load(work_dir / "scene.pixelart")
    full_clean = decoded.rgb(decoded.indices.copy())
    full_deg = np.asarray(
        _jpeg_bytes(Image.fromarray(full_clean).filter(ImageFilter.GaussianBlur(0.5)), 70, 2)
    )

    test_origins = [(0, 0)]
    if height > 16 and width > 16:
        test_origins.extend([(7, 11), (height - 16, width - 16)])

    for oy, ox in test_origins:
        coords_iter = iter([oy, ox])
        monkeypatch.setattr(
            "pixelarter.data.indexed.randint",
            lambda lo, hi, it=coords_iter: next(it),
        )
        sample = ds[0]

        before = (64 - 16) // 2
        ry = reflect_coords(np.arange(64) + oy - before, height)
        rx = reflect_coords(np.arange(64) + ox - before, width)
        expected_in = torch.from_numpy(full_deg[np.ix_(ry, rx)]).permute(2, 0, 1).float() / 255.0
        expected_tgt = (
            torch.from_numpy(full_clean[np.ix_(ry[24:40], rx[24:40])]).permute(2, 0, 1).float()
            / 255.0
        )

        torch.testing.assert_close(sample["input_rgb"], expected_in, atol=0.0, rtol=0.0)
        torch.testing.assert_close(sample["target_rgb"], expected_tgt, atol=0.0, rtol=0.0)


def test_stage4_config_train_resume_restore_and_eval_loader_roundtrip(tmp_path: Path) -> None:
    cfg = load_config(str(ROOT / "configs" / "context_residual_stage4_train.yaml"))
    assert cfg.model.name == "context_residual_cnn"
    assert cfg.degradation.profile == "near_pixelart_v3"
    assert cfg.training.loss == "structural_v2"
    assert cfg.training.max_grad_norm == 1.0

    work_dir = tmp_path / "corpus"
    work_dir.mkdir()
    rows = (np.indices((24, 24)).sum(axis=0) % 3).astype(np.int32)
    rows[12, 12] = 3
    art = PixelArtImage(
        24, 24, "embedded", None, ["#203040", "#6080a0", "#c0d0e0", "#ff2020"], None, rows
    )
    save_pixelart(art, str(work_dir / "sample.pixelart"))

    run_dir = tmp_path / "run"
    small_cfg = Config(
        dataset=DatasetConfig(
            data_dir=str(work_dir),
            input_size=32,
            target_size=16,
            epoch_length=4,
            source_format="pixelart",
        ),
        dataloader=DataLoaderConfig(batch_size=2, num_workers=0, shuffle=False),
        model=ModelConfig(name="context_residual_cnn", base_channels=16, num_blocks=2),
        training=TrainingConfig(
            epochs=1,
            lr=5e-4,
            device="cpu",
            loss="structural_v2",
            save_dir=str(run_dir),
            seed=7,
            log_every_n_steps=1,
        ),
        degradation=DegradationConfig(profile="near_pixelart_v3"),
    )
    train_loop(small_cfg)
    ckpt_path = run_dir / LATEST_CHECKPOINT
    assert ckpt_path.exists()
    assert (run_dir / TRAINING_METRICS_FILE).exists()

    # Resume to epoch 2
    small_cfg.training.epochs = 2
    train_loop(small_cfg, resume_from=ckpt_path)

    # Restore via inference checkpoint loader & tiled pipeline
    restored_net = load_model(ckpt_path, small_cfg.model, "cpu")
    test_img = Image.new("RGB", (20, 18), (64, 96, 128))
    out_img = restore_tiled(restored_net, test_img, input_size=32, target_size=16, device="cpu")
    assert out_img.size == (20, 18)

    # Verify calib45 evaluator's load_model accepts context_residual_cnn without modifying calib45/
    eval_dir = tmp_path / "eval_work"
    eval_dir.mkdir()
    (eval_dir / "stage4.pth").write_bytes(ckpt_path.read_bytes())
    spec = {
        "key": "stage4",
        "model_name": "context_residual_cnn",
        "base_channels": 16,
        "num_blocks": 2,
        "input_size": 32,
        "target_size": 16,
        "epochs_completed": 2,
        "loss_function": "structural_v2",
    }
    eval_net, meta = eval_load_model(spec, eval_dir)
    assert isinstance(eval_net, ContextResidualCNN)
    assert meta["loss_function"] == "structural_v2"

    # Also exercise raster PixelartDataset path under near_pixelart_v3
    raster_dir = tmp_path / "rasters"
    raster_dir.mkdir()
    test_img.save(raster_dir / "r.png")
    rds = PixelartDataset(
        DatasetConfig(
            data_dir=str(raster_dir),
            input_size=32,
            target_size=16,
            epoch_length=4,
            source_format="raster",
        ),
        DegradationConfig(profile="near_pixelart_v3"),
    )
    rx, ry = rds[0]
    assert rx.shape == (3, 32, 32)
    assert ry.shape == (3, 16, 16)
