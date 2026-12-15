"""Tests for Stage 9 Pass-2 SelectiveMultiScaleRefinerCNN, loss, and LabRunner integration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from pixelarter.config import ModelConfig
from pixelarter.lab.registry import ModelEntry, ModelRegistry
from pixelarter.lab.runner import LabRunner
from pixelarter.models.factory import build_model
from pixelarter.models.selective_refiner import (
    SelectiveMultiScaleRefinerCNN,
    SelectiveRefinerLoss,
)


def _make_dither_and_stroke_canvas(height: int, width: int) -> np.ndarray:
    canvas = np.full((height, width, 3), 24, dtype=np.uint8)
    # 2x2 checkerboard dither block.
    yy, xx = np.indices((height, width))
    checker = ((yy + xx) % 2) == 0
    canvas[checker] = np.array([60, 90, 140], dtype=np.uint8)
    canvas[~checker] = np.array([96, 132, 188], dtype=np.uint8)
    # Crisp 1px horizontal & vertical outlines crossing 64px tile seams.
    canvas[63, :] = np.array([235, 220, 180], dtype=np.uint8)
    canvas[64, :] = np.array([15, 18, 22], dtype=np.uint8)
    canvas[:, 63] = np.array([235, 220, 180], dtype=np.uint8)
    canvas[:, 64] = np.array([15, 18, 22], dtype=np.uint8)
    return canvas


def test_factory_builds_selective_multiscale_refiner() -> None:
    model = build_model(
        ModelConfig(
            name="selective_multiscale_refiner_cnn",
            base_channels=32,
            num_blocks=4,
        )
    )
    assert isinstance(model, SelectiveMultiScaleRefinerCNN)
    assert model.accepts_source_rgb is True
    assert model.uses_global_canvas_palette is True


def test_exact_bitwise_equality_when_selector_rejects_full_canvas() -> None:
    torch.manual_seed(7)
    model = SelectiveMultiScaleRefinerCNN(base_channels=24, num_blocks=4, init_gate_bias=-4.0).eval()
    f_raw = _make_dither_and_stroke_canvas(160, 128)
    # Distinct corrupted input so x_corrupt - f_raw is strongly non-zero.
    x_corrupt = np.clip(f_raw.astype(np.int16) + 19, 0, 255).astype(np.uint8)
    visible = np.ones((160, 128), dtype=bool)
    visible[:12, :12] = False

    out = model.infer_full_canvas(
        f_raw,
        source_rgb=x_corrupt,
        visible_mask=visible,
        window=128,
        target=64,
        device="cpu",
        batch_size=4,
    )
    assert out.dtype == np.uint8
    assert out.shape == f_raw.shape
    assert np.array_equal(out, f_raw), "Rejected pixels must stay bit-for-bit equal to F_raw"


def test_invisible_pixels_never_modified_even_when_gate_open() -> None:
    torch.manual_seed(11)
    model = SelectiveMultiScaleRefinerCNN(base_channels=24, num_blocks=4, init_gate_bias=3.0).eval()
    f_raw = _make_dither_and_stroke_canvas(96, 96)
    x_corrupt = np.clip(f_raw.astype(np.int16) - 25, 0, 255).astype(np.uint8)
    visible = np.ones((96, 96), dtype=bool)
    visible[:32, :32] = False

    out = model.infer_full_canvas(
        f_raw,
        source_rgb=x_corrupt,
        visible_mask=visible,
        window=64,
        target=32,
        device="cpu",
        batch_size=4,
    )
    assert np.array_equal(out[~visible], f_raw[~visible])
    assert not np.array_equal(out[visible], f_raw[visible])


def test_nonzero_gradients_across_all_branches_and_heads_on_step_one() -> None:
    torch.manual_seed(19)
    model = SelectiveMultiScaleRefinerCNN(base_channels=24, num_blocks=4, init_gate_bias=-3.5).train()
    criterion = SelectiveRefinerLoss()

    f_raw = torch.rand(2, 3, 64, 64)
    target = f_raw.clone()
    # Introduce residual errors on a 16x16 patch while keeping the rest exact.
    target[:, :, 16:32, 16:32] = (target[:, :, 16:32, 16:32] + 0.35).clamp(0.0, 1.0)
    x_corrupt = (f_raw + 0.1 * torch.randn_like(f_raw)).clamp(0.0, 1.0)
    visible = torch.ones(2, 1, 64, 64)

    out, edit_logits, proposed = model.forward_train_aux(
        f_raw, source_rgb=x_corrupt, visible_mask=visible, hard_gate=False
    )
    loss, metrics = criterion(out, edit_logits, proposed, f_raw, target, visible_mask=visible)
    loss.backward()

    assert metrics["f_error_rate"] > 0.0
    required_prefixes = (
        "stem.",
        "pre_blocks.0.conv1.",
        "axial_ctx.dw_h.",
        "axial_ctx.dw_v.",
        "axial_ctx.pw.",
        "down_half.",
        "half_blocks.0.conv1.",
        "up_half_proj.",
        "scale_half",
        "down_quarter.",
        "quarter_blocks.0.conv1.",
        "up_quarter_proj.",
        "scale_quarter",
        "post_blocks.0.conv1.",
        "fuse.",
        "decision_head.",
        "pointer_head.query_proj.",
        "pointer_head.key_mlp.",
        "pointer_head.res_proj.",
    )
    named = dict(model.named_parameters())
    for prefix in required_prefixes:
        matched = [
            (name, param.grad)
            for name, param in named.items()
            if name == prefix or name.startswith(prefix)
        ]
        assert matched, f"No parameter matched {prefix!r}"
        max_grad = max(float(g.abs().max().item()) if g is not None else 0.0 for _, g in matched)
        assert max_grad > 0.0, f"Zero gradient detected for {prefix!r}"


def test_tile_seam_and_dither_phase_parity_under_aligned_shift() -> None:
    """Stride-4 aligned shift preserves 2x2/4x4 downsampling phase with zero seam drift."""
    torch.manual_seed(23)
    model = SelectiveMultiScaleRefinerCNN(base_channels=24, num_blocks=4, init_gate_bias=2.0).eval()
    f_raw = _make_dither_and_stroke_canvas(192, 192)
    x_corrupt = np.clip(f_raw.astype(np.int16) + 12, 0, 255).astype(np.uint8)

    # Full-canvas tiled inference (stride=64).
    out_full = model.infer_full_canvas(
        f_raw,
        source_rgb=x_corrupt,
        window=128,
        target=64,
        device="cpu",
        batch_size=4,
    )
    # Direct single-tile forward on the exact same 128x128 receptive window centered on [64:128, 64:128],
    # using the same full-canvas global palette.
    from pixelarter.models.palette_refiner import extract_global_canvas_palette

    global_pal = extract_global_canvas_palette(f_raw)
    f_crop = torch.from_numpy(f_raw[32:160, 32:160]).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
    s_crop = torch.from_numpy(x_corrupt[32:160, 32:160]).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
    v_crop = torch.ones(1, 1, 128, 128)
    with torch.inference_mode():
        _, logits, prop = model.forward_train_aux(
            f_crop, source_rgb=s_crop, visible_mask=v_crop, global_palette=global_pal, hard_gate=False
        )
        active = (torch.sigmoid(logits) >= model.default_gate_threshold)[0, 0, 32:96, 32:96].numpy()
        prop_u8 = (
            (prop[0, :, 32:96, 32:96].clamp(0, 1).permute(1, 2, 0).numpy() * 255.0)
            .round()
            .astype(np.uint8)
        )
    expected = f_raw[64:128, 64:128].copy()
    expected[active] = prop_u8[active]
    assert np.array_equal(out_full[64:128, 64:128], expected)


def test_selective_refiner_loss_asymmetric_safety() -> None:
    criterion = SelectiveRefinerLoss(false_edit_weight=5.0, miss_edit_weight=2.0)
    target = torch.full((1, 3, 16, 16), 0.5)
    f_raw_clean = target.clone()
    proposed_wrong = torch.full((1, 3, 16, 16), 0.9)

    logits_edit = torch.full((1, 1, 16, 16), 3.0)
    logits_keep = torch.full((1, 1, 16, 16), -3.0)

    out_edit = f_raw_clean + torch.sigmoid(logits_edit) * (proposed_wrong - f_raw_clean)
    out_keep = f_raw_clean + torch.sigmoid(logits_keep) * (proposed_wrong - f_raw_clean)

    loss_bad, m_bad = criterion(out_edit, logits_edit, proposed_wrong, f_raw_clean, target)
    loss_good, m_good = criterion(out_keep, logits_keep, proposed_wrong, f_raw_clean, target)
    assert loss_bad.item() > loss_good.item() * 3.0
    assert m_bad["loss_false_edit"] > m_good["loss_false_edit"] * 5.0

    # When F_raw is wrong, editing should have lower gate loss than refusing to edit.
    f_raw_err = torch.full((1, 3, 16, 16), 0.1)
    _, m_fix = criterion(target, logits_edit, target, f_raw_err, target)
    _, m_miss = criterion(f_raw_err, logits_keep, target, f_raw_err, target)
    assert m_fix["loss_gate"] < m_miss["loss_gate"] * 0.1


def test_lab_runner_two_pass_source_aware_cascade(tmp_path: Path) -> None:
    torch.manual_seed(31)
    base_model = build_model(ModelConfig(name="residual_cnn", base_channels=16, num_blocks=2)).eval()
    refiner = build_model(
        ModelConfig(name="selective_multiscale_refiner_cnn", base_channels=16, num_blocks=2)
    ).eval()

    base_weights = tmp_path / "base.pth"
    ref_weights = tmp_path / "refiner.pth"
    torch.save({"model_state_dict": base_model.state_dict()}, base_weights)
    torch.save({"model_state_dict": refiner.state_dict()}, ref_weights)

    base_entry = ModelEntry(
        alias="pass1-base",
        job_id="test-job-pass1",
        role="baseline",
        architecture="residual_cnn",
        base_channels=16,
        num_blocks=2,
        input_size=64,
        target_size=16,
        weights_path=str(base_weights),
    )
    ref_entry = ModelEntry(
        alias="stage9-pass2",
        job_id="test-job-pass2",
        role="candidate",
        architecture="selective_multiscale_refiner_cnn",
        base_channels=16,
        num_blocks=2,
        input_size=128,
        target_size=64,
        base_model_alias="pass1-base",
        weights_path=str(ref_weights),
    )
    registry = ModelRegistry(models=[base_entry, ref_entry])
    runner = LabRunner(lab_dir=tmp_path / "lab", device="cpu", batch_size=4)

    img = _make_dither_and_stroke_canvas(96, 96)
    palette = np.unique(img.reshape(-1, 3), axis=0)

    raw_base, _ = runner.infer_cached(base_entry, img, palette, registry=registry)
    raw_ref, _ = runner.infer_cached(ref_entry, img, palette, registry=registry)
    # At init_gate_bias=-3.5, Pass 2 must leave Pass 1 raw output bit-for-bit untouched.
    assert np.array_equal(raw_ref, raw_base)

    calls_before = runner.model_forward_calls
    raw_ref_cached, _ = runner.infer_cached(ref_entry, img, palette, registry=registry)
    assert runner.model_forward_calls == calls_before
    assert np.array_equal(raw_ref_cached, raw_ref)
