"""Tests for Stage 9 Pass-2 SelectiveMultiScaleRefinerCNN, loss, and LabRunner integration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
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


def test_visible_mask_binarization_and_shape_validation() -> None:
    """uint8 0/255 and bool visible_mask must produce identical outputs without x255 scaling."""
    torch.manual_seed(13)
    model = SelectiveMultiScaleRefinerCNN(base_channels=16, num_blocks=2, init_gate_bias=2.0).eval()
    f_raw = torch.rand(1, 3, 32, 32)
    x_corrupt = (f_raw + 0.1).clamp(0.0, 1.0)
    mask_bool = torch.ones((1, 1, 32, 32), dtype=torch.bool)
    mask_bool[:, :, :8, :8] = False
    mask_u8_255 = mask_bool.to(torch.uint8) * 255
    mask_float = mask_bool.float()

    with torch.inference_mode():
        out_bool, logits_bool, prop_bool = model.forward_train_aux(
            f_raw, source_rgb=x_corrupt, visible_mask=mask_bool
        )
        out_u8, logits_u8, prop_u8 = model.forward_train_aux(
            f_raw, source_rgb=x_corrupt, visible_mask=mask_u8_255
        )
        out_f, logits_f, prop_f = model.forward_train_aux(
            f_raw, source_rgb=x_corrupt, visible_mask=mask_float
        )

    assert torch.equal(out_bool, out_u8)
    assert torch.equal(logits_bool, logits_u8)
    assert torch.equal(prop_bool, prop_u8)
    assert torch.equal(out_bool, out_f)

    # Bad spatial/channel shapes must fail loudly.
    bad_mask = torch.ones((1, 2, 32, 32))
    with pytest.raises(ValueError, match="visible_mask must have shape"):
        model.forward_train_aux(f_raw, source_rgb=x_corrupt, visible_mask=bad_mask)

    criterion = SelectiveRefinerLoss()
    with pytest.raises(ValueError, match="visible_mask must have shape"):
        criterion(out_bool, logits_bool, prop_bool, f_raw, f_raw, visible_mask=bad_mask)


def test_nonzero_gradients_across_all_branches_and_heads_on_step_one() -> None:
    torch.manual_seed(19)
    model = SelectiveMultiScaleRefinerCNN(base_channels=24, num_blocks=4, init_gate_bias=-3.5).train()
    criterion = SelectiveRefinerLoss()

    # Discrete 8-color palette patch (realistic pixel art).
    palette = torch.tensor(
        [
            [0.05, 0.08, 0.12],
            [0.20, 0.30, 0.50],
            [0.45, 0.55, 0.70],
            [0.85, 0.80, 0.65],
            [0.95, 0.35, 0.25],
            [0.25, 0.75, 0.35],
            [0.65, 0.25, 0.75],
            [0.90, 0.90, 0.90],
        ],
        dtype=torch.float32,
    )
    idx = torch.randint(0, len(palette), (2, 64, 64))
    target = palette[idx].permute(0, 3, 1, 2).contiguous()
    f_raw = target.clone()
    # Introduce true palette-flip residual errors on a 16x16 patch while keeping the rest exact.
    wrong_idx = (idx[:, 16:32, 16:32] + 1) % len(palette)
    f_raw[:, :, 16:32, 16:32] = palette[wrong_idx].permute(0, 3, 1, 2)
    x_corrupt = (f_raw + 0.1 * torch.randn_like(f_raw)).clamp(0.0, 1.0)
    visible = torch.ones(2, 1, 64, 64)

    out, edit_logits, proposed = model.forward_train_aux(
        f_raw, source_rgb=x_corrupt, visible_mask=visible, hard_gate=False
    )
    loss, metrics = criterion(
        out, edit_logits, proposed, f_raw, target, visible_mask=visible, target_palette=palette
    )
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


def test_tile_seam_and_dither_phase_parity_under_shifted_grid() -> None:
    """Single-tile parity AND true shifted-grid (shift=4, 32) seam check on 192x192 canvas."""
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
    # 1. Direct single-tile forward on the exact same 128x128 receptive window centered on [64:128, 64:128].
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

    # 2. True shifted-grid test (shift=4 and shift=32): tile seams at x=64, y=64 move into tile interiors.
    for shift in (4, 32):
        out_shifted = model.infer_full_canvas(
            f_raw[shift:, shift:],
            source_rgb=x_corrupt[shift:, shift:],
            window=128,
            target=64,
            device="cpu",
            batch_size=4,
        )
        # Compare overlap region [64:128, 64:128] (which includes tile seam at 64 in out_full
        # and interior pixels in out_shifted): both use the same 1/2x and 1/4x stride phase.
        a = out_full[64:128, 64:128].astype(np.float32)
        b = out_shifted[64 - shift : 128 - shift, 64 - shift : 128 - shift].astype(np.float32)
        seam_diff = np.concatenate([np.abs(a[0, :] - b[0, :]), np.abs(a[:, 0] - b[:, 0])]).mean()
        interior_diff = np.abs(a[16:48, 16:48] - b[16:48, 16:48]).mean()
        # Seam boundary must not exhibit a sharp discontinuity relative to interior pixels.
        assert seam_diff <= max(interior_diff * 3.0, 2.0), (
            f"Tile seam jump detected at shift={shift}: seam={seam_diff:.3f}, interior={interior_diff:.3f}"
        )


def test_selective_refiner_loss_palette_projected_decision_space() -> None:
    """Sub-Voronoi jitter in F_raw must NOT trigger gate edits; real palette flips MUST."""
    criterion = SelectiveRefinerLoss(
        false_edit_weight=5.0, miss_edit_weight=2.0, harmful_flip_weight=4.0
    )
    palette = torch.tensor(
        [
            [0.10, 0.10, 0.10],
            [0.50, 0.50, 0.50],
            [0.90, 0.90, 0.90],
        ],
        dtype=torch.float32,
    )
    target = torch.full((1, 3, 16, 16), 0.50)
    # Realistic Pass-1 jitter (+/- 3/255 > 0.5/255 raw eps, yet still projects to 0.50!).
    f_raw_jittered = torch.full((1, 3, 16, 16), 0.50 + 3.0 / 255.0)
    logits_keep = torch.full((1, 1, 16, 16), -3.0)
    logits_edit = torch.full((1, 1, 16, 16), 3.0)

    # 1. Jittered F_raw that still projects to target => f_error_rate MUST be 0.0.
    loss_keep, m_keep = criterion(
        f_raw_jittered,
        logits_keep,
        target,
        f_raw_jittered,
        target,
        target_palette=palette,
    )
    assert m_keep["f_error_rate"] == 0.0
    assert m_keep["harmful_edit_rate"] == 0.0
    assert m_keep["loss_harmful_flip"] == 0.0

    # 2. Pushing an already-correct pixel across the Voronoi boundary to 0.90 triggers
    #    both harmful_edit_rate == 1.0 and positive loss_harmful_flip.
    proposed_wrong = torch.full((1, 3, 16, 16), 0.90)
    out_harmful = f_raw_jittered + torch.sigmoid(logits_edit) * (proposed_wrong - f_raw_jittered)
    loss_harmful, m_harmful = criterion(
        out_harmful,
        logits_edit,
        proposed_wrong,
        f_raw_jittered,
        target,
        target_palette=palette,
    )
    assert m_harmful["f_error_rate"] == 0.0
    assert m_harmful["harmful_edit_rate"] == 1.0
    assert m_harmful["loss_harmful_flip"] > 0.0
    assert loss_harmful.item() > loss_keep.item() * 3.0

    # 3. True palette-flip error (F_raw near 0.10 instead of 0.50) => f_error_rate == 1.0,
    #    fixing it logs helpful_edit_rate == 1.0 and lower gate loss than keeping.
    f_raw_err = torch.full((1, 3, 16, 16), 0.10)
    _, m_fix = criterion(
        target, logits_edit, target, f_raw_err, target, target_palette=palette
    )
    _, m_miss = criterion(
        f_raw_err, logits_keep, target, f_raw_err, target, target_palette=palette
    )
    assert m_fix["f_error_rate"] == 1.0
    assert m_fix["helpful_edit_rate"] == 1.0
    assert m_miss["helpful_edit_rate"] == 0.0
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


def test_lab_runner_cache_isolates_visible_mask_without_base_alias(tmp_path: Path) -> None:
    """Standalone selective refiner (base_model_alias=None) must key cache by visible_mask."""
    torch.manual_seed(37)
    refiner = SelectiveMultiScaleRefinerCNN(
        base_channels=16, num_blocks=2, init_gate_bias=3.0
    ).eval()
    ref_weights = tmp_path / "refiner_open.pth"
    torch.save({"model_state_dict": refiner.state_dict()}, ref_weights)

    entry = ModelEntry(
        alias="stage9-standalone",
        job_id="test-job-standalone",
        role="candidate",
        architecture="selective_multiscale_refiner_cnn",
        base_channels=16,
        num_blocks=2,
        input_size=64,
        target_size=32,
        base_model_alias=None,
        weights_path=str(ref_weights),
    )
    runner = LabRunner(lab_dir=tmp_path / "lab", device="cpu", batch_size=4)
    img = _make_dither_and_stroke_canvas(96, 96)
    palette = np.unique(img.reshape(-1, 3), axis=0)

    mask_a = np.ones((96, 96), dtype=bool)
    mask_b = np.ones((96, 96), dtype=bool)
    mask_b[:32, :32] = False

    raw_a, _ = runner.infer_cached(entry, img, palette, visible_mask=mask_a)
    calls_after_a = runner.model_forward_calls
    raw_b, _ = runner.infer_cached(entry, img, palette, visible_mask=mask_b)
    assert runner.model_forward_calls > calls_after_a, "Different visible_mask must not hit same cache key"
    assert np.array_equal(raw_b[:32, :32], img[:32, :32])
    assert not np.array_equal(raw_a[:32, :32], raw_b[:32, :32])


def test_palette_projection_exact_rgb8_tie_breaking_matches_lab() -> None:
    """Exact d^2=59 tie (deceiver_23) must pick the first palette entry deterministically."""
    from pixelarter.models.selective_refiner import _project_to_palette_batch

    # rgb=(87,36,25) has exact d^2=59 to both (94,35,22) and (82,39,30).
    pal = torch.tensor([[94, 35, 22], [82, 39, 30]], dtype=torch.float32) / 255.0
    rgb = torch.tensor([87, 36, 25], dtype=torch.float32).view(1, 3, 1, 1) / 255.0
    target = torch.tensor([94, 35, 22], dtype=torch.float32).view(1, 3, 1, 1) / 255.0

    proj, _ = _project_to_palette_batch(rgb, target, target_palette=pal)
    proj_u8 = (proj[0, :, 0, 0] * 255.0).round().to(torch.int32).tolist()
    assert proj_u8 == [94, 35, 22], f"Expected first tie entry [94, 35, 22], got {proj_u8}"

    # Reversing palette order must deterministically pick [82, 39, 30].
    pal_rev = torch.tensor([[82, 39, 30], [94, 35, 22]], dtype=torch.float32) / 255.0
    proj_rev, _ = _project_to_palette_batch(rgb, target, target_palette=pal_rev)
    proj_rev_u8 = (proj_rev[0, :, 0, 0] * 255.0).round().to(torch.int32).tolist()
    assert proj_rev_u8 == [82, 39, 30]


def test_stage9a_train_config_loads_cleanly() -> None:
    from pixelarter.config import load_config

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "selective_refiner_stage9a_train.yaml"
    cfg = load_config(str(cfg_path))
    assert cfg.model.name == "selective_multiscale_refiner_cnn"
    assert cfg.model.base_channels == 96
    assert cfg.model.num_blocks == 8
    assert cfg.dataset.input_size == 128
    assert cfg.dataset.target_size == 64
    assert cfg.dataset.art_v4_pool_prob == 0.50
    assert cfg.dataset.fonts_ui_pool_prob == 0.05
    assert cfg.training.loss == "selective_refiner_v1"
    assert cfg.training.epochs == 24
    assert cfg.training.amp == "bf16"
    assert cfg.degradation.enabled is True
    assert cfg.degradation.profile == "unified_art_v2"


def test_stage9_pass2_train_loop_and_resume_end_to_end(tmp_path: Path) -> None:
    import json

    from pixelarter.config import (
        Config,
        DataLoaderConfig,
        DatasetConfig,
        DegradationConfig,
        TrainingConfig,
    )
    from pixelarter.formats.pixelart import PixelArtImage, save_pixelart
    from pixelarter.training.loop import LATEST_CHECKPOINT, TRAINING_METRICS_FILE, train_loop
    from pixelarter.training.teacher_cache import is_pass1_teacher_checkpoint

    # 1. Create two tiny synthetic .pixelart works (one with 1px horizontal/vertical strokes,
    #    one with transparency) so indexed dataset + stroke corruption + palette padding are tested.
    data_dir = tmp_path / "works"
    data_dir.mkdir()

    grid1 = np.zeros((48, 48), dtype=np.uint8)
    grid1[10, 6:42] = 1  # 1px horizontal stroke
    grid1[6:42, 24] = 2  # 1px vertical stroke
    grid1[30:40, 30:40] = 3
    work1 = PixelArtImage(
        width=48,
        height=48,
        palette_mode="embedded",
        palette_id=None,
        palette=["#141820", "#e6d2aa", "#d05040", "#3c78b4"],
        indices=grid1,
        transparent_index=None,
    )
    save_pixelart(work1, str(data_dir / "strokes.pixelart"))

    grid2 = np.zeros((48, 48), dtype=np.uint8)
    grid2[8:40, 8:40] = 1
    grid2[16, 12:36] = 2
    work2 = PixelArtImage(
        width=48,
        height=48,
        palette_mode="embedded",
        palette_id=None,
        palette=["#000000", "#304050", "#f0e0c0"],
        indices=grid2,
        transparent_index=0,
    )
    save_pixelart(work2, str(data_dir / "sprite.pixelart"))

    # 2. Save a tiny frozen Pass-1 UnifiedPaletteCNN teacher checkpoint.
    torch.manual_seed(91)
    teacher_model_cfg = ModelConfig(
        name="unified_palette_cnn", base_channels=16, num_blocks=2, head_type="rgb"
    )
    teacher = build_model(teacher_model_cfg).eval()
    teacher_ckpt_path = tmp_path / "pass1_teacher.pth"
    teacher_payload = {
        "epoch": 0,
        "model_state_dict": teacher.state_dict(),
        "config": {
            "model": {
                "name": "unified_palette_cnn",
                "in_channels": 3,
                "out_channels": 3,
                "head_type": "rgb",
                "base_channels": 16,
                "num_blocks": 2,
            },
            "dataset": {"input_size": 32, "target_size": 16},
        },
    }
    assert is_pass1_teacher_checkpoint(teacher_payload, "selective_multiscale_refiner_cnn")
    torch.save(teacher_payload, teacher_ckpt_path)

    # 3. Train Pass-2 SelectiveMultiScaleRefinerCNN for 2 epochs with frozen Pass-1 via init_from.
    save_dir = tmp_path / "run_stage9"
    cfg = Config(
        dataset=DatasetConfig(
            data_dir=str(data_dir),
            input_size=48,
            target_size=32,
            epoch_length=4,
            source_format="pixelart",
        ),
        dataloader=DataLoaderConfig(batch_size=2, num_workers=0, pin_memory=False),
        model=ModelConfig(
            name="selective_multiscale_refiner_cnn",
            base_channels=16,
            num_blocks=2,
            head_type="rgb",
        ),
        training=TrainingConfig(
            epochs=2,
            lr=1e-3,
            device="cpu",
            save_dir=str(save_dir),
            log_every_n_steps=1,
            loss="selective_refiner_v1",
            seed=8901,
            lr_schedule="cosine",
            min_lr=1e-4,
            lr_decay_start_epoch=1,
            lr_decay_end_epoch=3,
            warmup_epochs=0,
            amp="off",
        ),
        degradation=DegradationConfig(enabled=True, profile="unified_art_v2"),
    )

    train_loop(cfg, init_from=teacher_ckpt_path)

    ckpt_path = save_dir / LATEST_CHECKPOINT
    metrics_path = save_dir / TRAINING_METRICS_FILE
    assert ckpt_path.exists()
    assert metrics_path.exists()

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    metrics_json = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert ckpt["epoch"] == 1
    assert ckpt["timing"] == metrics_json
    assert len(metrics_json["epoch_history"]) == 2

    # Pass-1 teacher weights must NEVER be saved inside Pass-2 checkpoint.
    expected_keys = set(build_model(cfg.model).state_dict().keys())
    assert set(ckpt["model_state_dict"].keys()) == expected_keys

    last_epoch = metrics_json["epoch_history"][-1]
    assert "gradients" in last_epoch
    assert "loss_components" in last_epoch
    for key in (
        "loss_gate",
        "loss_proposal",
        "loss_composed",
        "loss_false_edit",
        "loss_harmful_flip",
        "f_error_rate",
        "pred_edit_rate",
        "helpful_edit_rate",
        "harmful_edit_rate",
    ):
        assert key in last_epoch["loss_components"], f"Missing metric {key}"
    assert metrics_json["session_teacher_cache_seconds"] >= 0
    assert metrics_json["setup_peak_cuda_memory_mib"] is None
    assert set(last_epoch["sampled_strokes"]) == {
        "gap_1px", "gap_2px", "gap_3px", "gap_4px", "gap_5px", "patches_with_long"
    }
    assert "teacher_strokes" in last_epoch
    assert last_epoch["teacher_strokes"]["works_rendered"] >= 2

    # 4. Resume for epoch 3 with --teacher-weights (teacher_from).
    cfg.training.epochs = 3
    train_loop(cfg, resume_from=ckpt_path, teacher_from=teacher_ckpt_path)
    ckpt2 = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    metrics_json2 = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert ckpt2["epoch"] == 2
    assert ckpt2["timing"] == metrics_json2
    assert len(metrics_json2["epoch_history"]) == 3
