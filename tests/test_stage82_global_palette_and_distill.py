"""Tests for Stage 8.2 GlobalCanvasPalette L_inf<=1 Peak NMS, 3-gen compat, and Pass-1 teacher distillation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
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
from pixelarter.inference.pipeline import restore_tiled
from pixelarter.lab.runner import _tiled_infer
from pixelarter.models import (
    PaletteRefinerCNN,
    build_model,
    extract_candidate_palette,
    extract_global_canvas_palette,
    extract_stage82_candidate_palette,
)
from pixelarter.training.loop import _exact_settled_penalty, train_loop


def _pack24(rgb: tuple[int, int, int] | np.ndarray) -> int:
    return (int(rgb[0]) << 16) | (int(rgb[1]) << 8) | int(rgb[2])


def _dense_8bit_ramp_canvas_with_3d_wobble() -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """
    Build an OpenGFX-style 80x80 canvas with 20 consecutive dRGB=3 8-bit metallic ramp bands
    and inject 20% 3D +/-1/255 Pass-1 float wobble across all 3 RGB channels (including L1=3 diagonals).
    """
    ramp_colors = [(43 + 3 * i, 47 + 3 * i, 55 + 3 * i) for i in range(20)]
    clean = np.zeros((80, 80, 3), dtype=np.uint8)
    for idx, color in enumerate(ramp_colors):
        y0 = idx * 4
        clean[y0 : y0 + 4, :] = color

    rng = np.random.default_rng(8201)
    wobbled = clean.astype(np.int16)
    mask = rng.random((80, 80)) < 0.20
    # Full 3D {-1, 0, +1}^3 perturbations including (+/-1, +/-1, +/-1) diagonal gray shifts!
    delta = rng.integers(-1, 2, size=(80, 80, 3), dtype=np.int16)
    wobbled[mask] = np.clip(wobbled[mask] + delta[mask], 0, 255)
    return wobbled.astype(np.uint8), ramp_colors


def test_stage82_global_exact_nms_recovers_all_20_drgb3_ramp_steps_with_zero_jitter_leak() -> None:
    wobbled_u8, ramp_colors = _dense_8bit_ramp_canvas_with_3d_wobble()
    true_keys = {_pack24(c) for c in ramp_colors}

    gp = extract_global_canvas_palette(wobbled_u8)
    extracted_keys = set(gp.peak_keys.tolist())
    assert extracted_keys == true_keys, (
        f"Expected exact 20/20 dRGB=3 ramp peaks with 0 jitter leakage; "
        f"missing={len(true_keys - extracted_keys)}, leaked={len(extracted_keys - true_keys)}"
    )

    # Inject an artificial boundary blend pixel far from any plateau into a 64x64 tile crop
    tile_u8 = wobbled_u8[:64, :64].copy()
    tile_u8[31, 31] = [180, 90, 45]  # isolated single-pixel boundary dust outside global peaks
    tile_t = torch.from_numpy(tile_u8).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)

    pal82 = extract_stage82_candidate_palette(tile_t, palette_size=64, global_palette=gp)
    assert pal82.shape == (1, 64, 5)

    # Every ramp step present in the 64x64 crop (first 16 bands) must appear exact to 0.0 LSB
    # inside the 48 Stage 8.2 anchor slots with strong global_conf (> 0.5), whereas the
    # isolated boundary dust gets global_conf == 0.0!
    for c in ramp_colors[:16]:
        target_rgb = torch.tensor([c[0] / 255.0, c[1] / 255.0, c[2] / 255.0])
        dists = (pal82[0, :48, :3] - target_rgb).abs().amax(dim=-1)
        best_slot = int(dists.argmin().item())
        assert float(dists[best_slot].item()) < 1e-6
        assert float(pal82[0, best_slot, 3].item()) > 0.5

    dust_rgb = torch.tensor([180.0 / 255.0, 90.0 / 255.0, 45.0 / 255.0])
    dust_slot = int((pal82[0, :, :3] - dust_rgb).abs().amax(dim=-1).argmin().item())
    assert float((pal82[0, dust_slot, :3] - dust_rgb).abs().max().item()) < 1e-6
    assert float(pal82[0, dust_slot, 3].item()) == 0.0

    # Contrast with Stage 8.1 6-bit flat_anchors (pal81[0, :24]): 6-bit buckets (step ~4.05 RGB)
    # collide and average adjacent dRGB=3 shades (> 1.0 LSB error on collided flat anchors).
    pal81 = extract_candidate_palette(tile_t, palette_size=48, fine_buckets=True)
    flat_anchors_81 = pal81[0, :24]
    worst_81_anchor_lsb_err = max(
        float(
            (flat_anchors_81 - torch.tensor([c[0] / 255.0, c[1] / 255.0, c[2] / 255.0]))
            .abs()
            .amax(dim=-1)
            .min()
            .item()
        )
        * 255.0
        for c in ramp_colors[:16]
    )
    assert worst_81_anchor_lsb_err > 1.0


def test_three_generation_strict_checkpoint_backwards_compatibility() -> None:
    torch.manual_seed(82)
    ref_v2 = PaletteRefinerCNN(base_channels=16, num_blocks=2).eval()
    with torch.no_grad():
        for p in ref_v2.parameters():
            p.normal_(0.0, 0.12)

    state_v2 = {k: v.clone() for k, v in ref_v2.state_dict().items()}
    state_v1 = {
        k: v.clone()
        for k, v in state_v2.items()
        if not k.startswith("pointer_head.meta_key_proj.")
        and not k.startswith("pointer_head.meta_logit_proj.")
    }
    state_v0 = {
        k: v.clone()
        for k, v in state_v1.items()
        if not k.startswith("pointer_head.snap_gate_proj.")
    }

    x = torch.rand(2, 3, 32, 32)

    m_v0 = PaletteRefinerCNN(base_channels=16, num_blocks=2).eval()
    m_v0.load_state_dict(state_v0, strict=True)
    assert m_v0._palette_version == 0
    assert m_v0._legacy_v1_mode is True
    assert m_v0.palette_size == 32
    assert m_v0.uses_global_canvas_palette is False
    out_v0 = m_v0(x)

    m_v1 = PaletteRefinerCNN(base_channels=16, num_blocks=2).eval()
    m_v1.load_state_dict(state_v1, strict=True)
    assert m_v1._palette_version == 1
    assert m_v1._legacy_v1_mode is False
    assert m_v1.palette_size == 48
    assert m_v1.uses_global_canvas_palette is False
    out_v1 = m_v1(x)

    out_v2 = ref_v2(x)

    # Cycling one instance across v2 -> v0 -> v1 -> v2 must match each generation bit-identically.
    cycler = PaletteRefinerCNN(base_channels=16, num_blocks=2).eval()
    cycler.load_state_dict(state_v2, strict=True)
    assert torch.equal(cycler(x), out_v2)

    cycler.load_state_dict(state_v0, strict=True)
    assert torch.equal(cycler(x), out_v0)

    cycler.load_state_dict(state_v1, strict=True)
    assert torch.equal(cycler(x), out_v1)

    cycler.load_state_dict(state_v2, strict=True)
    assert cycler._palette_version == 2
    assert cycler.palette_size == 64
    assert cycler.uses_global_canvas_palette is True
    assert torch.equal(cycler(x), out_v2)


def test_tiled_global_palette_conditioning_and_batch_size_invariance() -> None:
    cfg = load_config("configs/palette_refiner_stage82_train.yaml")
    assert cfg.model.name == "palette_refiner_cnn"
    assert cfg.degradation.profile == "pass2_palette_v3"
    assert cfg.training.loss == "structural_v5"

    torch.manual_seed(303)
    model = PaletteRefinerCNN(base_channels=8, num_blocks=1).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.1)
        model.pointer_head.snap_gate_proj.bias.fill_(2.5)

    # Multi-tile 36x52 canvas (non-multiple of target=16) where right half establishes global peaks.
    rng = np.random.default_rng(404)
    canvas = np.full((36, 52, 3), [32, 48, 72], dtype=np.uint8)
    canvas[:, 26:] = [212, 164, 68]
    canvas[6:10, 6:10] = [212, 164, 68]
    noise = rng.integers(-1, 2, size=canvas.shape, dtype=np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    out_bs1 = _tiled_infer(model, canvas, window=32, target=16, device="cpu", batch_size=1)
    out_bs5 = _tiled_infer(model, canvas, window=32, target=16, device="cpu", batch_size=5)
    assert np.array_equal(out_bs1, out_bs5)

    pil_out = restore_tiled(model, Image.fromarray(canvas, mode="RGB"), input_size=32, target_size=16)
    assert pil_out.size == (52, 36)


def test_stage82_teacher_distillation_train_loop_and_resume(tmp_path: Path) -> None:
    # Verify _exact_settled_penalty behavior first
    tgt = torch.full((1, 3, 8, 8), 100.0 / 255.0)
    exact_in = tgt.clone()
    drifted_pred = tgt + (4.0 / 255.0)
    assert float(_exact_settled_penalty(tgt, exact_in, tgt).item()) == 0.0
    assert float(_exact_settled_penalty(drifted_pred, exact_in, tgt).item()) > 0.0

    # Build a small 4-work training corpus with dRGB=3 ramps and isolated 1px details
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir(parents=True)
    for idx in range(4):
        arr = np.full((32, 32, 3), [30 + idx * 5, 44, 68], dtype=np.uint8)
        for band in range(6):
            arr[band * 4 : (band + 1) * 4, 4:28] = [60 + 3 * band, 72 + 3 * band, 90 + 3 * band]
        arr[26, 26] = [245, 235, 190]
        Image.fromarray(arr, mode="RGB").save(corpus_dir / f"work_{idx}.png")

    # Verify pass2_palette_v3 degradation pipeline directly
    pipe = DegradationPipeline(DegradationConfig(enabled=True, profile="pass2_palette_v3"))
    assert pipe.uses_detail_oversampling() is True
    assert pipe.uses_reflect_mcu_context() is True
    sample_out = pipe.apply_local(Image.open(corpus_dir / "work_0.png"))
    assert sample_out.size == (32, 32)

    # Save a Pass-1 PolishedGatedCNN teacher checkpoint with different width/depth than student
    torch.manual_seed(515)
    teacher = build_model(ModelConfig(name="polished_gated_cnn", base_channels=12, num_blocks=2)).eval()
    teacher_ckpt = tmp_path / "teacher_stage7.pth"
    torch.save(
        {
            "epoch": 31,
            "model_state_dict": teacher.state_dict(),
            "config": {
                "model": {
                    "name": "polished_gated_cnn",
                    "in_channels": 3,
                    "out_channels": 3,
                    "base_channels": 12,
                    "num_blocks": 2,
                    "head_type": "rgb",
                },
                "dataset": {"input_size": 32, "target_size": 16},
            },
        },
        teacher_ckpt,
    )

    save_dir = tmp_path / "run_stage82"
    cfg = Config(
        dataset=DatasetConfig(
            data_dir=str(corpus_dir),
            input_size=32,
            target_size=16,
            epoch_length=8,
        ),
        degradation=DegradationConfig(enabled=True, profile="pass2_palette_v3"),
        dataloader=DataLoaderConfig(batch_size=4, num_workers=0, shuffle=True),
        model=ModelConfig(name="palette_refiner_cnn", base_channels=8, num_blocks=1),
        training=TrainingConfig(
            epochs=5,
            lr=3e-4,
            lr_schedule="cosine",
            warmup_epochs=1,
            min_lr=3e-5,
            lr_decay_start_epoch=2,
            lr_decay_end_epoch=6,
            loss="structural_v5",
            amp="off",
            save_dir=str(save_dir),
            log_every_n_steps=1,
            device="cpu",
            seed=82,
        ),
    )

    # Epochs 1..5 trigger Pass1TeacherCache.populate_all AND epoch-4 refresh_shard!
    train_loop(cfg, init_from=teacher_ckpt)
    ckpt_after_5 = torch.load(save_dir / "latest_model.pth", map_location="cpu", weights_only=False)
    assert ckpt_after_5["epoch"] == 4
    assert (save_dir / "training_metrics.json").is_file()

    # Resume from epoch 5 -> 6 while preserving teacher distillation via teacher_from
    cfg.training.epochs = 6
    train_loop(cfg, resume_from=save_dir / "latest_model.pth", teacher_from=teacher_ckpt)
    ckpt_after_6 = torch.load(save_dir / "latest_model.pth", map_location="cpu", weights_only=False)
    assert ckpt_after_6["epoch"] == 5
