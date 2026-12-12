"""Tests for Stage 8.3 UnifiedPaletteCNN, structural_v6, unified_art_v1, 65/35 pool sampling, and calib_art."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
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
)
from pixelarter.data.corpus import load_manifest_entries, resolve_pixelart_sources_with_pools
from pixelarter.data.degradations import DegradationPipeline
from pixelarter.data.indexed import IndexedPixelartDataset
from pixelarter.formats.pixelart import save_pixelart
from pixelarter.lab.paired import load_paired_suite, write_paired_suite_manifest
from pixelarter.models.factory import build_model
from pixelarter.models.palette_refiner import PaletteRefinerCNN
from pixelarter.models.pixelart import PixelArtImage
from pixelarter.models.polished_gated import PolishedGatedCNN
from pixelarter.models.unified_palette import (
    STEM_PHASE1_LR_MULT,
    STEM_PHASE2_LR_MULT,
    UnifiedPaletteCNN,
)
from pixelarter.training.loop import LATEST_CHECKPOINT, train_loop
from pixelarter.training.structural_loss import UnifiedContourArtLoss, thin_stroke_salience_map


def _make_work(path: Path, color_a: str, color_b: str, size: int = 24) -> None:
    indices = np.zeros((size, size), dtype=np.uint8)
    indices[:, size // 2 :] = 1
    indices[size // 2, :] = 1
    work = PixelArtImage(
        width=size,
        height=size,
        palette_mode="embedded",
        palette_id=None,
        palette=[color_a, color_b],
        transparent_index=None,
        indices=indices,
    )
    save_pixelart(work, str(path))


def test_unified_palette_step0_matches_stage7_plus_stage82_cascade() -> None:
    """At step 0 (bridge_alpha=0, barrier_scale=0), UnifiedPaletteCNN matches Stage 7 -> Stage 8.2."""
    torch.manual_seed(123)
    stem = PolishedGatedCNN(base_channels=32, num_blocks=4).eval()
    tail = PaletteRefinerCNN(base_channels=16, num_blocks=2).eval()
    # Non-zero polish/pointer weights so parity test is non-trivial
    with torch.no_grad():
        for p in stem.parameters():
            p.normal_(0.0, 0.02)
        for p in tail.parameters():
            p.normal_(0.0, 0.02)
        tail.pointer_head.snap_gate_proj.bias.fill_(0.5)

    unified = UnifiedPaletteCNN(base_channels=32, num_blocks=4).eval()
    unified.load_stem_weights(stem.state_dict())
    unified.load_tail_weights(tail.state_dict())

    assert float(unified.bridge_alpha.item()) == 0.0
    assert float(unified.barrier_scale.item()) == 0.0

    x = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        mid = stem(x).clamp(0.0, 1.0)
        cascade_out = tail(mid).clamp(0.0, 1.0)
        unified_out = unified(x)

    max_diff = (unified_out - cascade_out).abs().max().item()
    assert max_diff < 1e-5, f"Step-0 cascade parity drift too high: {max_diff}"


def test_structural_v6_zero_anchored_and_thin_stroke_salience() -> None:
    """structural_v6 satisfies L(T, T) == 0, grad == 0, preserves telemetry keys, and boosts 1px strokes."""
    loss_fn = UnifiedContourArtLoss()
    target = torch.zeros(1, 3, 16, 16)
    target[:, :, :, 8:] = 0.8
    # Add a 1px horizontal dark stroke across bright region
    target[:, :, 8, 8:] = 0.1

    pred_exact = target.clone().requires_grad_(True)
    loss_zero, comps = loss_fn.forward_with_components(pred_exact, target)
    assert set(comps.keys()) == {"pixel", "pair", "pal", "mse"}
    assert abs(loss_zero.item()) < 1e-6
    loss_zero.backward()
    assert pred_exact.grad is not None
    assert pred_exact.grad.abs().max().item() < 1e-6

    # Verify thin_stroke_salience_map highlights the 1px stroke at row 8
    from pixelarter.training.structural_loss import srgb_to_oklab

    t_ok = srgb_to_oklab(target.permute(0, 2, 3, 1))
    thin = thin_stroke_salience_map(t_ok)
    assert thin[0, 8, 12].item() > 0.8
    assert thin[0, 3, 3].item() < 1e-4

    # Cross-contour chromatic bleed adds positive penalty on bleed toward neighbor, 0 away
    loss_no_bleed = UnifiedContourArtLoss(bleed_weight=0.0)
    t2 = torch.full((1, 3, 16, 16), 0.2)
    t2[:, :, :, 8:] = 0.8
    p_toward = t2.clone()
    p_toward[:, :, 4, 7] = 0.45
    p_away = t2.clone()
    p_away[:, :, 4, 7] = 0.05
    assert loss_fn(p_toward, t2).item() > loss_no_bleed(p_toward, t2).item()
    assert abs(loss_fn(p_away, t2).item() - loss_no_bleed(p_away, t2).item()) < 1e-7


def test_weighted_pool_sampling_and_manifest_pool_validation(tmp_path: Path) -> None:
    """Manifest preserves optional pool and samples art_v4 at ~35% vs 65% base (ALLOW/DENY)."""
    w_base = tmp_path / "base_0.pixelart"
    w_art = tmp_path / "art_0.pixelart"
    _make_work(w_base, "#101010", "#202020")
    _make_work(w_art, "#f0f0f0", "#e01010")

    manifest = tmp_path / "mixed.jsonl"
    manifest.write_text(
        json.dumps({"path": "base_0.pixelart"})
        + "\n"
        + json.dumps({"path": "art_0.pixelart", "pool": "art_v4"})
        + "\n",
        encoding="utf-8",
    )
    entries = load_manifest_entries(manifest)
    assert entries == [(w_base.resolve(), None), (w_art.resolve(), "art_v4")]

    paths, pools = resolve_pixelart_sources_with_pools(manifest)
    assert len(paths) == 2 and pools == [None, "art_v4"]

    # DENY invalid empty pool string
    bad_manifest = tmp_path / "bad.jsonl"
    bad_manifest.write_text(json.dumps({"path": "base_0.pixelart", "pool": "   "}) + "\n")
    with pytest.raises(ValueError, match="pool"):
        load_manifest_entries(bad_manifest)

    # Check empirical sampling rate (~35% art_v4 even with 9 base works vs 1 art work)
    many_rows = [json.dumps({"path": "base_0.pixelart"}) for _ in range(9)]
    many_rows.append(json.dumps({"path": "art_0.pixelart", "pool": "art_v4"}))
    skewed = tmp_path / "skewed.jsonl"
    skewed.write_text("\n".join(many_rows) + "\n", encoding="utf-8")

    ds = IndexedPixelartDataset(
        DatasetConfig(data_dir=str(skewed), input_size=16, target_size=8, epoch_length=400),
        DegradationConfig(enabled=False),
    )
    art_hits = 0
    for i in range(400):
        sample = ds[i]
        # art_0 has bright #f0f0f0, base_0 has dark #101010
        if sample["target_rgb"].mean().item() > 0.4:
            art_hits += 1
    assert 100 <= art_hits <= 190, f"Expected ~140 art_v4 hits (35%), got {art_hits}/400"


def test_unified_train_loop_dual_warmstart_and_two_phase_lr(tmp_path: Path) -> None:
    """train_loop supports dual warm-start (--init-weights + --tail-init-weights) and 2-phase stem LR."""
    w = tmp_path / "w0.pixelart"
    _make_work(w, "#224466", "#ccaa33", size=32)

    stem_ckpt = tmp_path / "stem.pth"
    tail_ckpt = tmp_path / "tail.pth"
    stem = PolishedGatedCNN(base_channels=32, num_blocks=2)
    tail = PaletteRefinerCNN(base_channels=16, num_blocks=1)
    torch.save({"model_state_dict": stem.state_dict()}, stem_ckpt)
    torch.save({"model_state_dict": tail.state_dict()}, tail_ckpt)

    # Verify two-phase LR multipliers directly
    model = build_model(ModelConfig(name="unified_palette_cnn", base_channels=32, num_blocks=2))
    assert isinstance(model, UnifiedPaletteCNN)
    opt = torch.optim.Adam(model.build_optimizer_param_groups(1e-4, epoch_1b=1))
    assert opt.param_groups[0]["lr_mult"] == 1.0
    assert opt.param_groups[1]["lr_mult"] == STEM_PHASE1_LR_MULT
    model.update_optimizer_lrs(opt, 1e-4, epoch_1b=9)
    assert opt.param_groups[1]["lr_mult"] == STEM_PHASE2_LR_MULT
    assert pytest.approx(opt.param_groups[1]["lr"]) == 1e-4 * STEM_PHASE2_LR_MULT

    # Run 1-epoch smoke train_loop on CPU
    save_dir = tmp_path / "run_s83"
    cfg = Config(
        dataset=DatasetConfig(
            data_dir=str(tmp_path), input_size=32, target_size=16, epoch_length=2
        ),
        dataloader=DataLoaderConfig(batch_size=2, num_workers=0, shuffle=False, pin_memory=False),
        model=ModelConfig(name="unified_palette_cnn", base_channels=32, num_blocks=2),
        training=TrainingConfig(
            epochs=1,
            lr=1e-4,
            device="cpu",
            save_dir=str(save_dir),
            loss="structural_v6",
            seed=7,
            lr_schedule="cosine",
            min_lr=1e-5,
            lr_decay_start_epoch=0,
            lr_decay_end_epoch=4,
            warmup_epochs=1,
            amp="off",
        ),
        degradation=DegradationConfig(enabled=True, profile="unified_art_v1"),
    )
    train_loop(cfg, init_from=stem_ckpt, tail_init_from=tail_ckpt)
    ckpt = torch.load(save_dir / LATEST_CHECKPOINT, map_location="cpu", weights_only=False)
    assert ckpt["epoch"] == 0
    assert len(ckpt["optimizer_state_dict"]["param_groups"]) == 2
    assert ckpt["config"]["training"]["tail_init_weights"] is None

    # DENY unknown degradation profile
    with pytest.raises(ValueError, match="Unknown degradation profile"):
        DegradationConfig(profile="nonexistent_profile_xyz")  # type: ignore[arg-type]

    # Verify unified_art_v1 pipeline runs cleanly
    pipe = DegradationPipeline(DegradationConfig(enabled=True, profile="unified_art_v1"))
    img = Image.fromarray(np.full((32, 32, 3), 120, dtype=np.uint8), mode="RGB")
    out_img = pipe.apply(img)
    assert out_img.size == (32, 32)


def test_calib_art_paired_suite_and_infer_full_canvas(tmp_path: Path) -> None:
    """calib_art reference archive loads with arbitrary work count and UnifiedPaletteCNN runs infer_full_canvas."""
    archive_path = tmp_path / "calib_art-reference.zip"
    rng = np.random.default_rng(0)
    rgba = np.zeros((16, 16, 4), dtype=np.uint8)
    rgba[:, :, :3] = rng.integers(0, 255, size=(16, 16, 3), dtype=np.uint8)
    rgba[:, :, 3] = 255
    rgb = rgba[:, :, :3].copy()

    def _png_bytes(arr: np.ndarray, mode: str) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(arr, mode=mode).save(buf, format="PNG")
        return buf.getvalue()

    ref_manifest = {
        "works": [
            {
                "id": "art_sample_01",
                "title": "Art Sample 01",
                "artist": "local_artist",
                "visible": 256,
                "palette": ["000000", "ffffff"],
                "target_rgba_sha256": hashlib.sha256(rgba.tobytes()).hexdigest(),
                "input_rgb_sha256": {"clean": hashlib.sha256(rgb.tobytes()).hexdigest()},
            }
        ]
    }
    with zipfile.ZipFile(archive_path, "w") as zf:
        zf.writestr("reference.json", json.dumps(ref_manifest))
        zf.writestr("targets/art_sample_01.png", _png_bytes(rgba, "RGBA"))
        zf.writestr("inputs/art_sample_01/clean.png", _png_bytes(rgb, "RGB"))

    suite_path = tmp_path / "calib_art_suite.json"
    write_paired_suite_manifest(
        archive_path, suite_path, benchmark="calib_art", preset="full", cases=["clean"]
    )
    bench, _sha, works = load_paired_suite(suite_path)
    assert bench == "calib_art"
    assert len(works) == 1
    assert works[0]["id"] == "art_sample_01"

    model = UnifiedPaletteCNN(base_channels=32, num_blocks=2).eval()
    restored = model.infer_full_canvas(rgb, window=32, target=16, device="cpu", batch_size=2)
    assert restored.shape == (16, 16, 3)
    assert restored.dtype == np.uint8


def test_contour_barrier_receives_gradients_and_updates() -> None:
    """Zero-init barrier_scale has nonzero grad at step 0 and contour_head updates by step 1."""
    torch.manual_seed(7)
    model = UnifiedPaletteCNN(base_channels=32, num_blocks=2).train()
    # Simulate warm-started Stage 8.2 tail (fresh PalettePointerHead has zero-init projections)
    with torch.no_grad():
        model.tail_net.pointer_head.res_proj.weight.normal_(0.0, 0.05)
        model.tail_net.pointer_head.query_proj.weight.normal_(0.0, 0.05)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    x = torch.rand(2, 3, 24, 24)
    target = torch.rand(2, 3, 24, 24)

    # Step 0: pure end-to-end loss (no aux barrier supervision) must still produce nonzero grad on barrier_scale
    opt.zero_grad()
    out0 = model(x)
    loss0 = torch.nn.functional.mse_loss(out0, target)
    loss0.backward()
    assert model.barrier_scale.grad is not None
    assert float(model.barrier_scale.grad.abs().item()) > 0.0
    opt.step()
    assert float(model.barrier_scale.abs().item()) > 0.0

    # Step 1: now that barrier_scale != 0, contour_head must also receive nonzero gradients and move
    before_w = model.contour_head[0].weight.detach().clone()
    opt.zero_grad()
    out1 = model(x)
    loss1 = torch.nn.functional.mse_loss(out1, target)
    loss1.backward()
    assert model.contour_head[0].weight.grad is not None
    assert float(model.contour_head[0].weight.grad.abs().max().item()) > 0.0
    opt.step()
    assert not torch.allclose(before_w, model.contour_head[0].weight.detach())


def test_unified_default_polish_strength_resolution() -> None:
    """Updating model.default_polish_strength (as Lab does) governs forward and infer_full_canvas."""
    torch.manual_seed(11)
    model = UnifiedPaletteCNN(base_channels=32, num_blocks=2).eval()
    x = torch.rand(1, 3, 24, 24)
    img = (x[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)

    model.default_polish_strength = 0.0
    with torch.no_grad():
        out_zero = model(x)
    assert torch.allclose(out_zero, x, atol=1e-5)
    canvas_zero = model.infer_full_canvas(img, window=24, target=16, device="cpu", batch_size=2)
    assert np.array_equal(canvas_zero, img)

    model.default_polish_strength = 1.0
    with torch.no_grad():
        out_one = model(x)
    assert not torch.allclose(out_one, x, atol=1e-4)
    canvas_one = model.infer_full_canvas(img, window=24, target=16, device="cpu", batch_size=2)
    assert not np.array_equal(canvas_one, img)


def test_restore_tiled_dispatches_unified_full_canvas() -> None:
    """Standard restore_tiled routes UnifiedPaletteCNN through infer_full_canvas identically to Lab."""
    from pixelarter.inference.pipeline import restore_tiled
    from pixelarter.lab.runner import _tiled_infer

    torch.manual_seed(19)
    model = UnifiedPaletteCNN(base_channels=32, num_blocks=2).eval()
    rng = np.random.default_rng(19)
    arr = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    pil_img = Image.fromarray(arr, mode="RGB")

    via_pipeline = np.asarray(
        restore_tiled(model, pil_img, input_size=32, target_size=16, device="cpu")
    )
    via_lab = _tiled_infer(model, arr, window=32, target=16, device="cpu", batch_size=16)
    assert np.array_equal(via_pipeline, via_lab)
