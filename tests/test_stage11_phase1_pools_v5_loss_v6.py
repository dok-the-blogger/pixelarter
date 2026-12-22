"""Stage 11 Phase 1 tests: Train v6 multi-pool loader, unified_art_v5 defects, SelectiveRefinerLoss.v6."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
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
from pixelarter.data.dataset import PixelartDataset
from pixelarter.data.degradations import DegradationPipeline
from pixelarter.data.indexed import IndexedPixelartDataset
from pixelarter.data.pseudo_pixelart import (
    apply_false_bridge_split_defect,
    apply_palette_pocket_bleed,
    detect_exterior_background_mask,
)
from pixelarter.formats.pixelart import save_pixelart
from pixelarter.models.pixelart import PixelArtImage
from pixelarter.models.selective_refiner import SelectiveRefinerLoss


def _write_pixelart(path: Path, rgb: np.ndarray) -> Path:
    h, w, _ = rgb.shape
    flat = rgb.reshape(-1, 3)
    uniq, inv = np.unique(flat, axis=0, return_inverse=True)
    palette = [f"#{int(c[0]):02X}{int(c[1]):02X}{int(c[2]):02X}" for c in uniq]
    indices = inv.reshape(h, w).astype(np.int32)
    img = PixelArtImage(
        width=w,
        height=h,
        palette_mode="embedded",
        palette_id=None,
        palette=palette,
        transparent_index=None,
        indices=indices,
        metadata={},
    )
    save_pixelart(img, path)
    return path


def _make_portrait_canvas() -> np.ndarray:
    """Synthetic 48x48 portrait: dark-blue sky + blonde hair notch + multi-tone eyebrows over skin."""
    arr = np.full((48, 48, 3), (36, 45, 56), dtype=np.uint8)
    # Blonde hair silhouette with a concave notch at top-right
    arr[8:38, 12:36] = (232, 200, 140)
    arr[10:15, 28:36] = (36, 45, 56)  # concave exterior sky notch opening to right sky
    # Face skin interior
    arr[16:34, 16:32] = (238, 192, 162)
    # Left eyebrow (multi-tone 2px thick, x=18..22) and right eyebrow (x=26..30), 3px skin nose bridge at x=23..25
    arr[20, 18:23] = (44, 28, 22)
    arr[21, 18:23] = (62, 42, 34)
    arr[20, 26:31] = (48, 30, 24)
    arr[21, 26:31] = (66, 44, 36)
    return arr


def test_dataset_config_validates_stage11_pool_probs() -> None:
    cfg = DatasetConfig(
        data_dir="dummy",
        art_v4_pool_prob=0.25,
        fonts_ui_pool_prob=0.05,
        portraits_micro_pool_prob=0.20,
        complex_silhouettes_pool_prob=0.15,
    )
    assert cfg.portraits_micro_pool_prob == pytest.approx(0.20)
    assert cfg.complex_silhouettes_pool_prob == pytest.approx(0.15)

    with pytest.raises(ValueError, match="portraits_micro_pool_prob"):
        DatasetConfig(data_dir="dummy", portraits_micro_pool_prob=-0.1)

    with pytest.raises(ValueError, match="complex_silhouettes_pool_prob"):
        DatasetConfig(data_dir="dummy", complex_silhouettes_pool_prob=1.5)

    with pytest.raises(ValueError, match="positive probability for base"):
        DatasetConfig(
            data_dir="dummy",
            art_v4_pool_prob=0.40,
            fonts_ui_pool_prob=0.20,
            portraits_micro_pool_prob=0.25,
            complex_silhouettes_pool_prob=0.15,
        )


def test_indexed_dataset_multi_pool_allow_and_deny(tmp_path: Path) -> None:
    canvas = _make_portrait_canvas()
    pools = ("art_v4", "fonts_ui", "portraits_micro", "complex_silhouettes", "core_art")
    manifest = tmp_path / "train_v6.jsonl"
    lines = []
    for i, pool in enumerate(pools):
        img = canvas.copy()
        img[0, 0] = (i * 10, 10, 20)
        p = _write_pixelart(tmp_path / f"work_{pool}.pixelart", img)
        lines.append(json.dumps({"path": p.name, "pool": pool}))
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cfg = DatasetConfig(
        data_dir=str(tmp_path),
        manifest_path=str(manifest),
        input_size=32,
        target_size=16,
        epoch_length=10,
        source_format="pixelart",
        art_v4_pool_prob=0.25,
        fonts_ui_pool_prob=0.05,
        portraits_micro_pool_prob=0.25,
        complex_silhouettes_pool_prob=0.20,
    )
    ds = IndexedPixelartDataset(cfg, DegradationConfig(enabled=False))
    counts = dict.fromkeys(pools, 0)
    random.seed(1234)
    for _ in range(2000):
        chosen = ds._choose_work()
        for pool in pools:
            if chosen.name == f"work_{pool}.pixelart":
                counts[pool] += 1
                break
    assert counts["portraits_micro"] > 380
    assert counts["complex_silhouettes"] > 300
    assert counts["art_v4"] > 380
    assert counts["core_art"] > 380
    assert counts["fonts_ui"] > 50

    # DENY: missing portraits_micro pool raises ValueError when prob > 0
    bad_manifest = tmp_path / "missing_portraits.jsonl"
    bad_manifest.write_text(
        "\n".join(line for line in lines if "portraits_micro" not in line) + "\n",
        encoding="utf-8",
    )
    bad_cfg = DatasetConfig(
        data_dir=str(tmp_path),
        manifest_path=str(bad_manifest),
        source_format="pixelart",
        portraits_micro_pool_prob=0.20,
    )
    with pytest.raises(ValueError, match="portraits_micro"):
        IndexedPixelartDataset(bad_cfg, DegradationConfig(enabled=False))

    # DENY: raster fallback rejects portraits_micro_pool_prob > 0
    raster_dir = tmp_path / "raster"
    raster_dir.mkdir()
    Image.fromarray(canvas, mode="RGB").save(raster_dir / "sample.png")
    with pytest.raises(ValueError, match="portraits_micro sampling requires"):
        PixelartDataset(
            DatasetConfig(
                data_dir=str(raster_dir),
                source_format="raster",
                portraits_micro_pool_prob=0.15,
            ),
            DegradationConfig(enabled=False),
        )


def test_palette_pocket_bleed_allow_and_deny() -> None:
    arr = _make_portrait_canvas()
    # Add an isolated 1px star in the foreground that must remain locked
    arr[30, 20] = (255, 255, 255)
    ext_bg = detect_exterior_background_mask(arr)
    assert ext_bg[0, 0]
    assert ext_bg[12, 30]  # concave exterior notch is detected as exterior bg
    assert not ext_bg[24, 24]  # face skin is interior foreground

    rng = np.random.default_rng(42)
    out, bleed_mask = apply_palette_pocket_bleed(arr, rng=rng)
    assert bleed_mask.shape == arr.shape[:2]
    assert np.array_equal(bleed_mask, np.any(out != arr, axis=2))
    assert int(bleed_mask.sum()) >= 2
    # DENY: exterior background pixels and isolated 1px stars are never overwritten
    assert not np.any(bleed_mask & ext_bg)
    assert not bleed_mask[30, 20]
    assert np.array_equal(out[30, 20], arr[30, 20])


def test_false_bridge_split_defect_allow_and_deny() -> None:
    # Clean skin canvas with two opposing multi-tone 2px eyebrows separated by a 3px nose bridge
    arr = np.full((32, 32, 3), (238, 192, 162), dtype=np.uint8)
    arr[14, 8:14] = (44, 28, 22)
    arr[15, 8:14] = (62, 42, 34)
    arr[14, 17:23] = (48, 30, 24)
    arr[15, 17:23] = (66, 44, 36)
    # Isolated 1px highlight pixel must remain untouched
    arr[24, 15] = (255, 255, 255)
    rng = np.random.default_rng(7)
    out, split_mask = apply_false_bridge_split_defect(arr, rng=rng)
    assert split_mask.shape == arr.shape[:2]
    assert np.array_equal(split_mask, np.any(out != arr, axis=2))
    assert int(split_mask.sum()) >= 1
    assert bool(split_mask[14:16, 14:17].any())
    assert np.array_equal(out[24, 15], arr[24, 15])

    # DENY: uniform flat canvas produces zero bridges
    flat = np.full((32, 32, 3), (120, 120, 120), dtype=np.uint8)
    flat_out, flat_mask = apply_false_bridge_split_defect(flat, rng=np.random.default_rng(7))
    assert not flat_mask.any()
    assert np.array_equal(flat_out, flat)


def test_unified_art_v5_emits_masks_and_modes() -> None:
    pipe = DegradationPipeline(DegradationConfig(enabled=True, profile="unified_art_v5"))
    img = Image.fromarray(_make_portrait_canvas(), mode="RGB")
    seen_bleed = False
    seen_split = False
    seen_smooth = False
    seen_clean = False
    random.seed(2026)
    for _ in range(80):
        out, mode, is_clean, b_mask, s_mask = pipe.apply_with_masks(img)
        assert out.size == img.size
        if is_clean:
            seen_clean = True
        if mode >= 0.5:
            seen_smooth = True
        if b_mask is not None and b_mask.any():
            seen_bleed = True
        if s_mask is not None and s_mask.any():
            seen_split = True
    assert seen_bleed and seen_split and seen_smooth and seen_clean


def test_selective_refiner_loss_v6_seed_logit_boost_and_v5_parity() -> None:
    loss_v5 = SelectiveRefinerLoss.v5()
    loss_v6 = SelectiveRefinerLoss.v6()

    b, h, w = 1, 16, 16
    target = torch.full((b, 3, h, w), 0.80)
    # Include sky (0.15) and eyebrow (0.20) in target's valid image palette
    target[:, :, 0:2, 0:2] = 0.15
    target[:, :, 12:14, 12:14] = 0.20
    f_raw = target.clone()
    # Inject a dark-blue sky bleed pocket at (2:4, 2:4) and a monobrow false bridge at (8:10, 8:10)
    f_raw[:, :, 2:4, 2:4] = 0.15
    f_raw[:, :, 8:10, 8:10] = 0.20

    bleed_mask = torch.zeros((b, 1, h, w))
    bleed_mask[:, :, 2:4, 2:4] = 1.0
    split_mask = torch.zeros((b, 1, h, w))
    split_mask[:, :, 8:10, 8:10] = 1.0

    # Proposed RGB matches target perfectly, but edit_logits is stuck at +2.0 (p=0.88 < 0.99 seed)
    proposed = target.clone()
    logits_v5 = torch.full((b, 1, h, w), -4.0, requires_grad=True)
    with torch.no_grad():
        logits_v5[:, :, 2:4, 2:4] = 2.0
        logits_v5[:, :, 8:10, 8:10] = 2.0
    logits_v6 = logits_v5.detach().clone().requires_grad_(True)

    # PARITY: v5 gives identical loss with or without v6 masks
    tot_v5_none, _ = loss_v5(f_raw, logits_v5, proposed, f_raw, target)
    tot_v5_masked, _ = loss_v5(
        f_raw,
        logits_v5,
        proposed,
        f_raw,
        target,
        bleed_mask=bleed_mask,
        bridge_split_mask=split_mask,
    )
    assert torch.allclose(tot_v5_none, tot_v5_masked, atol=1e-7)

    # ALLOW: v6 applies strictly stronger negative gradient on logits at bleed & split errors
    tot_v5_none.backward()
    tot_v6, comps_v6 = loss_v6(
        f_raw,
        logits_v6,
        proposed,
        f_raw,
        target,
        bleed_mask=bleed_mask,
        bridge_split_mask=split_mask,
    )
    tot_v6.backward()
    assert comps_v6["bleed_f_error_pixels"] == pytest.approx(4.0)
    assert comps_v6["split_f_error_pixels"] == pytest.approx(4.0)
    assert logits_v6.grad is not None and logits_v5.grad is not None
    # More negative gradient => stronger push upward toward helpful_seed_logit_target=5.0
    assert float(logits_v6.grad[:, :, 2:4, 2:4].mean()) < float(
        logits_v5.grad[:, :, 2:4, 2:4].mean()
    )
    assert float(logits_v6.grad[:, :, 8:10, 8:10].mean()) < float(
        logits_v5.grad[:, :, 8:10, 8:10].mean()
    )

    # DENY: when F_raw is already right on bleed/split pixels, bleed_err and split_err are 0
    _, comps_right = loss_v6(
        target,
        logits_v6.detach(),
        proposed,
        target,
        target,
        bleed_mask=bleed_mask,
        bridge_split_mask=split_mask,
    )
    assert comps_right["bleed_f_error_pixels"] == pytest.approx(0.0)
    assert comps_right["split_f_error_pixels"] == pytest.approx(0.0)


def test_dok_runner_preflight_accepts_stage11_phase1_config(tmp_path: Path) -> None:
    """Verify Dok Models dok_runner preflight validates Stage 11 Phase 1 config cleanly."""
    canvas = _make_portrait_canvas()
    ds_dir = tmp_path / "train_v6"
    ds_dir.mkdir()
    lines = []
    for pool in ("art_v4", "fonts_ui", "portraits_micro", "complex_silhouettes", "core_art"):
        p = _write_pixelart(ds_dir / f"{pool}.pixelart", canvas)
        lines.append(json.dumps({"path": p.name, "pool": pool}))
    manifest_path = ds_dir / "manifest.jsonl"
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cfg = Config(
        dataset=DatasetConfig(
            data_dir=str(ds_dir),
            manifest_path=str(manifest_path),
            input_size=64,
            target_size=16,
            epoch_length=16,
            source_format="pixelart",
            art_v4_pool_prob=0.25,
            fonts_ui_pool_prob=0.05,
            portraits_micro_pool_prob=0.20,
            complex_silhouettes_pool_prob=0.15,
        ),
        dataloader=DataLoaderConfig(batch_size=2, num_workers=0, pin_memory=False, prefetch_factor=None),
        model=ModelConfig(
            name="selective_multiscale_refiner_cnn",
            base_channels=32,
            num_blocks=2,
            curve_context_blocks=1,
            film_conditioning=True,
            region_aware_context=True,
        ),
        training=TrainingConfig(
            epochs=2,
            lr=1e-4,
            device="cpu",
            save_dir=str(tmp_path / "runs"),
            loss="selective_refiner_v6",
            seed=1101,
            amp="off",
        ),
        degradation=DegradationConfig(enabled=True, profile="unified_art_v5"),
    )
    import yaml

    cfg_path = tmp_path / "stage11_phase1.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "dataset": cfg.dataset.__dict__,
                "dataloader": cfg.dataloader.__dict__,
                "model": cfg.model.__dict__,
                "training": {
                    k: v
                    for k, v in cfg.training.__dict__.items()
                    if v is not None or k in ("seed", "stem_lr_mult")
                },
                "degradation": {
                    **cfg.degradation.__dict__,
                    "scale_range": list(cfg.degradation.scale_range),
                    "noise_var_range": list(cfg.degradation.noise_var_range),
                },
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "preflight_out"
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "pixelarter.dok_runner",
            "preflight",
            "--config",
            str(cfg_path),
            "--out-dir",
            str(out_dir),
            "--device",
            "cpu",
        ],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert res.returncode == 0, f"preflight failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    receipt = json.loads((out_dir / "preflight_receipt.json").read_text(encoding="utf-8"))
    assert receipt["schema_version"] == "dok_preflight_receipt/v1"
    assert receipt["parameter_count"] > 0
    assert receipt["resume_verified"] is True
    assert receipt["resume_max_abs_diff"] == 0.0
