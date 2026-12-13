"""Tests for Stage 8.4: unified_art_v2, structural_v7 (dither-aware), stem_lr_mult, art_v4_pool_prob, and calib_art_quasi."""

from __future__ import annotations

import json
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
from pixelarter.data.indexed import IndexedPixelartDataset
from pixelarter.data.pseudo_pixelart import (
    _pack_rgb,
    apply_dither_to_gradient_mush,
    apply_pseudo_pixelart_v3_defects,
    apply_systemic_contour_defects,
    detect_dither_zones,
)
from pixelarter.formats.pixelart import save_pixelart
from pixelarter.lab.paired import (
    QUASI_ART_CASES,
    load_paired_suite,
    write_paired_dir_suite_manifest,
)
from pixelarter.models.pixelart import PixelArtImage
from pixelarter.models.unified_palette import UnifiedPaletteCNN
from pixelarter.training.loop import LATEST_CHECKPOINT, train_loop
from pixelarter.training.structural_loss import (
    UnifiedArtDitherLoss,
    UnifiedContourArtLoss,
    dither_zone_map,
    srgb_to_oklab,
)


def _make_dither_and_contour_array() -> np.ndarray:
    """Create a 24x24 RGB image with:
    - 8x8 checkerboard dithering patch at [2:10, 2:10]
    - 1px isolated accent dot at (18, 18)
    - 1px horizontal thin stroke at row 14, cols 2..10
    - 1px diagonal contour line at (16+i, 2+i) for i in 0..5
    """
    arr = np.full((24, 24, 3), (30, 40, 60), dtype=np.uint8)
    # 8x8 checkerboard dithering
    for y in range(2, 10):
        for x in range(2, 10):
            arr[y, x] = (230, 210, 180) if (y + x) % 2 == 0 else (70, 90, 130)
    # 1px horizontal stroke
    arr[14, 2:11] = (240, 240, 240)
    # 1px diagonal contour line inside solid background
    for i in range(6):
        arr[16 + i, 2 + i] = (220, 80, 60)
    # Isolated 1px accent dot
    arr[18, 18] = (255, 255, 0)
    return arr


def _make_work(path: Path, arr: np.ndarray) -> None:
    flat = arr.reshape(-1, 3)
    uniq, inv = np.unique(flat, axis=0, return_inverse=True)
    palette = [f"#{int(c[0]):02x}{int(c[1]):02x}{int(c[2]):02x}" for c in uniq]
    work = PixelArtImage(
        width=arr.shape[1],
        height=arr.shape[0],
        palette_mode="embedded",
        palette_id=None,
        palette=palette,
        transparent_index=None,
        indices=inv.reshape(arr.shape[:2]).astype(np.uint8),
    )
    save_pixelart(work, str(path))


def test_detect_dither_zones_separates_dither_from_strokes_diagonals_and_1px_dots() -> None:
    """detect_dither_zones fires on 2x2 checkerboard and excludes 1px dots, horizontal/diagonal strokes."""
    arr = _make_dither_and_contour_array()
    mask = detect_dither_zones(_pack_rgb(arr))

    # Interior and edges of 8x8 checkerboard are detected
    assert mask[3:9, 3:9].all()
    assert mask[2:10, 2:10].mean() > 0.9
    # Horizontal thin stroke is NOT dither
    assert not mask[14, 2:11].any()
    # 1px diagonal line is NOT dither
    for i in range(6):
        assert not mask[16 + i, 2 + i]
    # Isolated 1px dot is NOT dither
    assert not mask[18, 18]


def test_dither_mush_and_systemic_contour_preserve_isolated_1px() -> None:
    """Dither-to-gradient mush and systemic contour defects modify targets while locking 1px accents."""
    arr = _make_dither_and_contour_array()
    rng = np.random.default_rng(123)

    mushed = apply_dither_to_gradient_mush(arr, rng=rng)
    assert mushed.shape == arr.shape and mushed.dtype == np.uint8
    # Dither patch was smoothed into intermediate tones
    assert not np.array_equal(mushed[3:9, 3:9], arr[3:9, 3:9])
    # Isolated 1px dot strictly preserved
    assert tuple(mushed[18, 18]) == tuple(arr[18, 18])

    contoured = apply_systemic_contour_defects(arr, rng=np.random.default_rng(456))
    assert contoured.shape == arr.shape and contoured.dtype == np.uint8
    assert tuple(contoured[18, 18]) == tuple(arr[18, 18])

    pil_out = apply_pseudo_pixelart_v3_defects(Image.fromarray(arr, mode="RGB"))
    assert pil_out.size == (24, 24)
    assert tuple(np.asarray(pil_out)[18, 18]) == tuple(arr[18, 18])


def test_structural_v7_zero_anchored_and_fixes_dither_pal_gate() -> None:
    """structural_v7 satisfies L(T, T)==0, grad==0, and keeps full pal_gate on 2x2 dithering."""
    arr = _make_dither_and_contour_array()
    target = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float().div(255.0)

    loss_v7 = UnifiedArtDitherLoss()
    pred_exact = target.clone().requires_grad_(True)
    val_zero, comps = loss_v7.forward_with_components(pred_exact, target)
    assert set(comps.keys()) == {"pixel", "pair", "pal", "mse"}
    assert abs(val_zero.item()) < 1e-6
    val_zero.backward()
    assert pred_exact.grad is not None
    assert pred_exact.grad.abs().max().item() < 1e-6

    # Verify dither_zone_map matches geometric separation in PyTorch
    t_bhwc = target.permute(0, 2, 3, 1)
    t_ok = srgb_to_oklab(t_bhwc)
    d_map = dither_zone_map(t_bhwc, t_ok)
    assert d_map[0, 3:9, 3:9].min().item() > 0.99
    assert d_map[0, 14, 5].item() == 0.0  # 1px horizontal stroke
    assert d_map[0, 18, 18].item() == 0.0  # 1px isolated dot
    assert d_map[0, 18, 4].item() == 0.0  # 1px diagonal line

    # Muddy mid-tone collapse inside dither zone must be penalized MORE strongly in v7 than v6
    pred_mush = target.clone()
    mid_tone = 0.5 * (
        torch.tensor([230.0, 210.0, 180.0]) + torch.tensor([70.0, 90.0, 130.0])
    ).view(1, 3, 1, 1) / 255.0
    pred_mush[:, :, 3:9, 3:9] = mid_tone

    loss_v6 = UnifiedContourArtLoss()
    l_v6, c_v6 = loss_v6.forward_with_components(pred_mush, target)
    l_v7, c_v7 = loss_v7.forward_with_components(pred_mush, target)
    assert c_v7["pal"] > c_v6["pal"], "v7 must restore pal_gate=1.0 on 2x2 dithering"
    assert l_v7.item() > l_v6.item(), "v7 must penalize dither mush stronger than v6"


def test_unified_art_v2_pipeline_and_config_yaml() -> None:
    """Stage 8.4 YAML config loads cleanly and unified_art_v2 degradation pipeline runs."""
    cfg = load_config("configs/unified_palette_stage84_train.yaml")
    assert cfg.degradation.profile == "unified_art_v2"
    assert cfg.training.loss == "structural_v7"
    assert cfg.training.stem_lr_mult == pytest.approx(0.55)
    assert cfg.dataset.art_v4_pool_prob == pytest.approx(0.50)

    pipe = DegradationPipeline(DegradationConfig(enabled=True, profile="unified_art_v2"))
    assert pipe.uses_detail_oversampling()
    assert pipe.uses_reflect_mcu_context()
    assert pipe.sparse_replacement_prob() == pytest.approx(0.03)

    img = Image.fromarray(_make_dither_and_contour_array(), mode="RGB")
    for _ in range(25):
        out = pipe.apply(img)
        assert out.size == (24, 24)


def test_stem_lr_mult_override_and_art_v4_pool_prob(tmp_path: Path) -> None:
    """stem_lr_mult overrides 2-phase stem LR; art_v4_pool_prob=0.50 balances sampling."""
    # 1) stem_lr_mult override on UnifiedPaletteCNN
    model = UnifiedPaletteCNN(base_channels=32, num_blocks=2)
    opt = torch.optim.Adam(model.build_optimizer_param_groups(1e-4, epoch_1b=1, stem_lr_mult=0.55))
    assert opt.param_groups[1]["lr_mult"] == pytest.approx(0.55)
    assert opt.param_groups[1]["lr"] == pytest.approx(5.5e-5)
    model.update_optimizer_lrs(opt, 1e-4, epoch_1b=12, stem_lr_mult=0.55)
    assert opt.param_groups[1]["lr_mult"] == pytest.approx(0.55)

    # 2) art_v4_pool_prob=0.50 empirical sampling check
    base_arr = np.full((24, 24, 3), 20, dtype=np.uint8)
    art_arr = np.full((24, 24, 3), 235, dtype=np.uint8)
    _make_work(tmp_path / "base_0.pixelart", base_arr)
    _make_work(tmp_path / "art_0.pixelart", art_arr)

    rows = [json.dumps({"path": "base_0.pixelart"}) for _ in range(9)]
    rows.append(json.dumps({"path": "art_0.pixelart", "pool": "art_v4"}))
    manifest = tmp_path / "mix50.jsonl"
    manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")

    ds = IndexedPixelartDataset(
        DatasetConfig(
            data_dir=str(manifest),
            input_size=16,
            target_size=8,
            epoch_length=400,
            art_v4_pool_prob=0.50,
        ),
        DegradationConfig(enabled=False),
    )
    art_hits = sum(1 for i in range(400) if ds[i]["target_rgb"].mean().item() > 0.5)
    assert 155 <= art_hits <= 245, f"Expected ~200 art_v4 hits (50%), got {art_hits}/400"

    # 3) Smoke train_loop warm-starting UnifiedPaletteCNN from a UnifiedPaletteCNN checkpoint
    s83_ckpt = tmp_path / "s83_latest.pth"
    torch.save({"model_state_dict": model.state_dict()}, s83_ckpt)
    save_dir = tmp_path / "run_s84"
    cfg = Config(
        dataset=DatasetConfig(
            data_dir=str(manifest),
            input_size=32,
            target_size=16,
            epoch_length=2,
            art_v4_pool_prob=0.50,
        ),
        dataloader=DataLoaderConfig(batch_size=2, num_workers=0, shuffle=False, pin_memory=False),
        model=ModelConfig(name="unified_palette_cnn", base_channels=32, num_blocks=2),
        training=TrainingConfig(
            epochs=1,
            lr=1e-4,
            device="cpu",
            save_dir=str(save_dir),
            loss="structural_v7",
            seed=7,
            lr_schedule="cosine",
            min_lr=1e-5,
            lr_decay_start_epoch=0,
            lr_decay_end_epoch=4,
            warmup_epochs=1,
            amp="off",
            stem_lr_mult=0.55,
        ),
        degradation=DegradationConfig(enabled=True, profile="unified_art_v2"),
    )
    train_loop(cfg, init_from=s83_ckpt)
    ckpt = torch.load(save_dir / LATEST_CHECKPOINT, map_location="cpu", weights_only=False)
    assert ckpt["epoch"] == 0
    assert ckpt["optimizer_state_dict"]["param_groups"][1]["lr_mult"] == pytest.approx(0.55)


def test_calib_art_quasi_paired_suite_deterministic(tmp_path: Path) -> None:
    """calib_art_quasi generates all 6 quasi-art cases deterministically from local .pixelart works."""
    works_dir = tmp_path / "works"
    works_dir.mkdir()
    _make_work(works_dir / "artistA_01.pixelart", _make_dither_and_contour_array())

    suite_path = tmp_path / "paired_suite.json"
    manifest = write_paired_dir_suite_manifest(
        works_dir, suite_path, benchmark="calib_art_quasi", preset="quasi_art"
    )
    assert manifest["cases"] == list(QUASI_ART_CASES)

    bench1, sha1, works1 = load_paired_suite(suite_path)
    bench2, sha2, works2 = load_paired_suite(suite_path)
    assert bench1 == "calib_art_quasi"
    assert sha1 == sha2
    assert len(works1) == 1
    assert set(works1[0]["inputs"].keys()) == set(QUASI_ART_CASES)
    for case in QUASI_ART_CASES:
        assert np.array_equal(works1[0]["inputs"][case], works2[0]["inputs"][case])
