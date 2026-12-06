"""Tests for training throughput optimizations: compact cache, O(k) sparse patches, DataLoader persistence, and safe AMP."""

from __future__ import annotations

import json
import random
from pathlib import Path
from unittest.mock import patch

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
from pixelarter.data.indexed import (
    IndexedPixelartDataset,
    _apply_patch_replacements,
    _compact_index_dtype,
    _context_axis,
    _decode_work,
    _isolated_coords_from_indices,
)
from pixelarter.data.single_pixel import isolated_single_pixel_mask
from pixelarter.formats.pixelart import load_pixelart, save_pixelart
from pixelarter.models.pixelart import PixelArtImage
from pixelarter.models.residual import ResidualCNN
from pixelarter.training.loop import (
    LATEST_CHECKPOINT,
    TRAINING_METRICS_FILE,
    _build_dataloader,
    _resolve_amp_dtype,
    train_loop,
)
from pixelarter.training.structural_loss import (
    HybridStructuralPixelartLoss,
    StructuralPixelartLoss,
    target_isolation_map,
)


def test_default_cache_budget_and_compact_index_dtypes(tmp_path: Path) -> None:
    cfg = DatasetConfig(data_dir=str(tmp_path))
    assert cfg.pixelart_cache_mib == 512
    assert _compact_index_dtype(16) == np.dtype(np.uint8)
    assert _compact_index_dtype(256) == np.dtype(np.uint8)
    assert _compact_index_dtype(257) == np.dtype(np.uint16)
    assert _compact_index_dtype(65536) == np.dtype(np.int32)

    rows = np.zeros((128, 128), dtype=np.int32)
    rows[10, 20] = 1
    work = PixelArtImage(128, 128, "embedded", None, ["#112233", "#ff0044"], None, rows)
    path = tmp_path / "work.pixelart"
    save_pixelart(work, str(path))

    decoded = _decode_work(path)
    assert decoded.indices.dtype == np.uint8
    assert decoded.visible_coords is None
    assert decoded.visible_count == 128 * 128
    assert decoded.isolated_coords.tolist() == [[10, 20]]


def test_index_space_isolated_coords_matches_rgb_with_duplicate_palette_and_transparency() -> None:
    rng = np.random.default_rng(1234)
    # Slots 0 and 2 share identical RGB (#102030); slot 3 is transparent.
    palette = np.array(
        [[16, 32, 48], [240, 10, 20], [16, 32, 48], [255, 0, 255], [20, 220, 180]],
        dtype=np.uint8,
    )
    indices = rng.integers(0, len(palette), size=(37, 43), dtype=np.uint8)
    for transparent in (None, 3):
        rgb = palette[indices].copy()
        if transparent is not None:
            vis = indices != transparent
            rgb[~vis] = 0
        else:
            vis = np.ones(indices.shape, dtype=bool)
        expected = np.argwhere(isolated_single_pixel_mask(rgb, vis))
        actual = _isolated_coords_from_indices(indices, palette, transparent)
        np.testing.assert_array_equal(actual, expected)


def test_patch_local_replacements_match_whole_work_slice_including_border_clamping() -> None:
    palette = np.array([[10, 20, 30], [200, 100, 50], [0, 0, 0]], dtype=np.uint8)
    indices = np.zeros((20, 24), dtype=np.uint8)
    indices[0, 0] = 1
    indices[5, 7] = 1
    indices[12, 19] = 2
    transparent = 2

    replacements = [
        (0, 0, (255, 12, 34)),   # border cell repeated by edge clamping when crop extends < 0
        (5, 7, (11, 222, 99)),   # interior hit
        (19, 23, (77, 88, 99)),  # outside crop window
    ]
    ys, y_valid = _context_axis(20, 32, 16, anchor=0)
    xs, x_valid = _context_axis(24, 32, 16, anchor=0)
    valid = y_valid[:, None] & x_valid

    # Reference whole-work corruption + crop
    full_rgb = palette[indices].copy()
    full_rgb[indices == transparent] = 0
    for ry, rx, new_rgb in replacements:
        full_rgb[ry, rx] = new_rgb
    expected = full_rgb[np.ix_(ys, xs)].copy()
    expected[~valid] = 0

    # Patch-local corruption
    patch_indices = indices[np.ix_(ys, xs)].copy()
    patch_indices[~valid] = transparent
    patch_rgb = palette[patch_indices].copy()
    patch_rgb[patch_indices == transparent] = 0
    actual = _apply_patch_replacements(patch_rgb, ys, xs, valid, transparent, replacements)

    np.testing.assert_array_equal(actual, expected)


def test_raster_dataset_sparse_replacements_work_without_full_copy(tmp_path: Path) -> None:
    arr = np.full((64, 64, 3), (30, 60, 90), dtype=np.uint8)
    arr[:, 32:] = (210, 180, 150)
    Image.fromarray(arr).save(tmp_path / "sample.png")

    ds = PixelartDataset(
        DatasetConfig(
            data_dir=str(tmp_path),
            input_size=32,
            target_size=16,
            epoch_length=40,
            source_format="raster",
        ),
        DegradationConfig(profile="near_pixelart_v2"),
    )
    random.seed(99)
    for i in range(40):
        inp, tgt = ds[i]
        assert inp.shape == (3, 32, 32)
        assert tgt.shape == (3, 16, 16)
        assert inp.dtype == tgt.dtype == torch.float32


def test_persistent_workers_preserve_work_cache_across_epochs(tmp_path: Path) -> None:
    rows = np.zeros((32, 32), dtype=np.uint8)
    rows[16, 16] = 1
    work = PixelArtImage(32, 32, "embedded", None, ["#204060", "#fa2020"], None, rows)
    save_pixelart(work, str(tmp_path / "sprite.pixelart"))

    ds = PixelartDataset(
        DatasetConfig(data_dir=str(tmp_path), input_size=32, target_size=16, epoch_length=8),
        DegradationConfig(profile="near_pixelart_v2"),
    )
    dl_cfg = DataLoaderConfig(batch_size=4, num_workers=1, shuffle=True, persistent_workers=True)
    loader, pin_mem = _build_dataloader(ds, dl_cfg, torch.device("cpu"))
    assert loader.persistent_workers is True
    assert pin_mem is False

    batches_ep1 = list(loader)
    batches_ep2 = list(loader)
    assert len(batches_ep1) == len(batches_ep2) == 2
    assert batches_ep1[0][0].shape == (4, 3, 32, 32)

    # num_workers=0 safely disables persistent_workers and prefetch_factor
    loader0, _ = _build_dataloader(
        ds, DataLoaderConfig(batch_size=4, num_workers=0), torch.device("cpu")
    )
    assert loader0.persistent_workers is False
    assert loader0.prefetch_factor is None


def test_vectorized_isolation_map_and_bf16_autocast_preserve_exact_zero_loss() -> None:
    patch_t = torch.full((2, 3, 16, 16), 0.75, dtype=torch.float32)
    patch_t[:, :, 8, 8] = torch.tensor([0.95, 0.05, 0.10]).view(1, 3)

    iso = target_isolation_map(patch_t.permute(0, 2, 3, 1))
    assert iso.shape == (2, 16, 16)
    assert float(iso[0, 8, 8].item()) > 0.5
    assert float(iso[0, 0, 0].item()) == pytest.approx(0.0, abs=1e-7)

    model = ResidualCNN(base_channels=16, num_blocks=2, head_type="rgb")
    model.train()
    x = torch.full((2, 3, 32, 32), 0.75, dtype=torch.float32)
    x[:, :, 16, 16] = torch.tensor([0.95, 0.05, 0.10]).view(1, 3)
    target = x[:, :, 8:24, 8:24].clone()

    for loss_cls in (StructuralPixelartLoss, HybridStructuralPixelartLoss):
        criterion = loss_cls()
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            out = model(x)
            assert out.dtype == torch.float32
            cropped = out[:, :, 8:24, 8:24]
            loss, comps = criterion.forward_with_components(cropped, target)
        assert loss.dtype == torch.float32
        assert loss.item() == pytest.approx(0.0, abs=1e-7)
        assert all(v == pytest.approx(0.0, abs=1e-7) for v in comps.values())


def test_amp_resolution_and_legacy_resume_guard(tmp_path: Path) -> None:
    t_auto = TrainingConfig(amp="auto")
    assert _resolve_amp_dtype(t_auto, torch.device("cpu")) is None
    with patch("torch.cuda.is_bf16_supported", return_value=True):
        assert _resolve_amp_dtype(t_auto, torch.device("cuda")) == torch.bfloat16
        assert (
            _resolve_amp_dtype(t_auto, torch.device("cuda"), legacy_resume_without_amp=True)
            is None
        )
    with patch("torch.cuda.is_bf16_supported", return_value=False):
        assert _resolve_amp_dtype(t_auto, torch.device("cuda")) is None

    assert _resolve_amp_dtype(TrainingConfig(amp="fp16"), torch.device("cuda")) == torch.float16
    assert _resolve_amp_dtype(TrainingConfig(amp="off"), torch.device("cuda")) is None
    with pytest.raises(ValueError, match="amp"):
        TrainingConfig(amp="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="prefetch_factor"):
        DataLoaderConfig(prefetch_factor=0)

    # Verify training_metrics.json records amp_dtype cleanly
    rows = np.zeros((32, 32), dtype=np.uint8)
    save_pixelart(
        PixelArtImage(32, 32, "embedded", None, ["#334455"], None, rows),
        str(tmp_path / "solid.pixelart"),
    )
    run_dir = tmp_path / "run"
    cfg = Config(
        dataset=DatasetConfig(data_dir=str(tmp_path), epoch_length=4),
        dataloader=DataLoaderConfig(batch_size=2, num_workers=0),
        model=ModelConfig(name="residual_cnn", base_channels=8, num_blocks=1),
        training=TrainingConfig(epochs=1, device="cpu", save_dir=str(run_dir), loss="structural_v2"),
        degradation=DegradationConfig(enabled=False),
    )
    train_loop(cfg)
    assert (run_dir / LATEST_CHECKPOINT).is_file()
    metrics = json.loads((run_dir / TRAINING_METRICS_FILE).read_text(encoding="utf-8"))
    assert metrics["amp_dtype"] == "float32"

    # Also ensure load_pixelart is called only once on repeated draws from cache
    ds = IndexedPixelartDataset(DatasetConfig(str(tmp_path), epoch_length=4), DegradationConfig(enabled=False))
    with patch("pixelarter.data.indexed.load_pixelart", wraps=load_pixelart) as mocked_load:
        for i in range(4):
            _ = ds[i]
    assert mocked_load.call_count == 1
