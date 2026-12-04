import random
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from pixelarter.config import DatasetConfig, DegradationConfig, load_config
from pixelarter.data.dataset import PixelartDataset
from pixelarter.data.degradations import DegradationPipeline
from pixelarter.data.indexed import IndexedPixelartDataset
from pixelarter.formats.pixelart import save_pixelart
from pixelarter.models.pixelart import PixelArtImage

PROFILE = "near_pixelart_rescale_v1"


@pytest.mark.parametrize(("axes", "reduced"), [
    ("x", (122, 80)), ("y", (128, 76)), ("xy", (122, 76)),
])
def test_resize_axes_and_original_grid(monkeypatch, axes, reduced):
    cfg = load_config(Path(__file__).parents[1] / "configs/residual_near_pixelart_rescale_train.yaml")
    assert cfg.degradation.profile == PROFILE
    pipeline = DegradationPipeline(cfg.degradation)
    monkeypatch.setattr(random, "random", lambda: 0.299)
    monkeypatch.setattr(random, "choice", lambda options: axes)
    monkeypatch.setattr(random, "randint", lambda low, high: high)
    pixels = np.random.default_rng(23).integers(256, size=(80, 128, 3), dtype=np.uint8)
    original = Image.fromarray(pixels)
    result = pipeline.apply(original)
    expected = original.resize(reduced, Image.Resampling.BILINEAR)
    expected = expected.resize(original.size, Image.Resampling.BILINEAR)
    np.testing.assert_array_equal(result, expected)
    assert not np.array_equal(result, pixels)
    np.testing.assert_array_equal(original, pixels)


@pytest.mark.parametrize(("size", "expected"), [
    ((19, 19), None), ((19, 20), (19, 19)), ((51, 1), (49, 1)),
])
def test_short_axis_never_overcompressed(monkeypatch, size, expected):
    pipeline = DegradationPipeline(DegradationConfig(profile=PROFILE))
    monkeypatch.setattr(random, "random", lambda: 0)
    monkeypatch.setattr(random, "randint", lambda low, high: low)
    assert pipeline.sample_rescale_size(size) == expected


def test_other_samples_use_the_hard_mix(monkeypatch):
    pipeline = DegradationPipeline(DegradationConfig(profile=PROFILE))
    original = Image.new("RGB", (64, 32))
    draws = iter([0.30, 0.10])  # Non-resize branch, then a clean hard-profile sample.
    monkeypatch.setattr(random, "random", lambda: next(draws))
    assert pipeline.apply(original) is original
    assert list(draws) == []


@pytest.mark.parametrize("source_format", ["pixelart", "raster"])
def test_loader_uses_whole_work_resampling_phase(tmp_path, monkeypatch, source_format):
    # A crop that starts on an odd coordinate exposes resampling a patch on its own grid.
    y, x = np.indices((79, 125))
    indices = ((x + 3 * y) % 5 < 2).astype(np.uint8)
    colors = ["#ff00ff", "#e0f8d0"]
    art = PixelArtImage(125, 79, "embedded", None, colors, 0, indices)
    save_pixelart(art, str(tmp_path / "sprite.pixelart"))
    rgb = np.array([[0, 0, 0], [224, 248, 208]], dtype=np.uint8)[indices]
    original = Image.fromarray(rgb)
    original.save(tmp_path / "sprite.png")
    config = DatasetConfig(str(tmp_path), source_format=source_format)
    degradation = DegradationConfig(profile=PROFILE)
    # Exercise both loaders with the same global resize and the same 32x32 window.
    def choose_size(self, size):
        assert size == original.size
        return (120, 77)

    monkeypatch.setattr(DegradationPipeline, "sample_rescale_size", choose_size)
    if source_format == "pixelart":
        origins = iter([21, 27])
        monkeypatch.setattr("pixelarter.data.indexed.randint", lambda low, high: next(origins))
        sample = IndexedPixelartDataset(config, degradation)[0]
        inputs, target = sample["input_rgb"], sample["target_rgb"]
        labels = torch.from_numpy(indices[21:37, 27:43]).long()
        torch.testing.assert_close(sample["target_indices"], labels)
        torch.testing.assert_close(sample["transparent_mask"], labels == 0)
        assert sample["valid_mask"].all()
    else:
        origins = iter([13, 19])
        monkeypatch.setattr(random, "randint", lambda low, high: next(origins))
        inputs, target = PixelartDataset(config, degradation)[0]
    small = original.resize((120, 77), Image.Resampling.BILINEAR)
    resampled = small.resize(original.size, Image.Resampling.BILINEAR)
    torch.testing.assert_close(inputs, to_tensor(resampled.crop((19, 13, 51, 45))))
    torch.testing.assert_close(target, to_tensor(original.crop((27, 21, 43, 37))))
