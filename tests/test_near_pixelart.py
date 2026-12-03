import hashlib
import io
import random
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader

from pixelarter.config import DegradationConfig, load_config
from pixelarter.data.degradations import DegradationPipeline
from pixelarter.training.loop import train_loop

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("draw", "operation"),
    [(0.0, "clean"), (0.499999, "clean"), (0.5, "blur"), (0.749999, "blur"),
     (0.75, "jpeg"), (0.999999, "jpeg")],
)
def test_near_pixelart_selects_one_native_grid_operation(monkeypatch, draw, operation):
    pixels = np.arange(32 * 32 * 3, dtype=np.uint16).reshape(32, 32, 3)
    image = Image.fromarray((pixels % 251).astype(np.uint8))
    pipeline = DegradationPipeline(DegradationConfig(profile="near_pixelart_v1"))
    draws = iter([draw])
    monkeypatch.setattr(random, "random", lambda: next(draws))

    def radius(low, high):
        assert operation == "blur"
        assert (low, high) == (0.25, 0.5)
        return 0.375

    monkeypatch.setattr(random, "uniform", radius)
    result = pipeline.apply(image)
    if operation == "clean":
        assert result is image
    elif operation == "blur":
        assert result.tobytes() == image.filter(ImageFilter.GaussianBlur(0.375)).tobytes()
    else:
        with io.BytesIO() as buffer:
            image.save(buffer, format="JPEG", quality=95, subsampling=0)
            buffer.seek(0)
            with Image.open(buffer) as expected:
                assert result.tobytes() == expected.convert("RGB").tobytes()
    assert result.size == image.size
    assert result.mode == image.mode


def epoch_hashes(config, resume_from=None):
    """Hash input and target tensors in the order delivered to the actual trainer."""
    hashes = []
    original_iter = DataLoader.__iter__

    def observe(loader):
        inputs_hash, targets_hash = hashlib.sha256(), hashlib.sha256()
        count = 0
        for inputs, targets in original_iter(loader):
            inputs_hash.update(inputs.contiguous().numpy().tobytes())
            targets_hash.update(targets.contiguous().numpy().tobytes())
            count += inputs.shape[0]
            yield inputs, targets
        assert count == config.dataset.epoch_length
        hashes.append((inputs_hash.hexdigest(), targets_hash.hexdigest()))

    with patch.object(DataLoader, "__iter__", observe):
        train_loop(config, resume_from=resume_from)
    return hashes


def check_paired_streams(data_dir, output_dir, *, patches, batch_size, cut, epochs):
    """Compare both architectures, uninterrupted and restarted at a completed epoch."""
    reference = None
    for name in ("baseline_cnn", "residual_cnn"):
        cfg = load_config(ROOT / "configs" / "residual_p0p1_train.yaml")
        cfg.dataset.data_dir = str(data_dir)
        cfg.dataset.epoch_length = patches
        cfg.dataloader.batch_size = batch_size
        cfg.model.name = name
        cfg.training.device = "cpu"
        cfg.training.epochs = epochs
        cfg.training.save_dir = str(output_dir / name / "continuous")
        cfg.degradation = DegradationConfig(profile="near_pixelart_v1")
        continuous = epoch_hashes(cfg)
        assert len(continuous) == epochs
        if reference is None:
            reference = continuous
        else:
            assert continuous == reference

        run_dir = output_dir / name / "restart"
        cfg.training.save_dir = str(run_dir)
        cfg.training.epochs = cut
        assert epoch_hashes(cfg) == continuous[:cut]
        cfg.training.epochs = epochs
        assert epoch_hashes(cfg, run_dir / "latest_model.pth") == continuous[cut:]
    return reference


def test_near_pixelart_pairs_match_across_models_and_resume(tmp_path):
    hashes = check_paired_streams(
        ROOT / "examples", tmp_path, patches=8, batch_size=4, cut=1, epochs=2
    )
    assert hashes[0][0] != hashes[1][0]
    assert hashes[0][1] != hashes[1][1]


@pytest.mark.parametrize(
    ("draws", "operation", "expected_subsampling"),
    [
        ([0.0], "clean", None),
        ([0.199999], "clean", None),
        ([0.20], "blur", None),
        ([0.499999], "blur", None),
        ([0.50, 0.0], "jpeg", 2),
        ([0.799999, 0.799999], "jpeg", 2),
        ([0.65, 0.80], "jpeg", 0),
        ([0.80, 0.25], "compound", 2),
        ([0.999999, 0.95], "compound", 0),
    ],
)
def test_near_pixelart_hard_selects_expected_native_grid_operation(
    monkeypatch, draws, operation, expected_subsampling
):
    pixels = np.arange(32 * 32 * 3, dtype=np.uint16).reshape(32, 32, 3)
    image = Image.fromarray((pixels % 251).astype(np.uint8))
    pipeline = DegradationPipeline(DegradationConfig(profile="near_pixelart_hard_v1"))
    draw_iter = iter(draws)
    monkeypatch.setattr(random, "random", lambda: next(draw_iter))

    def fake_uniform(low, high):
        if operation == "blur":
            assert (low, high) == (0.45, 0.95)
            return 0.75
        assert operation == "compound"
        assert (low, high) == (0.35, 0.75)
        return 0.55

    def fake_randint(low, high):
        if operation == "jpeg":
            assert (low, high) == (50, 80)
            return 60
        assert operation == "compound"
        assert (low, high) == (55, 85)
        return 65

    monkeypatch.setattr(random, "uniform", fake_uniform)
    monkeypatch.setattr(random, "randint", fake_randint)

    result = pipeline.apply(image)
    assert list(draw_iter) == []
    assert result.size == image.size
    assert result.mode == image.mode

    if operation == "clean":
        assert result is image
    elif operation == "blur":
        expected = image.filter(ImageFilter.GaussianBlur(0.75))
        assert result.tobytes() == expected.tobytes()
    elif operation == "jpeg":
        with io.BytesIO() as buffer:
            image.save(buffer, format="JPEG", quality=60, subsampling=expected_subsampling)
            buffer.seek(0)
            with Image.open(buffer) as expected:
                assert result.tobytes() == expected.convert("RGB").tobytes()
    else:
        blurred = image.filter(ImageFilter.GaussianBlur(0.55))
        with io.BytesIO() as buffer:
            blurred.save(buffer, format="JPEG", quality=65, subsampling=expected_subsampling)
            buffer.seek(0)
            with Image.open(buffer) as expected:
                assert result.tobytes() == expected.convert("RGB").tobytes()


def test_near_pixelart_hard_preserves_1px_feature_peak_and_adds_chroma_bleed(monkeypatch):
    canvas = np.full((16, 16, 3), 24, dtype=np.uint8)
    canvas[8, 8] = (250, 40, 60)
    image = Image.fromarray(canvas, mode="RGB")
    pipeline = DegradationPipeline(DegradationConfig(profile="near_pixelart_hard_v1"))

    monkeypatch.setattr(random, "random", lambda: 0.35)
    monkeypatch.setattr(random, "uniform", lambda low, high: high)
    blurred = np.asarray(pipeline.apply(image), dtype=np.int32)
    red = blurred[:, :, 0]
    peak_y, peak_x = np.unravel_index(int(np.argmax(red)), red.shape)
    assert (peak_y, peak_x) == (8, 8)
    assert red[8, 8] > red[8, 7] > 24

    draws = iter([0.60, 0.10])
    monkeypatch.setattr(random, "random", lambda: next(draws))
    monkeypatch.setattr(random, "randint", lambda low, high: 55)
    harsh_jpeg = np.asarray(pipeline.apply(image), dtype=np.int32)

    mild_pipeline = DegradationPipeline(DegradationConfig(profile="near_pixelart_v1"))
    monkeypatch.setattr(random, "random", lambda: 0.90)
    mild_jpeg = np.asarray(mild_pipeline.apply(image), dtype=np.int32)

    orig = canvas.astype(np.int32)
    assert np.abs(harsh_jpeg - orig).sum() > np.abs(mild_jpeg - orig).sum()


def test_near_pixelart_hard_pairs_match_across_models_and_resume(tmp_path):
    cfg_check = load_config(ROOT / "configs" / "residual_near_pixelart_hard_train.yaml")
    assert cfg_check.degradation.profile == "near_pixelart_hard_v1"

    reference = None
    for name in ("baseline_cnn", "residual_cnn"):
        cfg = load_config(ROOT / "configs" / "residual_near_pixelart_hard_train.yaml")
        cfg.dataset.data_dir = str(ROOT / "examples")
        cfg.dataset.source_format = "auto"
        cfg.dataset.epoch_length = 12
        cfg.dataloader.batch_size = 4
        cfg.model.name = name
        cfg.training.device = "cpu"
        cfg.training.seed = 42
        cfg.training.epochs = 2
        cfg.training.save_dir = str(tmp_path / name / "continuous")
        continuous = epoch_hashes(cfg)
        if reference is None:
            reference = continuous
        else:
            assert continuous == reference

        run_dir = tmp_path / name / "restart"
        cfg.training.save_dir = str(run_dir)
        cfg.training.epochs = 1
        assert epoch_hashes(cfg) == continuous[:1]
        cfg.training.epochs = 2
        assert epoch_hashes(cfg, run_dir / "latest_model.pth") == continuous[1:]
    assert reference[0][0] != reference[1][0]
