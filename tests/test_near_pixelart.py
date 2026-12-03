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
