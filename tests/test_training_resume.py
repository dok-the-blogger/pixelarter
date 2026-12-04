import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from pixelarter.config import load_config
from pixelarter.training.loop import train_loop

TRAIN = Path(__file__).resolve().parents[1] / "scripts" / "train.py"


def write_config(root, epochs=1, run="run", source_format="auto", profile=None):
    path = root / f"{run}.yaml"
    config = {
        "dataset": {"data_dir": str(root / "data"), "epoch_length": 2, "source_format": source_format},
        "dataloader": {"batch_size": 1, "num_workers": 0},
        "training": {"device": "cpu", "epochs": epochs, "save_dir": str(root / run)},
    }
    if profile is not None:
        config["degradation"] = {"profile": profile}
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def train_cli(config, *args, check=True):
    return subprocess.run(
        [sys.executable, TRAIN, "--config", config, *args],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        check=check, capture_output=True, text=True, timeout=120,
    )


def write_image(root):
    data = root / "data"
    data.mkdir()
    grid = np.arange(41 * 47 * 3, dtype=np.uint16).reshape(41, 47, 3)
    Image.fromarray((grid % 251).astype(np.uint8)).save(data / "target.PNG")


@pytest.mark.parametrize("source_format", ["auto", "raster", "pixelart"])
def test_empty_corpus_errors_before_writing(tmp_path, source_format):
    # A directory with an image suffix is still an empty corpus.
    (tmp_path / "data" / "empty.png").mkdir(parents=True)
    result = train_cli(write_config(tmp_path, source_format=source_format), check=False)
    assert result.returncode != 0
    assert str(tmp_path / "data") in result.stderr
    assert not (tmp_path / "run").exists()


def test_resume_matches_uninterrupted_training(tmp_path):
    write_image(tmp_path)
    first_epoch = write_config(tmp_path)
    reference = write_config(tmp_path, epochs=2, run="continuous")
    threads = torch.get_num_threads()
    python_rng = random.getstate()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            for config_path in (reference, first_epoch):
                random.seed(39)
                torch.manual_seed(39)
                train_loop(load_config(config_path))
    finally:
        random.setstate(python_rng)
        torch.set_num_threads(threads)

    target = write_config(tmp_path, epochs=2)
    result = train_cli(target, "--resume")
    assert "Epoch [2/2]" in result.stdout
    assert "Epoch [1/" not in result.stdout

    path = tmp_path / "run" / "latest_model.pth"
    actual = torch.load(path, map_location="cpu", weights_only=True)
    expected = torch.load(tmp_path / "continuous" / path.name, map_location="cpu", weights_only=True)
    assert actual["epoch"] == 1
    assert actual["loss"] == expected["loss"]
    for field in ("model_state_dict", "optimizer_state_dict", "rng_state"):
        torch.testing.assert_close(actual[field], expected[field], atol=0, rtol=0)

    previous = path.read_bytes()
    assert "Nothing to train" in train_cli(target, "--resume").stdout
    assert path.read_bytes() == previous


@pytest.mark.skipif(not hasattr(torch.serialization, "safe_globals"), reason="Legacy Config needs PyTorch 2.5+")
def test_resume_legacy_checkpoint_to_new_directory(tmp_path):
    write_image(tmp_path)
    original_config = write_config(tmp_path)
    train_cli(original_config)
    legacy = torch.load(tmp_path / "run" / "latest_model.pth", weights_only=True)
    del legacy["rng_state"]
    legacy["config"] = load_config(original_config)
    original = tmp_path / "legacy.pth"
    torch.save(legacy, original)
    previous = original.read_bytes()

    target = write_config(tmp_path, epochs=2, run="continued", profile="clean_weak_mix")
    train_cli(target, "--resume", original)
    destination = tmp_path / "continued" / "latest_model.pth"
    resumed = torch.load(destination, weights_only=True)
    assert resumed["config"]["degradation"]["profile"] == "clean_weak_mix"
    assert resumed["epoch"] == 1
    for state in resumed["optimizer_state_dict"]["state"].values():
        assert state["step"].item() == 4
    assert original.read_bytes() == previous

    # Re-submitting the old source cannot replace the more advanced destination.
    completed = destination.read_bytes()
    repeat = train_cli(target, "--resume", original, check=False)
    assert repeat.returncode != 0
    assert "Use --resume without a path" in repeat.stderr
    assert destination.read_bytes() == completed


def test_invalid_resume_preserves_existing_output(tmp_path):
    write_image(tmp_path)
    target = write_config(tmp_path)
    checkpoint = tmp_path / "run" / "latest_model.pth"
    missing = train_cli(target, "--resume", check=False)
    assert missing.returncode != 0
    assert str(checkpoint) in missing.stderr
    assert not checkpoint.exists()

    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"previous output")
    incomplete = tmp_path / "weights_only.pth"
    torch.save({"epoch": 0, "model_state_dict": {}}, incomplete)
    failed = train_cli(target, "--resume", incomplete, check=False)
    assert failed.returncode != 0
    assert "optimizer_state_dict" in failed.stderr
    assert checkpoint.read_bytes() == b"previous output"


def test_cosine_fork_uses_absolute_horizon_and_restores_the_optimizer(tmp_path):
    from pixelarter.training.loop import cosine_lr

    write_image(tmp_path)
    torch.set_num_threads(1)
    base = load_config(write_config(tmp_path, epochs=1, run="parent"))
    base.training.seed = 42
    train_loop(base)
    parent = tmp_path / "parent" / "latest_model.pth"
    config = load_config(write_config(tmp_path, epochs=2, run="split"))
    training = config.training
    training.lr_schedule = "cosine"
    training.lr_decay_start_epoch, training.lr_decay_end_epoch = 1, 3
    train_loop(config, resume_from=parent)
    split = tmp_path / "split" / parent.name
    midpoint = torch.load(split, weights_only=True)
    assert midpoint["last_lr"] == pytest.approx(5.5e-5)
    assert midpoint["optimizer_state_dict"]["param_groups"][0]["lr"] == midpoint["last_lr"]
    training.epochs = 3
    train_loop(config, resume_from=split)
    training.save_dir = str(tmp_path / "continuous")
    train_loop(config, resume_from=parent)
    actual = torch.load(split, weights_only=True)
    expected = torch.load(tmp_path / "continuous" / parent.name, weights_only=True)
    for key in ("model_state_dict", "optimizer_state_dict", "rng_state"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    assert actual["last_lr"] == actual["optimizer_state_dict"]["param_groups"][0]["lr"] == 1e-5
    assert actual["config"]["training"]["lr"] == 1e-4
    training.lr_decay_start_epoch, training.lr_decay_end_epoch = 60, 100
    assert [cosine_lr(training, e) for e in (60, 80, 100)] == pytest.approx([1e-4, 5.5e-5, 1e-5])
    with pytest.raises(ValueError, match="Cannot change"):
        train_loop(config, resume_from=split)
