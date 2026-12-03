import math
import subprocess
import sys
from pathlib import Path
from pickle import UnpicklingError

import numpy as np
import pytest
import torch
import torchvision.transforms.functional as F
import yaml
from PIL import Image

from pixelarter.config import (
    Config,
    DataLoaderConfig,
    DatasetConfig,
    ModelConfig,
    TrainingConfig,
)
from pixelarter.inference.checkpoint import load_baseline_model
from pixelarter.models.baseline import BaselineCNN

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_train_then_infer(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")

    data_dir = tmp_path / "images"
    data_dir.mkdir()
    image = Image.new("RGB", (45, 43), (49, 142, 167))
    image.paste((238, 73, 62), (12, 9, 33, 32))
    input_path = data_dir / "sprite.png"
    image.save(input_path)

    run_dir = tmp_path / "run"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "dataset": {"data_dir": str(data_dir), "epoch_length": 1},
                "dataloader": {"batch_size": 1, "num_workers": 0},
                "training": {"device": "cpu", "epochs": 1, "save_dir": str(run_dir)},
                "degradation": {"enabled": False},
            }
        ),
        encoding="utf-8",
    )

    subprocess.run(
        [sys.executable, SCRIPTS / "train.py", "--config", config_path], check=True, timeout=120
    )
    checkpoint_path = run_dir / "latest_model.pth"
    output_path = tmp_path / "restored.png"
    subprocess.run(
        [
            sys.executable,
            SCRIPTS / "infer.py",
            "--config",
            config_path,
            "--checkpoint",
            checkpoint_path,
            "--input",
            input_path,
            "--output",
            output_path,
        ],
        check=True,
        timeout=120,
    )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["epoch"] == 0
    assert math.isfinite(checkpoint["loss"])
    assert checkpoint["optimizer_state_dict"]["state"]
    assert checkpoint["config"]["dataset"]["data_dir"] == str(data_dir)

    # This interior tile has its entire 32x32 context inside the original image.
    reference = BaselineCNN().eval()
    reference.load_state_dict(checkpoint["model_state_dict"])
    patch = F.to_tensor(image.crop((8, 8, 40, 40))).unsqueeze(0)
    with torch.no_grad():
        expected = F.to_pil_image(reference(patch)[0, :, 8:24, 8:24])
    with Image.open(output_path) as restored:
        assert restored.format == "PNG"
        assert restored.mode == "RGB"
        assert restored.size == image.size
        actual = restored.crop((16, 16, 32, 32))
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=1, rtol=0)


@pytest.mark.skipif(
    not hasattr(torch.serialization, "safe_globals"),
    reason="Legacy Config objects require scoped allowlisting in PyTorch 2.5+",
)
def test_load_legacy_config_checkpoint(tmp_path):
    config = Config(DatasetConfig("data"), DataLoaderConfig(), ModelConfig(), TrainingConfig())
    original = BaselineCNN()
    path = tmp_path / "legacy.pth"
    torch.save({"model_state_dict": original.state_dict(), "config": config}, path)

    restored = load_baseline_model(path, config.model, "cpu")
    assert not restored.training
    torch.testing.assert_close(restored.state_dict(), original.state_dict(), rtol=0, atol=0)


class UnrelatedConfig:
    pass


def test_other_config_types_remain_restricted(tmp_path):
    path = tmp_path / "unrelated.pth"
    torch.save({"model_state_dict": BaselineCNN().state_dict(), "config": UnrelatedConfig()}, path)
    with pytest.raises(UnpicklingError, match="UnrelatedConfig"):
        load_baseline_model(path, ModelConfig(), "cpu")
