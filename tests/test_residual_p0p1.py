import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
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
from pixelarter.evaluation import evaluate, load_rgb_predictor, select_works
from pixelarter.formats.pixelart import save_pixelart
from pixelarter.models.pixelart import PixelArtImage
from pixelarter.training.loop import train_loop

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"


def test_residual_p0p1_configs_load_cleanly():
    train_cfg = load_config(str(REPO_ROOT / "configs/residual_p0p1_train.yaml"))
    infer_cfg = load_config(str(REPO_ROOT / "configs/residual_p0p1_infer.yaml"))
    assert train_cfg.model.name == "residual_cnn"
    assert train_cfg.degradation.profile == "restoration_v1"
    assert train_cfg.training.loss == "mse"
    assert train_cfg.training.seed == 42
    assert infer_cfg.model.name == "residual_cnn"
    assert infer_cfg.model.base_channels == train_cfg.model.base_channels
    assert infer_cfg.model.num_blocks == train_cfg.model.num_blocks


def test_same_training_seed_gives_identical_data_stream_across_architectures(tmp_path, monkeypatch):
    data_dir = tmp_path / "images"
    data_dir.mkdir()
    grid = np.arange(48 * 48 * 3, dtype=np.uint16).reshape(48, 48, 3)
    Image.fromarray((grid % 251).astype(np.uint8)).save(data_dir / "sample.png")

    seen: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
    for model_name in ("baseline_cnn", "residual_cnn"):
        captured: list[tuple[torch.Tensor, torch.Tensor]] = []
        original_getitem = None

        from pixelarter.data.dataset import PixelartDataset

        original_getitem = PixelartDataset.__getitem__

        def wrapped(self, idx, _orig=original_getitem, _cap=captured):
            pair = _orig(self, idx)
            _cap.append((pair[0].clone(), pair[1].clone()))
            return pair

        monkeypatch.setattr(PixelartDataset, "__getitem__", wrapped)
        cfg = Config(
            dataset=DatasetConfig(data_dir=str(data_dir), epoch_length=4, source_format="raster"),
            dataloader=DataLoaderConfig(batch_size=2, num_workers=0, shuffle=True),
            model=ModelConfig(name=model_name, base_channels=16, num_blocks=2),
            training=TrainingConfig(epochs=1, device="cpu", save_dir=str(tmp_path / model_name), seed=123),
            degradation=DegradationConfig(profile="clean_weak_mix"),
        )
        train_loop(cfg)
        monkeypatch.setattr(PixelartDataset, "__getitem__", original_getitem)
        seen[model_name] = captured

    assert len(seen["baseline_cnn"]) == 4
    for (inp_a, tgt_a), (inp_b, tgt_b) in zip(seen["baseline_cnn"], seen["residual_cnn"], strict=True):
        torch.testing.assert_close(inp_a, inp_b, atol=0.0, rtol=0.0)
        torch.testing.assert_close(tgt_a, tgt_b, atol=0.0, rtol=0.0)


def test_residual_train_infer_evaluate_and_resume_mismatch(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")

    data_dir = tmp_path / "pixelart"
    data_dir.mkdir()
    indices = np.zeros((32, 32), dtype=np.uint8)
    indices[4:28, 4:28] = 1
    indices[10:22, 10:22] = 2
    indices[14:18, 14:18] = 3
    art = PixelArtImage(
        width=32,
        height=32,
        palette_mode="embedded",
        palette_id=None,
        palette=["#000000", "#130e13", "#8870d8", "#b83828"],
        transparent_index=0,
        indices=indices,
    )
    sample_path = data_dir / "tiny.pixelart"
    save_pixelart(art, str(sample_path))

    run_dir = tmp_path / "run_res"
    config_path = tmp_path / "res.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "dataset": {"data_dir": str(data_dir), "epoch_length": 2, "source_format": "pixelart"},
                "dataloader": {"batch_size": 1, "num_workers": 0},
                "model": {"name": "residual_cnn", "base_channels": 16, "num_blocks": 2},
                "training": {"device": "cpu", "epochs": 1, "save_dir": str(run_dir), "loss": "l1", "seed": 7},
                "degradation": {"profile": "restoration_v1"},
            }
        ),
        encoding="utf-8",
    )

    subprocess.run(
        [sys.executable, SCRIPTS / "train.py", "--config", config_path],
        check=True,
        timeout=120,
    )
    ckpt = run_dir / "latest_model.pth"
    predict, meta = load_rgb_predictor(config_path, ckpt, device="cpu")
    report = evaluate(select_works(sample_path), predict=predict)
    assert meta["checkpoint_sha256"]
    assert report["summary"]["clean"]["rgb_model"]["accuracy"] >= 0.9

    # Resuming a residual_cnn checkpoint with a baseline_cnn config must fail cleanly.
    wrong_cfg = load_config(str(config_path))
    wrong_cfg.model.name = "baseline_cnn"
    wrong_cfg.training.epochs = 2
    with pytest.raises(ValueError, match="model name differs"):
        train_loop(wrong_cfg, resume_from=ckpt)
