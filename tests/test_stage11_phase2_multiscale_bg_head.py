from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from pixelarter.config import DatasetConfig, DegradationConfig, ModelConfig, load_config
from pixelarter.data.indexed import IndexedPixelartDataset
from pixelarter.formats.pixelart import PixelArtImage, save_pixelart
from pixelarter.lab.registry import ModelEntry
from pixelarter.lab.runner import _load_torch_model
from pixelarter.models.factory import build_model
from pixelarter.models.selective_refiner import SelectiveMultiScaleRefinerCNN, SelectiveRefinerLoss

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE11_CONFIG_PATH = REPO_ROOT / "configs" / "selective_refiner_stage11_multiscale_v6_train.yaml"


def _write_pixelart_with_bg_and_pocket(path: Path, size: int = 32) -> None:
    """Create a pixelart image with exterior sky (0), dark ring (1), and interior sky pocket (0)."""
    palette = ["#204080", "#101010", "#e8c0a0", "#c04040"]
    indices = np.zeros((size, size), dtype=np.int32)
    # Closed foreground silhouette frame separating exterior sky from an interior pocket.
    indices[6 : size - 6, 6 : size - 6] = 1
    indices[9 : size - 9, 9 : size - 9] = 2
    # Interior pocket of color 0 (same RGB as exterior sky, but enclosed inside silhouette!).
    indices[12:18, 12:18] = 0
    indices[14:16, 20:22] = 3
    img = PixelArtImage(
        width=size,
        height=size,
        palette=palette,
        indices=indices,
        palette_mode="embedded",
        palette_id=None,
        transparent_index=None,
    )
    save_pixelart(img, path)


def test_model_config_stage11_flags_allow_and_deny() -> None:
    cfg = ModelConfig(
        name="selective_multiscale_refiner_cnn",
        base_channels=32,
        num_blocks=4,
        region_aware_context=True,
        multiscale_region_context=True,
        exterior_bg_head=True,
    )
    assert cfg.multiscale_region_context is True
    assert cfg.exterior_bg_head is True

    with pytest.raises(ValueError, match="multiscale_region_context"):
        ModelConfig(name="selective_multiscale_refiner_cnn", multiscale_region_context=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="exterior_bg_head"):
        ModelConfig(name="selective_multiscale_refiner_cnn", exterior_bg_head="true")  # type: ignore[arg-type]


@pytest.mark.parametrize("source_region_aware", [False, True])
def test_stage11_warmstart_parity_from_stage9e_and_stage10(source_region_aware: bool) -> None:
    torch.manual_seed(42)
    base_model = SelectiveMultiScaleRefinerCNN(
        base_channels=32,
        num_blocks=4,
        region_aware_context=source_region_aware,
        multiscale_region_context=False,
        exterior_bg_head=False,
    ).eval()
    stage11_model = SelectiveMultiScaleRefinerCNN(
        base_channels=32,
        num_blocks=4,
        region_aware_context=True,
        multiscale_region_context=True,
        exterior_bg_head=True,
    ).eval()

    # Load Stage 9E or Stage 10 state_dict directly with strict=True via pre-hook backfill.
    stage11_model.load_state_dict(base_model.state_dict(), strict=True)

    torch.manual_seed(7)
    f_raw = torch.rand(2, 3, 40, 40)
    src = torch.rand(2, 3, 40, 40)
    vis = torch.ones(2, 1, 40, 40)

    with torch.no_grad():
        base_out = base_model.forward_train_aux(
            f_raw, source_rgb=src, visible_mask=vis, return_coarse=True
        )
        s11_out = stage11_model.forward_train_aux(
            f_raw,
            source_rgb=src,
            visible_mask=vis,
            return_coarse=True,
            return_exterior_bg=True,
        )

    assert len(s11_out) == 5
    assert s11_out[4] is not None and s11_out[4].shape == (2, 1, 40, 40)
    for idx in range(4):
        assert torch.equal(base_out[idx], s11_out[idx]), (
            f"Step-0 warm-start mismatch at output {idx} (source_region_aware={source_region_aware})"
        )


def test_stage11_differential_lr_groups() -> None:
    model = SelectiveMultiScaleRefinerCNN(
        base_channels=32,
        num_blocks=4,
        region_aware_context=True,
        multiscale_region_context=True,
        exterior_bg_head=True,
    )
    groups = model.build_optimizer_param_groups(base_lr=1.5e-4, stem_lr_mult=0.30)
    assert len(groups) == 2
    fast_ids = {id(p) for p in groups[0]["params"]}
    backbone_ids = {id(p) for p in groups[1]["params"]}
    assert groups[0]["group_name"] == "region_and_heads"
    assert groups[1]["group_name"] == "backbone"
    assert groups[0]["lr"] == pytest.approx(1.5e-4)
    assert groups[1]["lr"] == pytest.approx(4.5e-5)

    for name, param in model.named_parameters():
        if name.startswith(
            (
                "region_attn_quarter.",
                "up_quarter_region_proj.",
                "scale_quarter_region",
                "exterior_bg_head.",
                "exterior_bg_inject.",
            )
        ):
            assert id(param) in fast_ids, f"{name} should be in fast LR group"
            assert id(param) not in backbone_ids


@pytest.mark.parametrize("hw", [(37, 53), (64, 64), (160, 160), (180, 320)])
def test_stage11_arbitrary_canvas_sizes(hw: tuple[int, int]) -> None:
    h, w = hw
    model = SelectiveMultiScaleRefinerCNN(
        base_channels=16,
        num_blocks=2,
        region_aware_context=True,
        multiscale_region_context=True,
        exterior_bg_head=True,
    ).eval()
    f_raw = torch.rand(1, 3, h, w)
    with torch.no_grad():
        out, logits, prop, coarse, ext_bg = model.forward_train_aux(
            f_raw, return_coarse=True, return_exterior_bg=True
        )
    assert out.shape == (1, 3, h, w)
    assert logits.shape == (1, 1, h, w)
    assert prop.shape == (1, 3, h, w)
    assert coarse.shape == (1, 3, h, w)
    assert ext_bg is not None and ext_bg.shape == (1, 1, h, w)
    assert torch.isfinite(out).all() and torch.isfinite(ext_bg).all()


def test_stage11_production_fp32_under_160mb() -> None:
    cfg = load_config(STAGE11_CONFIG_PATH)
    model = build_model(cfg.model)
    assert isinstance(model, SelectiveMultiScaleRefinerCNN)
    assert model.uses_region_aware_context is True
    assert model.uses_multiscale_region_context is True
    assert model.uses_exterior_bg_head is True
    fp32_mb = sum(p.numel() for p in model.parameters()) * 4 / (1024**2)
    assert fp32_mb < 160.0, f"Stage 11 FP32 weights exceed 160 MB limit: {fp32_mb:.2f} MB"


def test_stage11_exterior_bg_loss_and_gradient_flow() -> None:
    torch.manual_seed(11)
    model = SelectiveMultiScaleRefinerCNN(
        base_channels=16,
        num_blocks=2,
        region_aware_context=True,
        multiscale_region_context=True,
        exterior_bg_head=True,
    ).train()

    f_raw = torch.rand(2, 3, 32, 32)
    target = f_raw.clone()
    target[:, :, 8:16, 8:16] = 0.25
    ext_bg_mask = torch.zeros(2, 1, 32, 32)
    ext_bg_mask[:, :, :6, :] = 1.0

    out, logits, prop, coarse, ext_bg_logits = model.forward_train_aux(
        f_raw, return_coarse=True, return_exterior_bg=True
    )
    assert ext_bg_logits is not None

    loss_v5 = SelectiveRefinerLoss.v5()
    assert loss_v5.exterior_bg_aux_weight == 0.0
    _, metrics_v5 = loss_v5(
        out,
        logits,
        prop,
        f_raw,
        target,
        coarse_rgb=coarse,
        exterior_bg_logits=ext_bg_logits,
        exterior_bg_mask=ext_bg_mask,
    )
    assert "loss_exterior_bg" not in metrics_v5

    loss_v6 = SelectiveRefinerLoss.v6()
    assert loss_v6.exterior_bg_aux_weight > 0.0
    total, metrics_v6 = loss_v6(
        out,
        logits,
        prop,
        f_raw,
        target,
        coarse_rgb=coarse,
        exterior_bg_logits=ext_bg_logits,
        exterior_bg_mask=ext_bg_mask,
    )
    assert "loss_exterior_bg" in metrics_v6
    assert metrics_v6["loss_exterior_bg"] > 0.0

    total.backward()
    assert model.exterior_bg_head is not None
    assert model.exterior_bg_inject is not None
    assert model.up_quarter_region_proj is not None
    assert model.exterior_bg_head[-1].weight.grad is not None
    assert model.exterior_bg_head[-1].weight.grad.abs().sum().item() > 0.0
    assert model.exterior_bg_inject[-1].weight.grad is not None
    assert model.exterior_bg_inject[-1].weight.grad.abs().sum().item() > 0.0
    assert model.up_quarter_region_proj.weight.grad is not None
    assert model.up_quarter_region_proj.weight.grad.abs().sum().item() > 0.0


def test_indexed_dataset_emits_full_canvas_exterior_bg_mask(tmp_path: Path) -> None:
    pa_path = tmp_path / "work.pixelart"
    _write_pixelart_with_bg_and_pocket(pa_path, size=32)

    ds = IndexedPixelartDataset(
        DatasetConfig(
            data_dir=str(tmp_path),
            input_size=32,
            target_size=32,
            epoch_length=1,
            source_format="pixelart",
        ),
        DegradationConfig(enabled=False),
    )
    ds.enable_selective_refiner(emit_v6_masks=True)
    sample = ds[0]
    assert "exterior_bg_mask" in sample
    ext_mask = sample["exterior_bg_mask"]
    assert ext_mask.shape == (1, 32, 32)
    # Border sky is exterior background (1.0), enclosed pocket of same color is NOT (0.0).
    assert ext_mask[0, 0, 0].item() == 1.0
    assert ext_mask[0, 14, 14].item() == 0.0


def test_lab_runner_autodetects_stage11_checkpoint(tmp_path: Path) -> None:
    s11_path = tmp_path / "stage11.pt"
    model = SelectiveMultiScaleRefinerCNN(
        base_channels=16,
        num_blocks=2,
        region_aware_context=True,
        multiscale_region_context=True,
        exterior_bg_head=True,
    ).eval()
    torch.save({"model_state_dict": model.state_dict()}, s11_path)

    entry = ModelEntry(
        alias="stage11-test",
        job_id="stage11-test",
        role="candidate",
        architecture="selective_multiscale_refiner_cnn",
        base_channels=16,
        num_blocks=2,
        weights_path=str(s11_path),
    )
    loaded = _load_torch_model(entry, device="cpu")
    assert isinstance(loaded, SelectiveMultiScaleRefinerCNN)
    assert loaded.uses_region_aware_context is True
    assert loaded.uses_multiscale_region_context is True
    assert loaded.uses_exterior_bg_head is True


def test_stage11_yaml_and_dok_runner_preflight_cpu(tmp_path: Path) -> None:
    cfg = load_config(STAGE11_CONFIG_PATH)
    assert cfg.model.region_aware_context is True
    assert cfg.model.multiscale_region_context is True
    assert cfg.model.exterior_bg_head is True
    assert cfg.training.loss == "selective_refiner_v6"
    assert cfg.training.stem_lr_mult == pytest.approx(0.30)
    assert cfg.degradation.profile == "unified_art_v5"
    assert cfg.dataset.portraits_micro_pool_prob == pytest.approx(0.18)
    assert cfg.dataset.complex_silhouettes_pool_prob == pytest.approx(0.12)

    # Create a tiny synthetic Train v6 manifest covering all 5 pools for local CPU preflight dry-run.
    works_dir = tmp_path / "works"
    works_dir.mkdir()
    manifest = tmp_path / "train_v6.jsonl"
    rows = []
    for idx, pool in enumerate(
        ["base", "art_v4", "fonts_ui", "portraits_micro", "complex_silhouettes"]
    ):
        wp = works_dir / f"w{idx}_{pool}.pixelart"
        _write_pixelart_with_bg_and_pocket(wp, size=32)
        rows.append(
            json.dumps(
                {
                    "path": str(wp),
                    "pool": pool,
                    "source": pool,
                }
            )
        )
    manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Small CPU config mirroring Stage 11 YAML structure for fast local dok_runner preflight.
    small_yaml = tmp_path / "stage11_preflight_cpu.yaml"
    small_yaml.write_text(
        f"""
dataset:
  data_dir: "{manifest}"
  input_size: 32
  target_size: 16
  epoch_length: 4
  source_format: "pixelart"
  art_v4_pool_prob: 0.40
  fonts_ui_pool_prob: 0.10
  portraits_micro_pool_prob: 0.18
  complex_silhouettes_pool_prob: 0.12
dataloader:
  batch_size: 2
  num_workers: 0
  shuffle: true
  persistent_workers: false
  pin_memory: false
  prefetch_factor: null
model:
  name: "selective_multiscale_refiner_cnn"
  in_channels: 3
  out_channels: 3
  head_type: "rgb"
  base_channels: 16
  num_blocks: 2
  region_aware_context: true
  multiscale_region_context: true
  exterior_bg_head: true
training:
  epochs: 2
  lr: 0.00015
  stem_lr_mult: 0.30
  device: "cpu"
  save_dir: "{tmp_path / "run_out"}"
  log_every_n_steps: 2
  loss: "selective_refiner_v6"
  seed: 11024
  amp: "off"
  checkpoint_optimizer: "final_weights_only"
degradation:
  enabled: true
  profile: "unified_art_v5"
""".strip()
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "preflight_out"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pixelarter.dok_runner",
            "preflight",
            "--config",
            str(small_yaml),
            "--out-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--skip-resume-check",
        ],
        cwd=str(REPO_ROOT),
        env={**dict(__import__("os").environ), "PYTHONPATH": str(REPO_ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"dok_runner preflight failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert (out_dir / "preflight_receipt.json").is_file()


def test_pixelart_dataset_forwards_v6_masks_indexed_and_raster(tmp_path: Path) -> None:
    """PixelartDataset must forward v6 masks in both indexed and raster selective_refiner modes."""
    from PIL import Image

    from pixelarter.data.dataset import PixelartDataset

    # 1. Indexed mode (.pixelart)
    indexed_dir = tmp_path / "indexed"
    indexed_dir.mkdir()
    for i in range(4):
        _write_pixelart_with_bg_and_pocket(indexed_dir / f"sample_{i}.pixelart", size=32)

    ds_indexed = PixelartDataset(
        DatasetConfig(
            data_dir=str(indexed_dir),
            input_size=24,
            target_size=16,
        ),
        DegradationConfig(enabled=True, profile="unified_art_v5"),
    )
    ds_indexed.enable_selective_refiner(emit_v6_masks=True)

    sample_idx = ds_indexed[0]
    for key in ("bleed_mask", "bridge_split_mask", "exterior_bg_mask"):
        assert key in sample_idx, f"missing {key} in indexed PixelartDataset sample"
        tensor = sample_idx[key]
        assert tensor.shape == (1, 16, 16), f"{key} shape mismatch: {tensor.shape}"
        assert tensor.dtype == torch.float32
        assert torch.all((tensor == 0.0) | (tensor == 1.0))

    assert any(float(ds_indexed[i]["exterior_bg_mask"].sum()) > 0.0 for i in range(len(ds_indexed)))

    # 2. Raster mode (.png)
    raster_dir = tmp_path / "raster"
    raster_dir.mkdir()
    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    arr[:, :] = (32, 64, 128)  # exterior sky
    arr[6:26, 6:26] = (16, 16, 16)  # dark silhouette ring
    arr[9:23, 9:23] = (232, 192, 160)  # interior foreground
    arr[12:18, 12:18] = (32, 64, 128)  # enclosed pocket with same RGB as sky
    Image.fromarray(arr).save(raster_dir / "sample_0.png")

    ds_raster = PixelartDataset(
        DatasetConfig(
            data_dir=str(raster_dir),
            input_size=24,
            target_size=16,
        ),
        DegradationConfig(enabled=True, profile="unified_art_v5"),
    )
    ds_raster.enable_selective_refiner(emit_v6_masks=True)

    sample_ras = ds_raster[0]
    for key in ("bleed_mask", "bridge_split_mask", "exterior_bg_mask"):
        assert key in sample_ras, f"missing {key} in raster PixelartDataset sample"
        tensor = sample_ras[key]
        assert tensor.shape == (1, 16, 16), f"{key} shape mismatch: {tensor.shape}"
        assert tensor.dtype == torch.float32
        assert torch.all((tensor == 0.0) | (tensor == 1.0))

    assert any(float(ds_raster[0]["exterior_bg_mask"].sum()) > 0.0 for _ in range(8))


def test_stage11_train_loop_consumes_v6_masks_and_updates_exterior_bg_head(
    tmp_path: Path,
) -> None:
    """End-to-end train_loop must receive v6 masks, log loss_exterior_bg, and train exterior_bg_head."""
    from pixelarter.config import Config, DataLoaderConfig, TrainingConfig
    from pixelarter.training.loop import train_loop

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for i in range(6):
        _write_pixelart_with_bg_and_pocket(data_dir / f"art_{i}.pixelart", size=32)

    save_dir = tmp_path / "run_out"
    cfg = Config(
        dataset=DatasetConfig(
            data_dir=str(data_dir),
            input_size=24,
            target_size=16,
            epoch_length=6,
        ),
        dataloader=DataLoaderConfig(
            batch_size=2,
            num_workers=0,
            shuffle=True,
            persistent_workers=False,
            pin_memory=False,
            prefetch_factor=None,
        ),
        model=ModelConfig(
            name="selective_multiscale_refiner_cnn",
            in_channels=3,
            out_channels=3,
            head_type="rgb",
            base_channels=16,
            num_blocks=2,
            region_aware_context=True,
            multiscale_region_context=True,
            exterior_bg_head=True,
        ),
        training=TrainingConfig(
            epochs=1,
            lr=1e-3,
            stem_lr_mult=0.30,
            device="cpu",
            save_dir=str(save_dir),
            log_every_n_steps=1,
            loss="selective_refiner_v6",
            seed=11024,
            amp="off",
            checkpoint_optimizer="final_weights_only",
        ),
        degradation=DegradationConfig(
            enabled=True,
            profile="unified_art_v5",
        ),
    )

    torch.manual_seed(11024)
    init_model = build_model(cfg.model)
    init_bg_weights = {
        k: v.detach().clone()
        for k, v in init_model.state_dict().items()
        if k.startswith("exterior_bg_head.")
    }
    assert init_bg_weights, "expected exterior_bg_head parameters"

    train_loop(cfg)

    metrics_path = save_dir / "training_metrics.json"
    assert metrics_path.is_file()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    last_components = metrics.get("last_loss_components", {})
    assert "loss_exterior_bg" in last_components, (
        f"loss_exterior_bg missing from last_loss_components: {last_components}"
    )
    assert np.isfinite(float(last_components["loss_exterior_bg"]))
    assert float(last_components["loss_exterior_bg"]) > 0.0

    final_ckpt = torch.load(save_dir / "latest_model.pth", map_location="cpu", weights_only=True)
    state_dict = final_ckpt["model_state_dict"] if "model_state_dict" in final_ckpt else final_ckpt
    max_delta = max(
        float((state_dict[k].float() - init_bg_weights[k].float()).abs().max())
        for k in init_bg_weights
    )
    assert max_delta > 0.0, "exterior_bg_head received zero updates during train_loop"
