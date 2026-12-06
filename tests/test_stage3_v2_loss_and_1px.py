"""Tests for Stage 3A: structural_v2 hybrid loss, near_pixelart_v2 1px sampling, and split 1px metrics."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from pixelarter.config import (
    Config,
    DataLoaderConfig,
    DatasetConfig,
    DegradationConfig,
    ModelConfig,
    TrainingConfig,
)
from pixelarter.data.degradations import DegradationPipeline
from pixelarter.data.indexed import IndexedPixelartDataset
from pixelarter.data.single_pixel import (
    PixelReplacement,
    apply_sparse_pixel_replacements,
    evaluate_single_pixel_metrics,
    isolated_single_pixel_mask,
    sample_replacement_count,
)
from pixelarter.training.loop import TRAINING_METRICS_FILE, train_loop
from pixelarter.training.structural_loss import HybridStructuralPixelartLoss


def _make_pupil_patch(size: int = 16) -> torch.Tensor:
    """Create a clean patch with one unique 1px red pupil on a warm skin background."""
    patch = torch.zeros((1, 3, size, size), dtype=torch.float32)
    patch[:, 0] = 0.85
    patch[:, 1] = 0.70
    patch[:, 2] = 0.55
    cy, cx = size // 2, size // 2
    patch[:, 0, cy, cx] = 0.95
    patch[:, 1, cy, cx] = 0.05
    patch[:, 2, cy, cx] = 0.05
    return patch


def test_structural_v2_exact_zero_loss_and_gradient_on_unique_1px_pupil() -> None:
    loss_fn = HybridStructuralPixelartLoss()
    target = _make_pupil_patch()
    pred = target.clone().detach().requires_grad_(True)

    loss, comps = loss_fn.forward_with_components(pred, target)
    loss.backward()

    assert loss.item() == pytest.approx(0.0, abs=1e-7)
    assert comps["pixel"] == pytest.approx(0.0, abs=1e-7)
    assert comps["pair"] == pytest.approx(0.0, abs=1e-7)
    assert comps["pal"] == pytest.approx(0.0, abs=1e-7)
    assert comps["mse"] == pytest.approx(0.0, abs=1e-7)
    assert pred.grad is not None
    assert pred.grad.abs().max().item() == pytest.approx(0.0, abs=1e-6)


def test_structural_v2_penalizes_erased_pupil_and_spurious_cheek_dot() -> None:
    loss_fn = HybridStructuralPixelartLoss()
    target = _make_pupil_patch()
    cy, cx = 8, 8

    erased = target.clone()
    erased[:, :, cy, cx] = erased[:, :, cy, cx - 1]
    erased_loss, erased_comps = loss_fn.forward_with_components(erased, target)
    assert erased_loss.item() > 0.0
    assert erased_comps["pixel"] > 0.0
    assert erased_comps["pair"] > 0.0

    spurious = target.clone()
    spurious[:, :, 2, 2] = torch.tensor([0.05, 0.95, 0.05]).view(1, 3)
    spurious_loss, spurious_comps = loss_fn.forward_with_components(spurious, target)
    assert spurious_loss.item() > 0.0
    assert spurious_comps["pixel"] > 0.0
    assert spurious_comps["pair"] > 0.0
    assert spurious_comps["pal"] > 0.0


def test_structural_v2_blurred_pupil_gradient_points_toward_pupil_color() -> None:
    loss_fn = HybridStructuralPixelartLoss()
    target = _make_pupil_patch()
    cy, cx = 8, 8

    blurred = target.clone()
    bg = target[:, :, cy, cx - 1]
    pupil = target[:, :, cy, cx]
    blurred[:, :, cy, cx] = 0.8 * pupil + 0.2 * bg
    pred = blurred.detach().requires_grad_(True)

    loss = loss_fn(pred, target)
    loss.backward()

    assert pred.grad is not None
    step_dir = -pred.grad[0, :, cy, cx]
    true_dir = (pupil - blurred[:, :, cy, cx])[0]
    cos_sim = F.cosine_similarity(step_dir.unsqueeze(0), true_dir.unsqueeze(0)).item()
    assert cos_sim > 0.90


def test_isolated_single_pixel_mask_respects_8_neighbors_and_visibility() -> None:
    rgb = np.full((8, 8, 3), (100, 120, 140), dtype=np.uint8)
    rgb[3, 3] = (255, 0, 0)  # isolated authorial 1px dot
    rgb[5, 5] = (0, 255, 0)  # diagonal pair -> not isolated
    rgb[6, 6] = (0, 255, 0)

    iso = isolated_single_pixel_mask(rgb)
    assert int(iso.sum()) == 1
    assert bool(iso[3, 3])
    assert not bool(iso[5, 5])
    assert not bool(iso[6, 6])

    vis = np.ones((8, 8), dtype=bool)
    vis[6, 6] = False
    vis[0, 1] = False
    vis[1, 0] = False
    vis[1, 1] = False
    rgb[0, 0] = (10, 20, 30)

    iso_vis = isolated_single_pixel_mask(rgb, vis)
    assert bool(iso_vis[3, 3])
    assert bool(iso_vis[5, 5])
    assert not bool(iso_vis[0, 0])


def test_sample_replacement_count_scales_and_bounds_by_area() -> None:
    rng = random.Random(123)
    assert sample_replacement_count(3, rng) == 0
    small_counts = [sample_replacement_count(64, rng) for _ in range(50)]
    assert min(small_counts) >= 2
    assert max(small_counts) <= 2

    medium_counts = [sample_replacement_count(1024, rng) for _ in range(100)]
    assert min(medium_counts) >= 3
    assert max(medium_counts) <= 20

    large_counts = [sample_replacement_count(128 * 128, rng) for _ in range(100)]
    assert min(large_counts) >= 3
    assert max(large_counts) <= 20


def test_apply_sparse_pixel_replacements_modes_and_immutability() -> None:
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    rgb[:, :8] = (20, 40, 60)
    rgb[:, 8:] = (200, 180, 160)
    orig_copy = rgb.copy()

    pal_out, pal_reps = apply_sparse_pixel_replacements(
        rgb, count=6, mode="palette", rng=random.Random(7)
    )
    assert np.array_equal(rgb, orig_copy)
    assert len(pal_reps) == 6
    assert all(r.mode == "palette" for r in pal_reps)
    assert all(r.replaced_rgb != r.original_rgb for r in pal_reps)
    assert all(r.replaced_rgb in {(20, 40, 60), (200, 180, 160)} for r in pal_reps)
    for r in pal_reps:
        assert tuple(int(v) for v in pal_out[r.y, r.x]) == r.replaced_rgb

    rnd_out, rnd_reps = apply_sparse_pixel_replacements(
        rgb, count=6, mode="random_rgb", rng=random.Random(8)
    )
    assert len(rnd_reps) == 6
    assert all(r.mode == "random_rgb" for r in rnd_reps)
    for r in rnd_reps:
        assert tuple(int(v) for v in rnd_out[r.y, r.x]) == r.replaced_rgb

    _, mixed_reps = apply_sparse_pixel_replacements(
        rgb, count=20, mode="mixed", rng=random.Random(9)
    )
    assert {r.mode for r in mixed_reps} == {"palette", "random_rgb"}


def test_evaluate_single_pixel_metrics_splits_preservation_repair_and_false_damage() -> None:
    target = np.full((12, 12, 3), (50, 60, 70), dtype=np.uint8)
    target[2, 2] = (255, 0, 0)  # authorial 1px #1
    target[2, 9] = (0, 255, 255)  # authorial 1px #2

    reps = [
        PixelReplacement(y=6, x=3, original_rgb=(50, 60, 70), replaced_rgb=(255, 0, 0), mode="palette"),
        PixelReplacement(y=6, x=8, original_rgb=(50, 60, 70), replaced_rgb=(12, 234, 99), mode="random_rgb"),
    ]
    pred = target.copy()
    pred[6, 8] = (12, 234, 99)  # unrepaired random replacement
    pred[2, 9] = (50, 60, 70)  # damaged authorial 1px #2
    pred[9, 9] = (250, 250, 10)  # extra spurious 1px dot

    metrics = evaluate_single_pixel_metrics(pred, target, replacements=reps)
    assert metrics["authorial_1px_total"] == 2
    assert metrics["authorial_1px_color_matched"] == 1
    assert metrics["authorial_1px_color_recall"] == pytest.approx(0.5)
    assert metrics["authorial_1px_isolation_recall"] == pytest.approx(0.5)
    assert metrics["spurious_1px_count"] == 2
    assert metrics["replaced_total"] == 2
    assert metrics["replaced_exact_restored"] == 1
    assert metrics["replaced_palette_recall"] == pytest.approx(1.0)
    assert metrics["replaced_random_recall"] == pytest.approx(0.0)
    assert metrics["clean_false_damage_count"] == 2
    assert metrics["clean_authorial_1px_total"] == 2
    assert metrics["clean_authorial_1px_damaged"] == 1


def _build_pixelart_fixture(root: Path) -> Path:
    """Create a tiny .pixelart corpus with one prominent authorial 1px red dot."""
    root.mkdir(parents=True, exist_ok=True)
    rows = [[0 for _ in range(32)] for _ in range(32)]
    rows[16][16] = 1
    payload = {
        "format": "pixelart",
        "version": 1,
        "encoding": "rows",
        "palette_mode": "embedded",
        "width": 32,
        "height": 32,
        "palette": ["#285078", "#FA1414"],
        "rows": rows,
    }
    (root / "tiny_eye.pixelart").write_text(json.dumps(payload), encoding="utf-8")
    return root


def test_indexed_dataset_near_pixelart_v2_oversamples_1px_and_anchors_replacements(
    tmp_path: Path,
) -> None:
    corpus_dir = _build_pixelart_fixture(tmp_path / "corpus")
    deg_cfg = DegradationConfig(profile="near_pixelart_v2")
    pipeline = DegradationPipeline(deg_cfg)
    assert pipeline.uses_detail_oversampling()
    assert pipeline.uses_sparse_replacements()

    ds = IndexedPixelartDataset(
        DatasetConfig(
            data_dir=str(corpus_dir),
            input_size=32,
            target_size=16,
            epoch_length=200,
            source_format="pixelart",
        ),
        deg_cfg,
    )
    random.seed(42)
    red = torch.tensor([250 / 255.0, 20 / 255.0, 20 / 255.0]).view(3, 1, 1)
    hits_with_red_eye = 0
    for idx in range(200):
        sample = ds[idx]
        inp, tgt = sample["input_rgb"], sample["target_rgb"]
        assert inp.shape == (3, 32, 32)
        assert tgt.shape == (3, 16, 16)
        if (tgt - red).abs().max(dim=0).values.min().item() < 1e-3:
            hits_with_red_eye += 1

    # Random crop on 32x32 with 16x16 target hits (16, 16) ~25% of the time;
    # 35% detail oversampling lifts it well above 45%.
    assert hits_with_red_eye > 85


def test_train_loop_structural_v2_with_near_pixelart_v2_end_to_end(tmp_path: Path) -> None:
    corpus_dir = _build_pixelart_fixture(tmp_path / "corpus")
    out_dir = tmp_path / "run"

    cfg = Config(
        dataset=DatasetConfig(
            data_dir=str(corpus_dir),
            input_size=32,
            target_size=16,
            epoch_length=8,
            source_format="pixelart",
        ),
        dataloader=DataLoaderConfig(batch_size=4, num_workers=0, shuffle=False),
        model=ModelConfig(name="residual_cnn", base_channels=16, num_blocks=2, head_type="rgb"),
        training=TrainingConfig(
            epochs=1,
            lr=1e-3,
            device="cpu",
            loss="structural_v2",
            save_dir=str(out_dir),
            seed=42,
            log_every_n_steps=1,
        ),
        degradation=DegradationConfig(profile="near_pixelart_v2"),
    )

    train_loop(cfg)
    metrics_path = out_dir / TRAINING_METRICS_FILE
    assert metrics_path.exists()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["loss_function"] == "structural_v2"
    assert metrics["epochs_completed"] == 1
    assert set(metrics["last_loss_components"].keys()) == {"pixel", "pair", "pal", "mse"}
