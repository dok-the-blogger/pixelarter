"""Tests for Pixelarter Lab: registry, two-level cache, metrics, Wild import, and acceptance."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from pixelarter.config import ModelConfig
from pixelarter.lab import (
    LabRunner,
    ModelEntry,
    ModelRegistry,
    PairedTagSet,
    RawPredKey,
    TwoLevelCache,
    hash_rgb_bytes,
    import_wild_manifest,
    paired_ab_breakdown,
    paired_single_pixel_summary,
    paired_vs_nearest_palette,
    wild_ab_diff,
    wild_model_metrics,
)
from pixelarter.models.factory import build_model


def _make_tiny_checkpoint(path: Path, *, seed: int = 0) -> None:
    torch.manual_seed(seed)
    model = build_model(ModelConfig(name="residual_cnn", base_channels=8, num_blocks=1))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict()}, path)


def _make_wild_fixture(tmp_path: Path) -> Path:
    base = tmp_path / "arts" / "sample-wild"
    palette = [[10, 10, 10], [220, 40, 40], [40, 200, 80], [240, 240, 240]]

    for work_id, _title in [("1", "Портрет в шляпе"), ("4", "Дракон")]:
        wdir = base / work_id
        (wdir / "medoid").mkdir(parents=True, exist_ok=True)
        src = np.full((64, 64, 3), 10, dtype=np.uint8)
        src[16:48, 16:48] = [40, 200, 80]
        src[24, 24] = [220, 40, 40]
        Image.fromarray(src, mode="RGB").save(wdir / "source.jpg", format="JPEG")

        grid = np.full((16, 16, 3), 10, dtype=np.uint8)
        offset = 2 if work_id == "1" else 5
        grid[offset : offset + 8, offset : offset + 8] = [40, 200, 80]
        grid[offset + 2, offset + 2] = [220, 40, 40]
        Image.fromarray(grid, mode="RGB").save(wdir / "medoid" / "input-grid.png", format="PNG")

    manifest = {
        "mode_at_open": "medoid",
        "works": [
            {
                "id": 1,
                "title": "Портрет в шляпе",
                "source": "1.jpg",
                "grid": [16, 16],
                "cell_size": 4,
                "sample_side": 4,
                "palette_rgb": palette,
                "modes": {"medoid": {}},
            },
            {
                "id": 4,
                "title": "Дракон",
                "source": "4.jpg",
                "grid": [16, 16],
                "cell_size": 4,
                "sample_side": 4,
                "palette_rgb": palette,
                "modes": {"medoid": {}},
            },
        ],
    }
    manifest_path = base / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest_path


def test_two_level_cache_reuses_raw_prediction_on_palette_change(tmp_path: Path) -> None:
    cache = TwoLevelCache(tmp_path / "cache")
    inp = np.full((8, 8, 3), 100, dtype=np.uint8)
    raw_key = RawPredKey(
        weights_sha256="w" * 64,
        input_rgb_sha256=hash_rgb_bytes(inp),
        height=8,
        width=8,
        window=16,
        target=8,
    )
    calls = 0

    def compute() -> np.ndarray:
        nonlocal calls
        calls += 1
        return np.full((8, 8, 3), 105, dtype=np.uint8)

    pal1 = np.array([[0, 0, 0], [100, 100, 100], [255, 255, 255]], dtype=np.uint8)
    pal2 = np.array([[0, 0, 0], [110, 110, 110], [255, 255, 255]], dtype=np.uint8)

    _, proj1 = cache.get_or_compute(raw_key, pal1, None, compute)
    assert calls == 1
    assert tuple(int(v) for v in proj1[0, 0]) == (100, 100, 100)

    # Different palette reuses level-1 raw prediction with zero model calls.
    _, proj2 = cache.get_or_compute(raw_key, pal2, None, compute)
    assert calls == 1
    assert tuple(int(v) for v in proj2[0, 0]) == (110, 110, 110)
    assert cache.raw_hits == 1
    assert cache.proj_misses == 2


def test_wild_import_hashes_uncompressed_rgb_and_default_bookmarks(tmp_path: Path) -> None:
    manifest_path = _make_wild_fixture(tmp_path)
    out = tmp_path / "lab" / "wild_suite.json"
    suite = import_wild_manifest(manifest_path, output_manifest_path=out)
    assert len(suite["works"]) == 2

    w1 = suite["works"][0]
    mode = w1["modes"]["medoid"]
    # Raw RGB hash must differ from compressed PNG file hash.
    assert mode["raw_input_rgb_sha256"] != mode["png_file_sha256"]
    assert w1["bookmarks"][0]["x"] == 26
    assert w1["bookmarks"][0]["y"] == 234

    w4 = suite["works"][1]
    assert w4["bookmarks"][0]["x"] == 149
    assert w4["bookmarks"][0]["y"] == 171


def test_paired_ab_and_nearest_palette_and_1px_metrics(tmp_path: Path) -> None:
    target = np.zeros((4, 4, 3), dtype=np.uint8)
    target[1, 1] = [255, 0, 0]  # authorial 1px accent
    palette = np.array([[0, 0, 0], [255, 0, 0], [0, 255, 0]], dtype=np.uint8)

    # Model A matches target everywhere except (0, 0).
    pred_a = target.copy()
    pred_a[0, 0] = [0, 255, 0]

    # Model B fixes (0, 0), breaks (1, 1), and adds a different error at (3, 3).
    pred_b = target.copy()
    pred_b[1, 1] = [0, 0, 0]
    pred_b[3, 3] = [0, 255, 0]

    ab = paired_ab_breakdown(pred_a, pred_b, target)
    assert ab["a_wrong_b_right"] == 1
    assert ab["a_right_b_wrong"] == 2
    assert ab["both_wrong_diff"] == 0

    np_cmp = paired_vs_nearest_palette(pred_b, target, target, palette)
    assert np_cmp["a_right_b_wrong"] == 2  # damaged 2 clean nearest_palette cells

    px1_a = paired_single_pixel_summary(pred_a, target)
    px1_b = paired_single_pixel_summary(pred_b, target)
    assert px1_a["authorial_1px_color_matched"] == 1
    assert px1_b["authorial_1px_color_matched"] == 0

    tag_file = tmp_path / "calib43-tags.json"
    tag_file.write_text(
        json.dumps(
            {
                "version": "v1",
                "benchmark": "calib43",
                "benchmark_sha256": "abc123",
                "regions": [{"work_id": "w1", "tag": "1px-accents", "x": 1, "y": 1, "width": 1, "height": 1}],
            }
        ),
        encoding="utf-8",
    )
    tags = PairedTagSet.load(tag_file)
    tags.validate_benchmark("calib43", "abc123")
    mask = tags.mask_for("w1", "1px-accents", (4, 4))
    assert bool(mask[1, 1]) is True and int(mask.sum()) == 1
    with pytest.raises(ValueError):
        tags.validate_benchmark("calib43", "wrong-sha")


def test_wild_metrics_1px_appeared_disappeared_and_idempotency() -> None:
    inp = np.zeros((5, 5, 3), dtype=np.uint8)
    inp[1, 1] = [255, 0, 0]  # existing 1px point
    pred = np.zeros((5, 5, 3), dtype=np.uint8)
    pred[3, 3] = [0, 255, 0]  # new 1px point; (1, 1) disappeared
    second = pred.copy()

    m = wild_model_metrics(inp, pred, second_pass_rgb=second)
    assert m["changed_from_input_cells"] == 2
    assert m["appeared_1px_count"] == 1
    assert m["disappeared_1px_count"] == 1
    assert m["idempotency_changed_cells"] == 0
    assert wild_ab_diff(inp, pred)["diff_cells"] == 2


def test_acceptance_role_swap_zero_forwards_and_interrupted_publish_safety(tmp_path: Path) -> None:
    """Acceptance test from #14680: 0 forwards on A/B swap & atomic gallery survival on failure."""
    lab_dir = tmp_path / "lab"
    manifest_path = _make_wild_fixture(tmp_path)
    suite = import_wild_manifest(manifest_path, output_manifest_path=lab_dir / "wild_suite.json")

    w_mse = tmp_path / "weights" / "mse.pth"
    w_s3 = tmp_path / "weights" / "stage3.pth"
    w_s4 = tmp_path / "weights" / "stage4.pth"
    _make_tiny_checkpoint(w_mse, seed=1)
    _make_tiny_checkpoint(w_s3, seed=2)
    _make_tiny_checkpoint(w_s4, seed=3)

    reg = ModelRegistry()
    reg.upsert(
        ModelEntry(
            alias="mse-128x16",
            job_id="c366d809-128c-4016-8064-000000000100",
            role="baseline",
            architecture="residual_cnn",
            base_channels=8,
            num_blocks=1,
            input_size=16,
            target_size=8,
            loss_function="mse",
            weights_path=str(w_mse),
        )
    )
    reg.upsert(
        ModelEntry(
            alias="stage4-ctx128x16",
            job_id="c366d809-128c-4016-8064-400000000210",
            role="candidate",
            architecture="residual_cnn",
            base_channels=8,
            num_blocks=1,
            input_size=16,
            target_size=8,
            loss_function="structural_v2",
            weights_path=str(w_s4),
        )
    )
    reg.set_ab_roles("mse-128x16", "stage4-ctx128x16")
    reg.save(lab_dir / "models.json")

    # Initial build computes 2 models x 2 works x (1st pass + idempotency pass) = 8 forwards.
    runner1 = LabRunner(lab_dir, device="cpu", batch_size=4)
    w_ui, w_dig = runner1.evaluate_wild_suite(reg, suite, run_idempotency=True)
    stats1 = runner1.publish(reg, wild_ui=w_ui, wild_digest=w_dig)
    assert stats1.model_forward_calls > 0
    prev_html = (lab_dir / "index.html").read_text(encoding="utf-8")
    prev_data = (lab_dir / "lab-data.js").read_text(encoding="utf-8")

    # Add Stage 3 champion and rebuild: only Stage 3 runs forward passes.
    reg.upsert(
        ModelEntry(
            alias="stage3-res128x16",
            job_id="c366d809-128c-4016-8064-300000000100",
            role="champion",
            architecture="residual_cnn",
            base_channels=8,
            num_blocks=1,
            input_size=16,
            target_size=8,
            loss_function="structural_v2",
            weights_path=str(w_s3),
        )
    )
    reg.set_ab_roles("stage3-res128x16", "stage4-ctx128x16")
    reg.save(lab_dir / "models.json")

    runner2 = LabRunner(lab_dir, device="cpu", batch_size=4)
    w_ui2, w_dig2 = runner2.evaluate_wild_suite(reg, suite, run_idempotency=True)
    stats2 = runner2.publish(reg, wild_ui=w_ui2, wild_digest=w_dig2)
    assert 2 <= stats2.model_forward_calls <= 4  # only Stage 3 runs (2 works + idempotency if changed)

    # Swap A/B roles: ZERO model forward passes!
    reg.set_ab_roles("stage4-ctx128x16", "stage3-res128x16")
    reg.save(lab_dir / "models.json")
    runner3 = LabRunner(lab_dir, device="cpu", batch_size=4)
    w_ui3, w_dig3 = runner3.evaluate_wild_suite(reg, suite, run_idempotency=True)
    stats3 = runner3.publish(reg, wild_ui=w_ui3, wild_digest=w_dig3)
    assert stats3.model_forward_calls == 0

    stable_data_before_interrupt = (lab_dir / "lab-data.js").read_text(encoding="utf-8")
    stable_digest_before_interrupt = (lab_dir / "ai_digest.json").read_text(encoding="utf-8")

    # Simulate an interrupted candidate addition (missing weights file): previous gallery stays intact!
    reg.upsert(
        ModelEntry(
            alias="broken-candidate",
            job_id="00000000-0000-4000-8000-000000000999",
            role="candidate",
            architecture="residual_cnn",
            base_channels=8,
            num_blocks=1,
            input_size=16,
            target_size=8,
            weights_path=str(tmp_path / "does-not-exist.pth"),
        )
    )
    runner_fail = LabRunner(lab_dir, device="cpu", batch_size=4)
    with pytest.raises(FileNotFoundError):
        runner_fail.evaluate_wild_suite(reg, suite, run_idempotency=True)

    assert (lab_dir / "index.html").read_text(encoding="utf-8") == prev_html
    assert (lab_dir / "lab-data.js").read_text(encoding="utf-8") == stable_data_before_interrupt
    assert (lab_dir / "ai_digest.json").read_text(encoding="utf-8") == stable_digest_before_interrupt
    assert prev_data != stable_data_before_interrupt
