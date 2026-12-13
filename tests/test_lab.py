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


def test_wild_medoid_matches_production_euclidean_distance():
    """9x0, 6x100, 1x255 patch: Euclidean medoid is 0, squared Euclidean would pick 100."""
    from pixelarter.lab.wild import sample_grid_from_source

    values = [0] * 9 + [100] * 6 + [255]
    patch = np.array(values, dtype=np.uint8).reshape(4, 4, 1)
    rgb = np.repeat(patch, 3, axis=-1)
    sampled = sample_grid_from_source(rgb, grid_width=1, grid_height=1, cell_size=4, sample_side=4, mode="medoid")
    assert tuple(int(c) for c in sampled[0, 0]) == (0, 0, 0)


def test_read_training_curves_supports_epoch_history_and_loss_components(tmp_path):
    from pixelarter.lab.registry import ModelEntry
    from pixelarter.lab.runner import _read_training_curves

    metrics_path = tmp_path / "training_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "epochs_completed": 2,
                "epoch_history": [
                    {
                        "epoch": 1,
                        "lr": 0.001,
                        "loss": 0.01874,
                        "epoch_seconds": 100.3,
                        "loss_components": {"mse": 0.00529, "pair": 0.00412, "grad": 0.0021},
                    },
                    {
                        "epoch": 2,
                        "lr": 0.001,
                        "loss": 0.01610,
                        "epoch_seconds": 99.8,
                        "loss_components": {"mse": 0.00461, "pair": 0.00350, "grad": 0.0018},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    entry = ModelEntry(
        alias="stage5-gated128x16",
        job_id="c366d809-128c-4016-8064-500000000100",
        role="candidate",
        architecture="gated_residual_cnn",
        base_channels=128,
        num_blocks=16,
        training_metrics_path=str(metrics_path),
    )
    curves = _read_training_curves(entry)
    assert len(curves) == 2
    assert curves[0]["epoch"] == 1
    assert curves[0]["loss"] == pytest.approx(0.01874)
    assert curves[0]["mse"] == pytest.approx(0.00529)
    assert curves[1]["pair"] == pytest.approx(0.00350)


def test_paired_regressions_include_both_directions_and_blind_ui_hides_selectors(tmp_path):
    from pixelarter.lab.registry import ModelEntry, ModelRegistry
    from pixelarter.lab.runner import LabRunner

    lab_dir = tmp_path / "lab"
    lab_dir.mkdir()
    reg = ModelRegistry(
        models=[
            ModelEntry(alias="mA", job_id="11111111-1111-1111-1111-111111111111", role="champion", architecture="residual_cnn", base_channels=64, num_blocks=6),
            ModelEntry(alias="mB", job_id="22222222-2222-2222-2222-222222222222", role="candidate", architecture="residual_cnn", base_channels=64, num_blocks=6),
        ],
        default_a="mA",
        default_b="mB",
    )
    reg.save(lab_dir / "models.json")
    target = np.zeros((4, 4, 4), dtype=np.uint8)
    target[:, :, 3] = 255
    target[0, 0, :3] = [255, 0, 0]
    target[0, 1, :3] = [0, 255, 0]
    pred_a = target[:, :, :3].copy()
    pred_a[0, 1] = [0, 0, 0]  # A wrong on 1 pixel
    pred_b = target[:, :, :3].copy()
    pred_b[0, 0] = [0, 0, 0]  # B wrong on 1 pixel, fixes A's pixel
    pred_b[1, 0] = [255, 0, 0]  # B breaks 1 more pixel

    work = {
        "id": "w1",
        "title": "TestWork",
        "target_rgba": target,
        "palette_rgb": [[0, 0, 0], [255, 0, 0], [0, 255, 0]],
        "inputs": {"xy": target[:, :, :3].copy()},
    }
    runner = LabRunner(lab_dir, device="cpu")
    ui_paired, _ = runner.evaluate_paired_cases(
        reg,
        [work],
        precomputed={("mA", "w1", "xy"): pred_a, ("mB", "w1", "xy"): pred_b},
    )
    assert ui_paired["pair_regressions"]["mA->mB"][0]["a_right_b_wrong"] == 2
    assert ui_paired["pair_regressions"]["mA->mB"][0]["a_wrong_b_right"] == 1
    assert ui_paired["pair_regressions"]["mB->mA"][0]["a_right_b_wrong"] == 1
    assert ui_paired["pair_regressions"]["mB->mA"][0]["a_wrong_b_right"] == 2

    runner.publish(reg, paired_ui=ui_paired)
    html = (lab_dir / "index.html").read_text(encoding="utf-8")
    assert "syncModelSelectors" in html
    assert "P.pair_regressions" in html


def test_default_compact_calib43_works_are_valid_and_cover_all_families() -> None:
    from importlib.resources import files

    from pixelarter.calib45.evaluator import CASES
    from pixelarter.lab.paired import DEFAULT_COMPACT_CALIB43_WORKS, DEFAULT_COMPACT_CASES

    manifest = json.loads(files("pixelarter.calib43").joinpath("benchmark.json").read_bytes())
    valid_ids = set(manifest["works"])
    assert len(DEFAULT_COMPACT_CALIB43_WORKS) == len(set(DEFAULT_COMPACT_CALIB43_WORKS)) == 12
    assert set(DEFAULT_COMPACT_CALIB43_WORKS).issubset(valid_ids)
    families = {wid.split("__")[0] for wid in DEFAULT_COMPACT_CALIB43_WORKS}
    assert families == {
        "cavestory-nx",
        "cdda-retrodays",
        "gbstudio-retro",
        "opengfx-iso",
        "opensurge-16bit",
    }
    assert set(DEFAULT_COMPACT_CASES).issubset(set(CASES))


def test_paired_suite_auto_publish_and_cache_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pixelarter.lab import paired as paired_mod
    from pixelarter.lab.paired import write_paired_suite_manifest

    lab_dir = tmp_path / "lab"
    lab_dir.mkdir()
    w_a = tmp_path / "mA.pth"
    w_b = tmp_path / "mB.pth"
    _make_tiny_checkpoint(w_a, seed=1)
    _make_tiny_checkpoint(w_b, seed=2)

    reg = ModelRegistry(
        models=[
            ModelEntry(
                alias="mA",
                job_id="11111111-1111-1111-1111-111111111111",
                role="champion",
                architecture="residual_cnn",
                base_channels=8,
                num_blocks=1,
                input_size=16,
                target_size=8,
                weights_path=str(w_a),
            ),
            ModelEntry(
                alias="mB",
                job_id="22222222-2222-2222-2222-222222222222",
                role="candidate",
                architecture="residual_cnn",
                base_channels=8,
                num_blocks=1,
                input_size=16,
                target_size=8,
                weights_path=str(w_b),
            ),
        ],
        default_a="mA",
        default_b="mB",
    )
    reg.save(lab_dir / "models.json")

    fake_archive = tmp_path / "fake-calib45.zip"
    fake_archive.write_bytes(b"mock-calib45-archive")

    rgba = np.zeros((8, 8, 4), dtype=np.uint8)
    rgba[:, :, 3] = 255
    rgba[2:6, 2:6, :3] = [200, 50, 50]
    rgba[3, 3, :3] = [40, 200, 80]
    vis = rgba[:, :, 3] != 0
    palette = np.array([[0, 0, 0], [200, 50, 50], [40, 200, 80]], dtype=np.int32)
    clean_rgb = rgba[:, :, :3].copy()
    noisy_rgb = np.clip(clean_rgb.astype(np.int16) + 15, 0, 255).astype(np.uint8)
    fake_works = [
        (
            {"id": "demo__sprite", "title": "Demo Sprite", "artist": "Test"},
            rgba,
            vis,
            palette,
            {"clean": clean_rgb, "xy": noisy_rgb},
        )
    ]
    monkeypatch.setattr(paired_mod, "load_calib45_works", lambda _path: fake_works)

    write_paired_suite_manifest(
        fake_archive,
        lab_dir / "paired_suite.json",
        benchmark="calib45",
        preset="compact",
        work_ids=["demo__sprite"],
        cases=["clean", "xy"],
    )

    runner1 = LabRunner(lab_dir, device="cpu", batch_size=4)
    stats1 = runner1.publish(reg)
    assert stats1.model_forward_calls == 4  # 2 models × 2 cases
    digest = json.loads((lab_dir / "ai_digest.json").read_text(encoding="utf-8"))
    assert digest["paired"] is not None
    assert digest["paired"]["benchmark"] == "calib45"
    assert len(digest["paired"]["leaderboard"]) == 2
    assert set(digest["paired"]["leaderboard"][0]["cases"].keys()) == {"clean", "xy"}

    # Second publish reuses two-level cache with zero forward passes.
    runner2 = LabRunner(lab_dir, device="cpu", batch_size=4)
    stats2 = runner2.publish(reg)
    assert stats2.model_forward_calls == 0
    assert stats2.raw_hits == 4
    assert stats2.proj_hits == 4


def test_paired_suite_rejects_tampered_sha_and_unknown_filters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pixelarter.lab import paired as paired_mod
    from pixelarter.lab.paired import load_paired_suite, write_paired_suite_manifest

    fake_archive = tmp_path / "fake-calib45.zip"
    fake_archive.write_bytes(b"original")
    suite_path = tmp_path / "paired_suite.json"
    write_paired_suite_manifest(
        fake_archive,
        suite_path,
        benchmark="calib45",
        preset="compact",
        work_ids=["w1"],
        cases=["clean"],
    )

    # Tampered archive SHA fails fast.
    fake_archive.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_paired_suite(suite_path)

    # Restore archive, test unknown work_id and unknown case.
    fake_archive.write_bytes(b"original")
    rgba = np.zeros((4, 4, 4), dtype=np.uint8)
    rgba[:, :, 3] = 255
    monkeypatch.setattr(
        paired_mod,
        "load_calib45_works",
        lambda _p: [({"id": "other"}, rgba, rgba[:, :, 3] != 0, np.zeros((1, 3), dtype=np.int32), {"clean": rgba[:, :, :3]})],
    )
    with pytest.raises(ValueError, match="Unknown paired work_ids"):
        load_paired_suite(suite_path)

    bad_case_suite = tmp_path / "bad_case.json"
    bad_case_suite.write_text(
        json.dumps(
            {
                "benchmark": "calib45",
                "archive_path": str(fake_archive),
                "cases": ["not_a_case"],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown paired cases"):
        load_paired_suite(bad_case_suite)


def test_paired_suite_loads_local_pixelart_works_dir(tmp_path: Path) -> None:
    from pixelarter.formats.pixelart import save_pixelart
    from pixelarter.lab.paired import DEFAULT_COMPACT_CASES, load_paired_suite
    from pixelarter.models.pixelart import PixelArtImage

    works_dir = tmp_path / "works"
    works_dir.mkdir()
    indices = np.array([[0, 1, 0, 1], [1, 2, 1, 2], [0, 1, 2, 0], [2, 2, 1, 0]], dtype=np.int32)
    img = PixelArtImage(
        width=4,
        height=4,
        palette_mode="embedded",
        palette_id=None,
        palette=["#112233", "#44aa66", "#eecc22"],
        transparent_index=None,
        indices=indices,
    )
    save_pixelart(img, works_dir / "sample_work.pixelart")

    suite_path = tmp_path / "paired_suite.json"
    suite_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "benchmark": "calib_art",
                "preset": "compact",
                "works_dir": "works",
                "cases": list(DEFAULT_COMPACT_CASES),
                "work_ids": [],
            }
        ),
        encoding="utf-8",
    )

    bench, bench_sha, works = load_paired_suite(suite_path)
    assert bench == "calib_art"
    assert len(bench_sha) == 64
    assert len(works) == 1
    assert works[0]["id"] == "sample_work"
    assert works[0]["artist"] == "sample"
    assert works[0]["target_rgba"].shape == (4, 4, 4)
    assert works[0]["palette_rgb"].shape == (3, 3)
    assert set(works[0]["inputs"].keys()) == set(DEFAULT_COMPACT_CASES)


def test_paired_dir_palette_excludes_unused_slots_and_rejects_fully_transparent(
    tmp_path: Path,
) -> None:
    from pixelarter.formats.pixelart import save_pixelart
    from pixelarter.lab.paired import load_pixelart_dir_works
    from pixelarter.models.pixelart import PixelArtImage

    # 1) Embedded palette has 4 colors, but visible pixels only use 2 (indices 0 and 2).
    works_dir = tmp_path / "used_only"
    works_dir.mkdir()
    indices = np.array([[0, 2, 0, 2], [2, 0, 2, 0], [0, 0, 2, 2], [2, 2, 0, 0]], dtype=np.int32)
    img = PixelArtImage(
        width=4,
        height=4,
        palette_mode="embedded",
        palette_id=None,
        palette=["#112233", "#ff0000", "#44aa66", "#00ff00"],
        transparent_index=None,
        indices=indices,
    )
    save_pixelart(img, works_dir / "sparse_work.pixelart")
    works, _sha = load_pixelart_dir_works(works_dir, cases=("clean",))
    assert len(works) == 1
    _info, _rgba, _vis, palette, _inputs = works[0]
    assert palette.shape == (2, 3)
    assert palette.tolist() == [[0x11, 0x22, 0x33], [0x44, 0xAA, 0x66]]

    # 2) Fully transparent .pixelart work must be rejected explicitly.
    empty_dir = tmp_path / "all_transparent"
    empty_dir.mkdir()
    empty_img = PixelArtImage(
        width=4,
        height=4,
        palette_mode="embedded",
        palette_id=None,
        palette=["#000000"],
        transparent_index=0,
        indices=np.zeros((4, 4), dtype=np.int32),
    )
    save_pixelart(empty_img, empty_dir / "empty_work.pixelart")
    with pytest.raises(ValueError, match="no visible pixels"):
        load_pixelart_dir_works(empty_dir, cases=("clean",))


def test_write_paired_dir_suite_manifest_resolves_relative_works_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pixelarter.formats.pixelart import save_pixelart
    from pixelarter.lab.paired import (
        QUASI_ART_CASES,
        load_paired_suite,
        write_paired_dir_suite_manifest,
    )
    from pixelarter.models.pixelart import PixelArtImage

    works_dir = tmp_path / "works"
    works_dir.mkdir()
    indices = np.array([[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]], dtype=np.int32)
    img = PixelArtImage(
        width=4,
        height=4,
        palette_mode="embedded",
        palette_id=None,
        palette=["#102030", "#d0e0f0"],
        transparent_index=None,
        indices=indices,
    )
    save_pixelart(img, works_dir / "demo_rel.pixelart")

    # Call with a relative works_dir while writing the manifest into a sibling subdirectory.
    monkeypatch.chdir(tmp_path)
    manifest_path = Path("lab") / "paired_suite.json"
    manifest = write_paired_dir_suite_manifest(Path("works"), manifest_path)
    assert Path(manifest["works_dir"]).is_absolute()
    assert Path(manifest["works_dir"]) == works_dir.resolve()

    bench, _sha, loaded = load_paired_suite(manifest_path)
    assert bench == "calib_art_quasi"
    assert len(loaded) == 1
    assert set(loaded[0]["inputs"].keys()) == set(QUASI_ART_CASES)


def test_paired_archive_suite_synthesizes_quasi_art_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pixelarter.lab import paired as paired_mod
    from pixelarter.lab.paired import (
        QUASI_ART_CASES,
        load_paired_suite,
        write_paired_suite_manifest,
    )

    fake_archive = tmp_path / "fake-calib45.zip"
    fake_archive.write_bytes(b"mock-calib45-archive-quasi")

    rgba = np.zeros((16, 16, 4), dtype=np.uint8)
    rgba[:, :, 3] = 255
    rgba[2:14, 2:14, :3] = [200, 60, 40]
    rgba[4:12:2, 4:12:2, :3] = [40, 180, 90]
    vis = rgba[:, :, 3] != 0
    palette = np.array([[0, 0, 0], [200, 60, 40], [40, 180, 90]], dtype=np.int32)
    fake_works = [
        (
            {"id": "demo__quasi", "title": "Demo Quasi", "artist": "Test"},
            rgba,
            vis,
            palette,
            {"clean": rgba[:, :, :3].copy()},
        )
    ]
    monkeypatch.setattr(paired_mod, "load_calib45_works", lambda _path: fake_works)

    suite_path = tmp_path / "lab" / "paired_suite.json"
    write_paired_suite_manifest(
        fake_archive,
        suite_path,
        benchmark="calib45",
        preset="quasi_art",
        work_ids=["demo__quasi"],
    )
    bench, _sha, loaded = load_paired_suite(suite_path)
    assert bench == "calib45"
    assert len(loaded) == 1
    assert set(loaded[0]["inputs"].keys()) == set(QUASI_ART_CASES)
    for case in QUASI_ART_CASES:
        assert loaded[0]["inputs"][case].shape == (16, 16, 3)
