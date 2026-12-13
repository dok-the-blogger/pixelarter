"""A screen may warm the prediction cache but must leave the published Lab intact."""

import json
import sys
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from pixelarter.cli import main
from pixelarter.config import ModelConfig
from pixelarter.formats.pixelart import save_pixelart
from pixelarter.lab import LabRunner, ModelEntry, ModelRegistry, paired
from pixelarter.lab.screen import screen_report
from pixelarter.lab.selective import selective_report
from pixelarter.models.factory import build_model
from pixelarter.models.pixelart import PixelArtImage


def _suite(root):
    works = root / "art"
    works.mkdir()
    for name, size in zip("bedac", (21, 30, 24, 16, 21), strict=True):
        image = PixelArtImage(
            width=size,
            height=size,
            palette_mode="embedded",
            palette_id=None,
            palette=["#0f0f0f", "#f0f0f0", "#888888"],
            transparent_index=2,
            indices=(np.indices((size, size)).sum(axis=0) % 3).astype(np.uint8),
        )
        save_pixelart(image, works / f"{name}.pixelart")
    paired.write_paired_dir_suite_manifest(works, root / "paired_suite.json")
    torch.manual_seed(2)
    models = []
    for name in ("a", "b", "other"):
        path = root / f"{name}.pth"
        if name != "other":
            net = build_model(ModelConfig(name="residual_cnn", base_channels=8, num_blocks=1))
            torch.save(net.state_dict(), path)
        models.append(
            ModelEntry(name, name, "candidate", "residual_cnn", 8, 1, weights_path=str(path))
        )
    registry = ModelRegistry(models=models)
    registry.set_ab_roles("a", "b")
    registry.save(root / "models.json")
    return registry


def test_screen_cli_reuses_full_cache_and_matches_selective(tmp_path, capsys, monkeypatch):
    registry = _suite(tmp_path)
    suite = tmp_path / "paired_suite.json"
    for name in ("index.html", "lab-data.js", "ai_digest.json"):
        (tmp_path / name).write_text("previous publication")
    before = {p: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    synth = Mock(wraps=paired._synthesize_paired_case)
    monkeypatch.setattr(paired, "_synthesize_paired_case", synth)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pixelarter",
            "lab",
            "screen",
            "--lab-dir",
            str(tmp_path),
            "--works",
            "3",
            "--device",
            "cpu",
        ],
    )
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["scope"] == "screen"
    assert synth.call_count == 9
    assert report["work_ids"] == ["a", "c", "e"]
    assert set(report["cases"]) == {"clean", "dither_mush", "contour_craft"}
    assert report["cache"]["raw_misses"] > 0
    assert {p: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()} == before
    assert not (tmp_path / "crops").exists()

    # Materialize the same slice through the usual report builder using only cache hits.
    _, digest, subset = paired.load_paired_suite(suite, screen_works=3)
    assert digest == report["benchmark_sha256"]
    runner = LabRunner(tmp_path, device="cpu")
    registry.models.pop()
    ui, _ = runner.evaluate_paired_cases(registry, subset)
    assert runner.model_forward_calls == 0
    runner.publish(registry, paired_ui=ui, auto_quasi=False)
    full = selective_report(tmp_path)
    assert full["overall"] == report["overall"]
    assert full["cases"] == report["cases"]

    # Full suite keeps its original identity and computes only missing predictions.
    _, full_digest, all_works = paired.load_paired_suite(suite)
    assert (
        full_digest == paired.load_pixelart_dir_works(tmp_path / "art", paired.QUASI_ART_CASES)[1]
    )
    assert full_digest != digest
    assert len(all_works) == 5 and all(len(w["inputs"]) == 6 for w in all_works)
    full_runner = LabRunner(tmp_path, device="cpu")
    full_runner.evaluate_paired_cases(registry, all_works)
    assert full_runner.cache.stats()["proj_hits"] >= 18
    assert full_runner.model_forward_calls > 0


def test_screen_respects_manifest_and_validates_choices(tmp_path):
    _suite(tmp_path)
    paired.write_paired_dir_suite_manifest(
        tmp_path / "art",
        tmp_path / "paired_suite.json",
        work_ids=["c", "a", "b"],
        cases=["jpeg80_420"],
    )
    report = screen_report(tmp_path, "b", "a", works=1, device="cpu")
    assert report["work_ids"] == ["b"]
    assert list(report["cases"]) == ["jpeg80_420"]
    assert (report["model_a"], report["model_b"]) == ("b", "a")
    with pytest.raises(ValueError, match="distinct"):
        screen_report(tmp_path, "a", "a")
    with pytest.raises(ValueError, match="positive"):
        screen_report(tmp_path, works=0)
    with pytest.raises(ValueError, match="positive"):
        screen_report(tmp_path, batch_size=-1)


def test_custom_batch_does_not_pollute_default_predictions(tmp_path):
    model = ModelEntry("a", "a", "candidate", "residual_cnn", 8, 1)
    source = np.zeros((5, 5, 3), dtype=np.uint8)
    palette = np.array([[0, 0, 0], [255, 255, 255]], dtype=np.uint8)
    for batch, value in [(32, 255), (16, 0)]:
        runner = LabRunner(tmp_path, device="cpu", batch_size=batch)
        raw, proj = runner.infer_cached(
            model, source, palette, precomputed_rgb=np.full_like(source, value)
        )
        assert np.all(raw == value) and np.all(proj == value)
    for batch, value in [(32, 255), (16, 0)]:
        runner = LabRunner(tmp_path, device="cpu", batch_size=batch)
        raw, proj = runner.infer_cached(model, source, palette)
        assert np.all(raw == value) and np.all(proj == value)
        assert runner.model_forward_calls == 0
