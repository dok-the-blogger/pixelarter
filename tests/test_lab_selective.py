"""Offline Lab comparisons use the published images, including the original alpha mask."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from pixelarter.cli import main
from pixelarter.lab.registry import ModelEntry, ModelRegistry
from pixelarter.lab.runner import LabRunner, _png_data_uri
from pixelarter.lab.selective import _boundary_counts, selective_report


def _case(source, **outputs):
    return {
        "input": _png_data_uri(source),
        "models": {name: {"image": _png_data_uri(pred)} for name, pred in outputs.items()},
    }


def _publish(path: Path, works: list[dict]) -> None:
    registry = ModelRegistry(
        models=[ModelEntry(name, name, "candidate", "residual_cnn", 8, 1) for name in "abc"]
    )
    LabRunner(path, device="cpu").publish(
        registry, paired_ui={"benchmark": "fixture", "works": works}, auto_quasi=False
    )


def test_cli_weights_works_and_pixels_separately(tmp_path, monkeypatch, capsys):
    works = []
    for width in (1, 3):
        target = np.zeros((1, width, 3), dtype=np.uint8)
        source = target + 1  # Even a one-level defect counts before palette projection.
        a, b = (target, source) if width == 1 else (source, target)
        cases = {
            "dirty": _case(source, a=a, b=b, c=target),
            "clean": _case(target, a=target, b=target, c=target),
        }
        works.append({"id": str(width), "truth": _png_data_uri(target), "cases": cases})
    _publish(tmp_path, works)
    monkeypatch.setattr(sys, "argv", ["pixelarter", "lab", "selective", "--lab-dir", str(tmp_path)])
    main()
    report = json.loads(capsys.readouterr().out)
    stats = report["cases"]["dirty"]["restoration"]
    assert stats["micro_a_pct"] == 25 and stats["micro_b_pct"] == 75
    assert stats["macro_a_pct"] == stats["macro_b_pct"] == 50
    assert stats["a_wins"] == stats["b_wins"] == 1
    empty = report["cases"]["clean"]["restoration"]
    assert empty["excluded"] == 2 and empty["ties"] == 0
    assert empty["micro_b_pct"] is empty["macro_b_pct"] is None
    assert report["cases"]["dirty"]["preservation"]["pixels"] == 0
    assert report["overall"]["preservation"]["ties"] == 2
    overall = report["overall"]["all"]
    assert overall["net_b_minus_a"] == 2 and overall["pixels"] == 8
    assert overall["macro_a_pct"] == 75 and overall["micro_a_pct"] == 62.5
    assert overall["a_wins"] == overall["b_wins"] == 1 and overall["ties"] == 0
    assert report["overall"]["boundary_4"]["a"]["f1_pct"] is None
    assert report["overall"]["boundary_4_tol1"]["b"]["f1_pct"] is None
    assert report["overall"]["extra_l_corners_2x2"] == {"a": 0, "b": 0}
    override = selective_report(tmp_path, "b", "c")
    assert override["overall"]["all"]["net_b_minus_a"] == 1
    with pytest.raises(ValueError, match="distinct"):
        selective_report(tmp_path, "b", "b")
    with pytest.raises(ValueError, match="Missing Paired prediction"):
        selective_report(tmp_path, model_b="missing")


def test_structures_ignore_color_phase_and_transparent_pixels(tmp_path):
    checker = np.indices((2, 3)).sum(axis=0) % 2
    rgb = np.repeat(checker[:, :, None], 3, axis=2).astype(np.uint8)
    target = np.dstack([rgb, np.array([[255, 1, 0]] * 2, dtype=np.uint8)])
    flat = np.zeros_like(rgb)
    cases = {"mush": _case(flat, a=flat, b=1 - rgb)}
    _publish(tmp_path, [{"truth": _png_data_uri(target), "cases": cases}])
    result = selective_report(tmp_path)["overall"]
    assert result["all"]["pixels"] == 4 and result["all"]["hits_b"] == 0
    for name, n in [("dither_2x2", 1), ("boundary_4", 4), ("boundary_4_tol1", 4)]:
        assert result[name]["a"]["fn"] == n and result[name]["a"]["f1_pct"] == 0
        assert result[name]["b"]["tp"] == n and result[name]["b"]["f1_pct"] == 100


def test_boundary_matching_is_one_to_one_and_locks_exact_hits():
    center = np.array([[False, True, False]])
    sides = ~center
    assert _boundary_counts(center, sides).tolist() == [[0, 2, 1], [1, 1, 0]]
    assert _boundary_counts(sides, center).tolist() == [[0, 1, 2], [1, 0, 1]]
    left = np.array([[True, False, False]])
    right = left[:, ::-1]
    # A 2px shift cannot wrap. An exact match in between cannot be reassigned.
    assert _boundary_counts(left, right)[1].tolist() == [0, 1, 1]
    assert _boundary_counts(left | center, right | center)[1].tolist() == [1, 1, 1]
    top_left = np.array([[True, False], [False, False]])
    assert _boundary_counts(top_left, top_left[::-1, ::-1])[1].tolist() == [1, 0, 0]


def test_boundary_tolerance_requires_same_orientation(tmp_path):
    target = np.zeros((3, 3, 3), dtype=np.uint8)
    target[:, 1:] = 1
    shifted = np.zeros_like(target)
    shifted[:, 2:] = 1
    cases = {"edge": _case(target, a=shifted, b=target.transpose(1, 0, 2))}
    _publish(tmp_path, [{"truth": _png_data_uri(target), "cases": cases}])
    result = selective_report(tmp_path)["overall"]
    assert result["boundary_4"]["a"]["f1_pct"] == 0
    assert result["boundary_4_tol1"]["a"]["f1_pct"] == 100
    assert result["boundary_4_tol1"]["b"]["f1_pct"] == 0


def test_extra_corner_counts_new_visible_positions_only(tmp_path):
    target = np.zeros((2, 3, 4), dtype=np.uint8)
    target[:, :, 3] = 255
    target[0, 2, 3] = 0
    # Left window is visible, right window is partially hidden.
    corner = target[:, :, :3].copy()
    corner[1, 1] = 1
    three_colors = corner.copy()
    three_colors[0, 0] = 2
    existing = target.copy()
    existing[0, 0, 0] = 2
    cases = {"turn": _case(target[:, :, :3], a=corner, b=three_colors)}
    _publish(tmp_path, [{"truth": _png_data_uri(t), "cases": cases} for t in (target, existing)])
    result = selective_report(tmp_path)["overall"]
    assert result["extra_l_corners_2x2"] == {"a": 1, "b": 0}


def test_preservation_ring_includes_diagonals_without_wrapping(tmp_path):
    target = np.zeros((4, 5, 4), dtype=np.uint8)
    target[:, :, 3] = 255
    target[-1, -1, 3] = 0
    source = target[:, :, :3].copy()
    source[0, 0, 0] = source[-1, -1, 0] = 1
    damaged = source.copy()
    damaged[1, 1] = 1
    cases = {"edge": _case(source, a=source, b=damaged)}
    _publish(tmp_path, [{"truth": _png_data_uri(target), "cases": cases}])
    result = selective_report(tmp_path)["overall"]
    assert result["restoration"]["pixels"] == 1
    assert result["preservation"]["pixels"] == 18
    ring = result["preservation_ring"]
    assert ring["pixels"] == 3 and ring["net_b_minus_a"] == -1
    assert result["boundary_4"]["b"]["fp"] == 6


def test_single_pixel_protection_splits_intact_and_damaged_accents(tmp_path):
    target = np.zeros((5, 5, 3), dtype=np.uint8)
    target[1, 1, 0] = target[3, 3, 0] = 1
    source = target.copy()
    source[1, 1] = 0
    clean_but_missing_accent = target.copy()
    clean_but_missing_accent[3, 3] = 0
    cases = {"mixed": _case(source, a=source, b=clean_but_missing_accent)}
    _publish(tmp_path, [{"truth": _png_data_uri(target), "cases": cases}])
    result = selective_report(tmp_path)["overall"]
    assert result["authorial_1px"]["pixels"] == 2
    assert result["authorial_1px"]["ties"] == 1
    assert result["preservation_1px"]["pixels"] == 1
    assert result["preservation_1px"]["net_b_minus_a"] == -1


def test_mismatched_images_and_non_json_source_fail_closed(tmp_path):
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    cases = {"clean": _case(rgb, a=rgb, b=rgb[:1])}
    _publish(tmp_path, [{"truth": _png_data_uri(rgb), "cases": cases}])
    with pytest.raises(ValueError, match="dimensions"):
        selective_report(tmp_path)
    with (tmp_path / "lab-data.js").open("a") as fh:
        fh.write("alert('ignored');")
    with pytest.raises(json.JSONDecodeError):
        selective_report(tmp_path)
