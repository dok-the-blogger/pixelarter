import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from pixelarter.evaluation import Reference, Work, evaluate, select_works
from pixelarter.formats.pixelart import save_pixelart
from pixelarter.models.pixelart import PixelArtImage


def write_art(path, rows, palette, transparent=None):
    indices = np.asarray(rows, dtype=np.int32)
    height, width = indices.shape
    art = PixelArtImage(width, height, "embedded", None, palette, transparent, indices)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_pixelart(art, str(path))
    return Work(path.stem, path)


def cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "pixelarter.cli", "evaluate", *map(str, args)],
        capture_output=True,
        text=True,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
        check=False,
    )


def test_identical_inputs_exact_colors_contours_and_clean_damage(tmp_path):
    art = write_art(
        tmp_path / "strip.pixelart",
        [[0, 1, 3, 2, 2, 2]],
        ["#000000", "#000000", "#ffffff", "#000000"],
        transparent=0,
    )
    seen = []

    def black_prediction(image):
        seen.append(hashlib.sha256(image.tobytes()).hexdigest())
        return Image.new("RGB", image.size)

    report = evaluate([art], black_prediction)
    cases = report["works"][0]["cases"]
    assert seen == [c["input_rgb_sha256"] for c in cases.values()]
    assert report == evaluate([art], black_prediction)
    assert len(set(seen[:3])) > 1
    clean = report["summary"]["clean"]
    assert clean["nearest_palette"]["changed_clean_cells"] == 0
    assert clean["rgb_model"] == {
        "visible_cells": 5,
        "correct_cells": 2,
        "accuracy": 2 / 5,
        "edge_cells": 3,
        "correct_edge_cells": 2,
        "edge_accuracy": 2 / 3,
        "interior_accuracy": 0.0,
        "changed_clean_cells": 3,
    }
    assert all("changed_clean_cells" not in s for s in report["summary"]["blur_0.8"].values())


def test_empty_regions_and_pooled_cell_counts(tmp_path):
    black = write_art(tmp_path / "black.pixelart", [[0]], ["#000000", "#ffffff"])
    white = write_art(tmp_path / "white.pixelart", [[1, 1, 1]], ["#000000", "#ffffff"])
    empty = write_art(tmp_path / "empty.pixelart", [[0, 0]], ["#ff0000"], transparent=0)
    report = evaluate([black, white, empty], lambda image: Image.new("RGB", image.size))
    pooled = report["summary"]["clean"]["rgb_model"]
    assert pooled["accuracy"] == pooled["interior_accuracy"] == 0.25
    assert pooled["edge_cells"] == 0 and pooled["edge_accuracy"] is None
    fully_transparent = report["works"][-1]["cases"]["clean"]["methods"]["rgb_model"]
    assert fully_transparent["visible_cells"] == 0 and fully_transparent["accuracy"] is None
    assert fully_transparent["changed_clean_cells"] == 0


def test_palette_projection_uses_declared_colors_and_stable_ties(tmp_path):
    for order in (["#020000", "#000000"], ["#000000", "#020000"]):
        art = write_art(tmp_path / "tie.pixelart", [[order.index("#000000")]], order)
        reference = Reference(art.path)
        assert reference.score(Image.new("RGB", (1, 1), (1, 0, 0))).correct == 1
        assert reference.score(Image.new("RGB", (1, 1), (255, 0, 0))).correct == 0
        with pytest.raises(ValueError, match="logical grid"):
            reference.score(Image.new("RGB", (2, 1)))


def test_manifest_holdout_only_and_report_safety(tmp_path):
    inside = "holdout/pixelart/art.pixelart"
    write_art(tmp_path / inside, [[0, 1]], ["#ff0000", "#00ff00"])
    samples = [
        {
            "id": "absent-train",
            "split": "train",
            "path": "train/missing.pixelart",
            "source_group": "a",
        },
        {
            "id": "held",
            "split": "holdout",
            "path": inside,
            "source_group": "b",
            "sha256": hashlib.sha256((tmp_path / inside).read_bytes()).hexdigest(),
        },
    ]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"version": 1, "samples": samples}))
    report_file = tmp_path / "reports" / "quality.json"
    result = cli(tmp_path, "--report", report_file)
    assert result.returncode == 0, result.stderr
    report = json.loads(report_file.read_text())
    assert [(w["id"], w["source_group"]) for w in report["works"]] == [("held", "b")]
    assert report["model"] is None
    assert cli(manifest, "--report", manifest).returncode != 0
    samples[1]["source_group"] = "a"
    manifest.write_text(json.dumps({"version": 1, "samples": samples}))
    previous = report_file.read_bytes()
    result = cli(manifest, "--report", report_file)
    assert result.returncode != 0 and "also occurs in train" in result.stderr
    assert report_file.read_bytes() == previous
    samples.pop(0)
    samples[0]["sha256"] = "0" * 64
    manifest.write_text(json.dumps({"version": 1, "samples": samples}))
    result = cli(manifest, "--report", report_file)
    assert result.returncode != 0 and "manifest SHA-256" in result.stderr
    assert report_file.read_bytes() == previous
    samples[0]["path"] = "../elsewhere.pixelart"
    manifest.write_text(json.dumps({"version": 1, "samples": samples}))
    with pytest.raises(ValueError, match="within the corpus"):
        select_works(manifest)


def test_cli_scores_rgb_checkpoint_on_small_image(tmp_path):
    import torch

    from pixelarter.models.baseline import BaselineCNN

    art = write_art(tmp_path / "tiny.pixelart", [[0, 1, 1]], ["#000000", "#ffffff"])
    model = BaselineCNN()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    checkpoint = tmp_path / "weights.pth"
    torch.save({"model_state_dict": model.state_dict()}, checkpoint)
    config = tmp_path / "config.yaml"
    config.write_text("dataset: {data_dir: unused}\n")
    result = cli(art.path, "--checkpoint", checkpoint, "--config", config, "--device", "cpu")
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert (
        report["model"]["checkpoint_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    )
    assert report["summary"]["clean"]["rgb_model"]["changed_clean_cells"] == 2
    assert report["summary"]["clean"]["nearest_palette"]["changed_clean_cells"] == 0


@pytest.mark.parametrize(("height", "width"), [(1, 1), (7, 23), (35, 48)])
def test_tiled_evaluation_preserves_grid_alignment(height, width):
    import torch

    from pixelarter.inference.pipeline import restore_tiled

    source = np.random.default_rng(17).integers(0, 256, (height, width, 3), dtype=np.uint8)
    restored = restore_tiled(torch.nn.Identity(), Image.fromarray(source))
    np.testing.assert_array_equal(np.asarray(restored), source)
