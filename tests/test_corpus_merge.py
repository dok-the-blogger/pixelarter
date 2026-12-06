"""Tests for pixelarter corpus merge, holdout exclusion, manifest loading, and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pixelarter.config import DatasetConfig, DegradationConfig
from pixelarter.data.corpus import load_manifest_paths, merge_corpora
from pixelarter.data.dataset import PixelartDataset
from pixelarter.data.indexed import IndexedPixelartDataset
from pixelarter.formats.pixelart import save_pixelart
from pixelarter.models.pixelart import PixelArtImage


def _write_work(path: Path, pattern: str, *, swap_palette: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = 32, 32
    yy, xx = np.indices((h, w), dtype=np.int32)
    palette = ["#102030", "#E0A060", "#20C040", "#D02050"]

    if pattern == "stripes":
        indices = (yy // 4) % 4
    elif pattern == "checker":
        indices = ((xx // 4) + (yy // 4)) % 4
    elif pattern == "diagonal":
        indices = ((xx + yy) // 5) % 4
    elif pattern == "diagonal_1px_tweaked":
        indices = ((xx + yy) // 5) % 4
        indices[0, 0] = (indices[0, 0] + 1) % 4
    else:
        raise ValueError(pattern)

    if swap_palette:
        palette = list(reversed(palette))
        indices = 3 - indices

    img = PixelArtImage(
        width=w,
        height=h,
        palette_mode="embedded",
        palette_id=None,
        palette=palette,
        transparent_index=None,
        indices=indices,
    )
    save_pixelart(img, str(path))
    return path


def test_merge_corpora_deduplicates_exact_and_near_and_excludes_holdout(tmp_path: Path) -> None:
    c1 = tmp_path / "corpus-v2"
    c2 = tmp_path / "corpus-v4"
    holdout = tmp_path / "holdout-v3"

    _write_work(c1 / "a_stripes.pixelart", "stripes")
    _write_work(c1 / "b_checker.pixelart", "checker")
    # Same logical pixels as a_stripes, just reversed palette order -> exact pixel_sha256 duplicate
    _write_work(c2 / "a_stripes_reindexed.pixelart", "stripes", swap_palette=True)
    # Exact match with holdout -> must be dropped
    _write_work(c2 / "leaked_exact.pixelart", "diagonal")
    # Near-duplicate (1px tweak) of holdout -> must be dropped by dhash
    _write_work(c2 / "leaked_near.pixelart", "diagonal_1px_tweaked")

    _write_work(holdout / "h_diag.pixelart", "diagonal")

    out_manifest = tmp_path / "merged" / "corpus-merged.jsonl"
    summary_file = tmp_path / "merged" / "summary.json"
    report = merge_corpora(
        include_paths=[c1, c2],
        exclude_paths=[holdout],
        output_manifest=out_manifest,
        summary_path=summary_file,
        dhash_threshold=8,
    )

    assert report.included_works == 2
    assert report.scanned_candidates == 5
    assert report.excluded_works_indexed == 1
    assert report.dropped_excluded_exact == 1
    assert report.dropped_excluded_near == 1
    assert report.dropped_duplicate_exact == 1
    assert report.dropped_duplicate_near == 0
    assert summary_file.exists()

    paths = load_manifest_paths(out_manifest)
    assert {p.name for p in paths} == {"a_stripes.pixelart", "b_checker.pixelart"}

    # Re-running produces the exact same deterministic dataset_sha256
    report2 = merge_corpora(
        include_paths=[c1, c2],
        exclude_paths=[holdout],
        output_manifest=out_manifest,
        dhash_threshold=8,
    )
    assert report2.dataset_sha256 == report.dataset_sha256


def test_datasets_load_directly_from_manifest_path_and_jsonl_data_dir(tmp_path: Path) -> None:
    c1 = tmp_path / "c1"
    c2 = tmp_path / "c2"
    _write_work(c1 / "w1.pixelart", "stripes")
    _write_work(c2 / "w2.pixelart", "checker")

    manifest = tmp_path / "combined.jsonl"
    merge_corpora(include_paths=[c1, c2], output_manifest=manifest)

    deg = DegradationConfig(profile="near_pixelart_v2")

    # 1. Explicit manifest_path on IndexedPixelartDataset
    idx_ds = IndexedPixelartDataset(
        DatasetConfig(
            data_dir=str(tmp_path),
            manifest_path=str(manifest),
            input_size=32,
            target_size=16,
            epoch_length=4,
            source_format="pixelart",
        ),
        deg,
    )
    assert len(idx_ds.image_paths) == 2
    sample = idx_ds[0]
    assert sample["input_rgb"].shape == (3, 32, 32)
    assert sample["target_rgb"].shape == (3, 16, 16)

    # 2. Passing the .jsonl file directly as data_dir to PixelartDataset (source_format="auto")
    rgb_ds = PixelartDataset(
        DatasetConfig(
            data_dir=str(manifest),
            input_size=32,
            target_size=16,
            epoch_length=4,
            source_format="auto",
        ),
        deg,
    )
    assert rgb_ds.indexed_dataset is not None
    assert len(rgb_ds.image_paths) == 2
    inp, tgt = rgb_ds[0]
    assert inp.shape == (3, 32, 32)
    assert tgt.shape == (3, 16, 16)


def test_cli_corpus_merge_outputs_valid_json_report(tmp_path: Path) -> None:
    c1 = tmp_path / "c1"
    holdout = tmp_path / "holdout"
    _write_work(c1 / "keep.pixelart", "stripes")
    _write_work(c1 / "drop.pixelart", "diagonal")
    _write_work(holdout / "h.pixelart", "diagonal")

    out_manifest = tmp_path / "out" / "train.jsonl"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pixelarter.cli",
            "corpus",
            "merge",
            "--include",
            str(c1),
            "--exclude",
            str(holdout),
            "-o",
            str(out_manifest),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["included_works"] == 1
    assert payload["dropped_excluded_exact"] == 1
    assert Path(payload["output_manifest"]).exists()
    assert len(payload["dataset_sha256"]) == 64


def test_merge_corpora_rejects_empty_result(tmp_path: Path) -> None:
    c1 = tmp_path / "c1"
    holdout = tmp_path / "holdout"
    _write_work(c1 / "only.pixelart", "stripes")
    _write_work(holdout / "h.pixelart", "stripes")

    with pytest.raises(ValueError, match="0 works"):
        merge_corpora(
            include_paths=[c1],
            exclude_paths=[holdout],
            output_manifest=tmp_path / "empty.jsonl",
        )
