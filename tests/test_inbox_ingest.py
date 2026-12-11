"""Tests for batch inbox_v4 sprite ingestion and strict validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from pixelarter.data.corpus import merge_corpora
from pixelarter.data.inbox_ingest import ingest_inbox_folder


def _make_structured_sprite(width: int = 32, height: int = 32) -> np.ndarray:
    """Build a crisp 1x pixel-art sprite with distinct regions and clean dithering."""
    palette = np.array(
        [
            [20, 24, 36],
            [220, 60, 70],
            [60, 180, 90],
            [240, 210, 80],
            [70, 130, 220],
            [245, 245, 250],
        ],
        dtype=np.uint8,
    )
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = palette[0]
    img[2:14, 2:14] = palette[1]
    img[2:14, 16:30] = palette[2]
    img[16:30, 2:16] = palette[3]
    img[16:30, 18:30] = palette[4]
    # Add crisp 1px border / highlight runs so native 1x audit sees true 1px detail.
    img[14, 2:30] = palette[5]
    img[2:30, 15] = palette[5]
    img[5:11, 5:11] = palette[5]
    img[6, 6] = palette[0]
    img[7, 7] = palette[0]
    img[8, 8] = palette[0]
    return img


def test_ingest_lossless_1x_and_upscaled_pngs(tmp_path: Path) -> None:
    src = tmp_path / "inbox"
    out = tmp_path / "out"
    src.mkdir()

    sprite = _make_structured_sprite(32, 32)
    Image.fromarray(sprite, mode="RGB").save(src / "clean_1x.png")
    up3 = np.repeat(np.repeat(sprite, 3, axis=0), 3, axis=1)
    Image.fromarray(up3, mode="RGB").save(src / "clean_3x.png")

    # Non-square upscale (2x horizontal, 1x vertical) must be rejected.
    nonsquare = np.repeat(sprite, 2, axis=1)
    Image.fromarray(nonsquare, mode="RGB").save(src / "bad_nonsquare.png")

    # Blurry PNG must be rejected.
    blurred = Image.fromarray(up3, mode="RGB").filter(ImageFilter.GaussianBlur(radius=1.5))
    blurred.save(src / "bad_blur.png")

    report = ingest_inbox_folder(src, out, work_prefix="deceiver")

    assert report.total_files == 4
    assert report.accepted_count == 2
    assert report.rejected_count == 2

    accepted_by_file = {r.source_file: r for r in report.accepted}
    assert accepted_by_file["clean_1x.png"].cell_size == 1
    assert accepted_by_file["clean_1x.png"].width == 32
    assert accepted_by_file["clean_3x.png"].cell_size == 3
    assert accepted_by_file["clean_3x.png"].width == 32
    assert accepted_by_file["clean_3x.png"].is_native_1x is True

    rejected_files = {r.source_file for r in report.rejected}
    assert rejected_files == {"bad_nonsquare.png", "bad_blur.png"}

    # Verify manifest.jsonl is directly compatible with merge_corpora(..., filter_non_1x=True).
    manifest_lines = (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(manifest_lines) == 2
    merged_out = tmp_path / "merged.jsonl"
    merge_report = merge_corpora(
        [out / "manifest.jsonl"],
        output_manifest=merged_out,
        filter_non_1x=True,
    )
    assert merge_report.included_works >= 1
    assert merge_report.dropped_non_1x == 0
    assert (out / "report.json").is_file()
    assert (out / "summary.md").is_file()


def test_ingest_classic_medoid_jpeg_accepts_clean_and_rejects_blurry(tmp_path: Path) -> None:
    src = tmp_path / "pc98"
    out = tmp_path / "out"
    src.mkdir()

    sprite = _make_structured_sprite(40, 40)
    up2 = np.repeat(np.repeat(sprite, 2, axis=0), 2, axis=1)
    Image.fromarray(up2, mode="RGB").save(
        src / "good_2x.jpg", format="JPEG", quality=92, subsampling=0
    )

    # Heavily blurred & low-quality JPEG should fail strict validation / MAE gate.
    bad = Image.fromarray(up2, mode="RGB").filter(ImageFilter.GaussianBlur(radius=3.0))
    bad.save(src / "bad_blurry.jpg", format="JPEG", quality=15)

    report = ingest_inbox_folder(
        src,
        out,
        work_prefix="lostparadise",
        jpeg_mode="classic_medoid",
        jpeg_colors=16,
    )

    assert report.total_files == 2
    assert report.accepted_count == 1
    assert report.rejected_count == 1

    good = report.accepted[0]
    assert good.source_file == "good_2x.jpg"
    assert good.cell_size == 2
    assert good.width == 40
    assert good.height == 40
    assert good.inspect_verdict == "accepted"
    assert good.inspect_score == 100
    assert good.pixel_perfect is True
    assert good.is_native_1x is True
    assert good.mae is not None and good.mae < 5.0
    assert (out / good.output_path).is_file()

    bad_rec = report.rejected[0]
    assert bad_rec.source_file == "bad_blurry.jpg"
    assert bad_rec.accepted is False

    # Verify jpeg_mode='off' rejects all JPEGs.
    out_off = tmp_path / "out_off"
    report_off = ingest_inbox_folder(src, out_off, jpeg_mode="off")
    assert report_off.accepted_count == 0
    assert report_off.rejected_count == 2
    loaded = json.loads((out_off / "report.json").read_text(encoding="utf-8"))
    assert loaded["rejected_count"] == 2
