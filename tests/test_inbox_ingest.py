"""Tests for batch inbox_v4 sprite ingestion and strict validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from pixelarter.data.corpus import merge_corpora
from pixelarter.data.inbox_ingest import (
    _is_clean_manual_aa,
    _jpeg_color_candidates,
    _resolve_max_aa_mae,
    ingest_inbox_folder,
)
from pixelarter.ingest.models import PngInspectionResult, Verdict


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
    sprite_alt = sprite.copy()
    sprite_alt[2:6, 2:6] = [245, 245, 250]
    up3 = np.repeat(np.repeat(sprite_alt, 3, axis=0), 3, axis=1)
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


def test_ingest_accepts_clean_pc98_dithering_and_phase_shifted_and_high_scale(
    tmp_path: Path,
) -> None:
    src = tmp_path / "mixed"
    out = tmp_path / "out"
    src.mkdir()

    # 1. Clean 1x1 checkerboard dithering (~9% isolated 1px pixels, zero single-occurrence noise).
    dither_sprite = _make_structured_sprite(40, 40)
    for y in range(18, 28):
        for x in range(18, 34):
            if (x + y) % 2 == 0:
                dither_sprite[y, x] = [245, 245, 250]
            else:
                dither_sprite[y, x] = [70, 130, 220]
    up2_dither = np.repeat(np.repeat(dither_sprite, 2, axis=0), 2, axis=1)
    Image.fromarray(up2_dither, mode="RGB").save(
        src / "pc98_dither.jpg", format="JPEG", quality=94, subsampling=0
    )

    # 2. Phase-shifted 2x JPEG (1px cropped from left and top).
    base_sprite = _make_structured_sprite(40, 40)
    up2_shifted = np.repeat(np.repeat(base_sprite, 2, axis=0), 2, axis=1)[1:, 1:]
    Image.fromarray(up2_shifted, mode="RGB").save(
        src / "shifted_2x.jpg", format="JPEG", quality=94, subsampling=0
    )

    # 3. 5x upscaled JPEG (outside old 2/3/4 range).
    up5 = np.repeat(np.repeat(base_sprite, 5, axis=0), 5, axis=1)
    Image.fromarray(up5, mode="RGB").save(
        src / "scale_5x.jpg", format="JPEG", quality=94, subsampling=0
    )

    report = ingest_inbox_folder(
        src,
        out,
        work_prefix="mixed",
        jpeg_mode="classic_medoid",
        jpeg_colors=24,
    )

    assert report.accepted_count == 3, [(r.source_file, r.reasons) for r in report.rejected]
    by_name = {r.source_file: r for r in report.accepted}
    assert by_name["pc98_dither.jpg"].dithering_relaxed is True
    assert by_name["pc98_dither.jpg"].iso_1px_ratio is not None
    assert by_name["pc98_dither.jpg"].iso_1px_ratio > 0.05
    assert by_name["shifted_2x.jpg"].cell_size == 2
    assert by_name["shifted_2x.jpg"].phase_offset == (1, 1)
    assert by_name["scale_5x.jpg"].cell_size == 5
    assert by_name["scale_5x.jpg"].width == 40
    assert by_name["scale_5x.jpg"].height == 40


def test_jpeg_color_candidates_ladder() -> None:
    assert _jpeg_color_candidates(16) == [16]
    assert _jpeg_color_candidates(24) == [16, 20, 24]
    assert _jpeg_color_candidates(64) == [16, 20, 24, 32, 48, 64]


def _make_manual_aa_sprite(width: int = 40, height: int = 40) -> np.ndarray:
    """Build a crisp 1x sprite with deliberate 1px manual RGB anti-aliasing on a diagonal."""
    bg = np.array([20, 24, 36], dtype=np.uint8)
    fg = np.array([220, 224, 236], dtype=np.uint8)
    mid = np.array([120, 124, 136], dtype=np.uint8)
    accent = np.array([220, 60, 70], dtype=np.uint8)
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = bg
    for y in range(4, height - 4):
        for x in range(4, width - 4):
            if x > y:
                img[y, x] = fg
            elif x == y:
                img[y, x] = mid
    # Add crisp 1px structural detail so native 1x grid audit passes.
    img[6:14, 26:34] = accent
    img[7, 27] = bg
    img[9, 29] = bg
    img[11, 31] = bg
    return img


def test_resolve_max_aa_mae_and_clean_manual_aa_gates() -> None:
    assert _resolve_max_aa_mae(jpeg_colors=16, max_jpeg_mae=6.0, max_aa_mae=None) == 4.5
    assert _resolve_max_aa_mae(jpeg_colors=24, max_jpeg_mae=6.0, max_aa_mae=None) == 4.5
    assert _resolve_max_aa_mae(jpeg_colors=64, max_jpeg_mae=6.0, max_aa_mae=None) == 2.5
    assert _resolve_max_aa_mae(jpeg_colors=24, max_jpeg_mae=2.0, max_aa_mae=None) == 2.0
    assert _resolve_max_aa_mae(jpeg_colors=64, max_jpeg_mae=6.0, max_aa_mae=3.2) == 3.2

    clean_res = PngInspectionResult(
        verdict=Verdict.REJECTED,
        score=75,
        pixel_perfect=False,
        has_rgb_antialiasing=True,
        warnings=[],
        reasons=[
            "Opaque-background RGB anti-aliasing / soft edges detected (18 px, ratio=0.14).",
            "High ratio of isolated 1px orphan pixels (40 px, ratio=0.08, single-occurrence=0).",
        ],
        metadata={"structure": {"noise_orphan_count": 0, "orphan_ratio": 0.08}},
    )
    # ALLOW: all rev 3 gates pass.
    assert _is_clean_manual_aa(
        clean_res,
        palette_size=24,
        mae=2.4,
        max_aa_mae=2.5,
        outlier_pct=0.04,
        max_aa_outlier_pct=0.1,
        is_native_1x=True,
    )
    # DENY: MAE exceeds ceiling.
    assert not _is_clean_manual_aa(
        clean_res,
        palette_size=24,
        mae=2.51,
        max_aa_mae=2.5,
        outlier_pct=0.04,
        max_aa_outlier_pct=0.1,
        is_native_1x=True,
    )
    # DENY: outliers exceed 0.1%.
    assert not _is_clean_manual_aa(
        clean_res,
        palette_size=24,
        mae=1.2,
        max_aa_mae=2.5,
        outlier_pct=0.11,
        max_aa_outlier_pct=0.1,
        is_native_1x=True,
    )
    # DENY: non-zero single-occurrence noise orphans.
    noisy_res = PngInspectionResult(
        verdict=Verdict.REJECTED,
        score=75,
        pixel_perfect=False,
        has_rgb_antialiasing=True,
        warnings=[],
        reasons=["Opaque-background RGB anti-aliasing / soft edges detected (18 px, ratio=0.14)."],
        metadata={"structure": {"noise_orphan_count": 1, "orphan_ratio": 0.01}},
    )
    assert not _is_clean_manual_aa(
        noisy_res,
        palette_size=24,
        mae=1.2,
        max_aa_mae=2.5,
        outlier_pct=0.0,
        max_aa_outlier_pct=0.1,
        is_native_1x=True,
    )
    # DENY: extra warning or failed 1x grid audit.
    warn_res = PngInspectionResult(
        verdict=Verdict.REJECTED,
        score=75,
        pixel_perfect=False,
        has_rgb_antialiasing=True,
        warnings=["Unexpected warning"],
        reasons=["Opaque-background RGB anti-aliasing / soft edges detected (18 px, ratio=0.14)."],
        metadata={"structure": {"noise_orphan_count": 0, "orphan_ratio": 0.0}},
    )
    assert not _is_clean_manual_aa(
        warn_res,
        palette_size=24,
        mae=1.0,
        max_aa_mae=2.5,
        outlier_pct=0.0,
        max_aa_outlier_pct=0.1,
        is_native_1x=True,
    )
    assert not _is_clean_manual_aa(
        clean_res,
        palette_size=24,
        mae=1.0,
        max_aa_mae=2.5,
        outlier_pct=0.0,
        max_aa_outlier_pct=0.1,
        is_native_1x=False,
    )


def test_ingest_manual_aa_jpeg_allow_and_deny(tmp_path: Path) -> None:
    src = tmp_path / "aa_src"
    src.mkdir()
    sprite = _make_manual_aa_sprite(40, 40)
    up2 = np.repeat(np.repeat(sprite, 2, axis=0), 2, axis=1)
    Image.fromarray(up2, mode="RGB").save(
        src / "manual_aa_2x.jpg", format="JPEG", quality=95, subsampling=0
    )

    # ALLOW: default rev 3 mode accepts clean manual 1px AA.
    out_allow = tmp_path / "out_allow"
    report_allow = ingest_inbox_folder(
        src,
        out_allow,
        work_prefix="deceiver",
        jpeg_mode="classic_medoid",
        jpeg_cell_size=2,
        jpeg_colors=4,
    )
    assert report_allow.accepted_count == 1, [(r.source_file, r.reasons) for r in report_allow.rejected]
    rec = report_allow.accepted[0]
    assert rec.aa_relaxed is True
    assert rec.is_native_1x is True
    assert rec.mae is not None and rec.mae <= 2.5
    assert rec.outlier_pct is not None and rec.outlier_pct <= 0.1
    manifest_row = json.loads((out_allow / "manifest.jsonl").read_text(encoding="utf-8").strip())
    assert manifest_row["aa_relaxed"] is True

    # DENY: allow_manual_aa=False rejects the same manual-AA sprite and flags aa_only_candidate.
    out_deny = tmp_path / "out_deny"
    report_deny = ingest_inbox_folder(
        src,
        out_deny,
        work_prefix="deceiver",
        jpeg_mode="classic_medoid",
        jpeg_cell_size=2,
        jpeg_colors=4,
        allow_manual_aa=False,
    )
    assert report_deny.accepted_count == 0
    assert report_deny.rejected_count == 1
    assert report_deny.rejected[0].aa_only_candidate is True


def test_ingest_lossless_manual_aa_png_and_gif_allow_and_deny(tmp_path: Path) -> None:
    src = tmp_path / "lossless_aa"
    src.mkdir()
    sprite = _make_manual_aa_sprite(40, 40)
    Image.fromarray(sprite, mode="RGB").save(src / "manual_aa.png")

    gif_sprite = sprite.copy()
    gif_sprite[6:10, 6:10] = [220, 60, 70]
    Image.fromarray(gif_sprite, mode="RGB").convert("P", palette=Image.Palette.ADAPTIVE, colors=16).save(
        src / "33.gif", format="GIF"
    )

    # ALLOW: default rev 4 mode accepts clean manual 1px AA on lossless PNG and GIF.
    out_allow = tmp_path / "out_allow"
    report_allow = ingest_inbox_folder(src, out_allow, work_prefix="various")
    assert report_allow.accepted_count == 2, [(r.source_file, r.reasons) for r in report_allow.rejected]
    by_name = {r.source_file: r for r in report_allow.accepted}
    assert by_name["manual_aa.png"].aa_relaxed is True
    assert by_name["33.gif"].aa_relaxed is True
    assert by_name["33.gif"].is_native_1x is True

    # DENY: allow_manual_aa=False rejects lossless manual-AA PNG and GIF.
    out_deny = tmp_path / "out_deny"
    report_deny = ingest_inbox_folder(src, out_deny, work_prefix="various", allow_manual_aa=False)
    assert report_deny.accepted_count == 0
    assert report_deny.rejected_count == 2


def test_ingest_stem_collision_and_exact_content_dedup(tmp_path: Path) -> None:
    # Case 1: Same stem (36.png + 36.jpg) with distinct content -> both kept with _png / _jpg suffixes,
    # plus exact duplicate PNGs (1.png + 2.png) -> only first kept.
    src_distinct = tmp_path / "distinct"
    src_distinct.mkdir()
    sprite_a = _make_structured_sprite(32, 32)
    Image.fromarray(sprite_a, mode="RGB").save(src_distinct / "1.png")
    Image.fromarray(sprite_a, mode="RGB").save(src_distinct / "2.png")

    sprite_b = sprite_a.copy()
    sprite_b[20:26, 20:26] = [245, 245, 250]
    Image.fromarray(sprite_b, mode="RGB").save(src_distinct / "36.png")

    sprite_c = np.rot90(sprite_a).copy()
    up2_c = np.repeat(np.repeat(sprite_c, 2, axis=0), 2, axis=1)
    Image.fromarray(up2_c, mode="RGB").save(
        src_distinct / "36.jpg", format="JPEG", quality=95, subsampling=0
    )

    out_distinct = tmp_path / "out_distinct"
    rep = ingest_inbox_folder(
        src_distinct,
        out_distinct,
        work_prefix="various",
        jpeg_mode="classic_medoid",
        jpeg_cell_size=2,
        jpeg_colors=16,
    )
    assert rep.accepted_count == 3, [(r.source_file, r.reasons) for r in rep.rejected]
    assert rep.rejected_count == 1
    accepted_ids = {r.source_file: r.work_id for r in rep.accepted}
    assert accepted_ids["1.png"] == "various_1"
    assert accepted_ids["36.png"] == "various_36_png"
    assert accepted_ids["36.jpg"] == "various_36_jpg"
    assert rep.rejected[0].source_file == "2.png"
    assert any("Duplicate pixel content" in reason for reason in rep.rejected[0].reasons)

    # Case 2: Same stem (36.png + 36.jpg) with identical 1x pixel content -> lossless wins, JPEG rejected.
    src_dup = tmp_path / "dup_stem"
    src_dup.mkdir()
    Image.fromarray(sprite_a, mode="RGB").save(src_dup / "36.png")
    up2_a = np.repeat(np.repeat(sprite_a, 2, axis=0), 2, axis=1)
    Image.fromarray(up2_a, mode="RGB").save(
        src_dup / "36.jpg", format="JPEG", quality=95, subsampling=0
    )
    out_dup = tmp_path / "out_dup"
    rep_dup = ingest_inbox_folder(
        src_dup,
        out_dup,
        work_prefix="various",
        jpeg_mode="classic_medoid",
        jpeg_cell_size=2,
        jpeg_colors=16,
    )
    assert rep_dup.accepted_count == 1
    assert rep_dup.accepted[0].source_file == "36.png"
    assert rep_dup.accepted[0].work_id == "various_36_png"
    assert rep_dup.rejected_count == 1
    assert rep_dup.rejected[0].source_file == "36.jpg"


def test_ingest_rev5_scale32_lossless_scale12_jpeg_and_benign_warnings(tmp_path: Path) -> None:
    """Verify rev 5 ALLOW/DENY gates: 32x lossless, 12x JPEG, rare colors & transparent border."""
    src = tmp_path / "rev5_src"
    src.mkdir()

    # 1. ALLOW: 32x lossless upscale (16x16 -> 512x512) collapses to 16x16 under default max_scale=16.
    small = _make_structured_sprite(32, 32)[:16, :16].copy()
    small[1, 1:15] = [245, 245, 250]
    small[14, 1:15] = [220, 60, 70]
    up32 = np.repeat(np.repeat(small, 32, axis=0), 32, axis=1)
    Image.fromarray(up32, mode="RGB").save(src / "22.png")

    # 2. ALLOW: 12x JPEG upscale (32x32 -> 384x384) collapses to 32x32.
    base = _make_structured_sprite(32, 32)
    up12 = np.repeat(np.repeat(np.rot90(base).copy(), 12, axis=0), 12, axis=1)
    Image.fromarray(up12, mode="RGB").save(
        src / "35.jpg", format="JPEG", quality=96, subsampling=0
    )

    # 3. ALLOW: Clean RGBA sprite with a 1px transparent border (Transparent border detected, score=100).
    rgba = np.zeros((32, 32, 4), dtype=np.uint8)
    rgba[:, :, :3] = base
    rgba[:, :, 3] = 255
    rgba[0, :, :] = 0
    rgba[-1, :, :] = 0
    rgba[:, 0, :] = 0
    rgba[:, -1, :] = 0
    Image.fromarray(rgba, mode="RGBA").save(src / "21.png")

    # 4. ALLOW: Clean sprite with >10% rare accent colors (2px accent bars, zero single-occurrence noise).
    rare_sprite = _make_structured_sprite(40, 40)
    for idx in range(12):
        r0 = 3 + (idx // 4) * 3
        c0 = 3 + (idx % 4) * 3
        rare_sprite[r0, c0 : c0 + 2] = [100 + idx * 10, 40 + idx * 12, 200 - idx * 8]
    Image.fromarray(rare_sprite, mode="RGB").save(src / "10.png")

    # 5. DENY: Stray single-occurrence noise pixels (>2% ratio, like 31.png) must still be rejected.
    noisy = rare_sprite.copy()
    for idx in range(40):
        noisy[16 + (idx // 8) * 3, 3 + (idx % 8) * 4] = [
            (11 + idx * 17) % 255,
            (240 - idx * 13) % 255,
            (37 + idx * 19) % 255,
        ]
    Image.fromarray(noisy, mode="RGB").save(src / "31_noisy.png")

    out = tmp_path / "out_rev5"
    rep = ingest_inbox_folder(
        src,
        out,
        work_prefix="various",
        jpeg_mode="classic_medoid",
        jpeg_colors=16,
        max_scale=16,
    )

    accepted = {r.source_file: r for r in rep.accepted}
    rejected = {r.source_file: r for r in rep.rejected}

    assert set(accepted.keys()) == {"22.png", "35.jpg", "21.png", "10.png"}, (
        f"Unexpected accepted={list(accepted)}, rejected={[(k, v.reasons, v.warnings) for k, v in rejected.items()]}"
    )
    assert accepted["22.png"].cell_size == 32
    assert accepted["22.png"].width == 16
    assert accepted["35.jpg"].cell_size == 12
    assert accepted["35.jpg"].width == 32
    assert accepted["21.png"].is_native_1x is True
    assert accepted["10.png"].is_native_1x is True
    assert "31_noisy.png" in rejected
