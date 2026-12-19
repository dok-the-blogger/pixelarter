"""Tests for statistical native-1x grid auditing and corpus merge filtering."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pixelarter.data.corpus import load_manifest_paths, merge_corpora
from pixelarter.data.grid_audit import audit_corpus_paths, audit_native_1x_grid
from pixelarter.formats.pixelart import save_pixelart
from pixelarter.models.pixelart import PixelArtImage

PALETTE_6 = ["#080810", "#304060", "#7090B0", "#D0A060", "#E05030", "#F0F0E0"]


def _make_native_1x_art(height: int = 64, width: int = 64, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grid = np.zeros((height, width), dtype=np.int32)
    yy, xx = np.indices((height, width))
    # Smooth regions plus crisp 1px outlines, diagonals, and dithered highlights
    grid[(xx + yy) % 7 == 0] = 1
    grid[(xx * 2 + yy) % 11 == 0] = 2
    grid[((xx - width // 2) ** 2 + (yy - height // 2) ** 2) < (min(height, width) // 4) ** 2] = 3
    grid[((xx - width // 2) ** 2 + (yy - height // 2) ** 2) == (min(height, width) // 4) ** 2] = 4
    # Scatter 1px stars/highlights
    for _ in range(max(12, (height * width) // 128)):
        grid[int(rng.integers(0, height)), int(rng.integers(0, width))] = 5
    return grid


def _fractional_nn_upscale(src: np.ndarray, dst_h: int, dst_w: int) -> np.ndarray:
    src_h, src_w = src.shape
    ys = np.floor(np.arange(dst_h) * (src_h / dst_h)).astype(np.intp)
    xs = np.floor(np.arange(dst_w) * (src_w / dst_w)).astype(np.intp)
    return src[np.ix_(ys, xs)]


def _binary_icon() -> np.ndarray:
    grid = np.zeros((32, 32), dtype=np.int32)
    grid[6:26, 12:15] = 1
    grid[12:15, 6:26] = 1
    return grid


def _save_grid(
    path: Path, grid: np.ndarray, palette: list[str] = PALETTE_6, *, palette_id: str | None = None
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = PixelArtImage(
        width=int(grid.shape[1]),
        height=int(grid.shape[0]),
        palette_mode="builtin" if palette_id else "embedded",
        palette_id=palette_id,
        palette=None if palette_id else palette,
        transparent_index=None,
        indices=grid,
    )
    save_pixelart(img, str(path))
    return path


def test_audit_allows_native_1x_pixelart_and_binary_icons() -> None:
    native = _make_native_1x_art(64, 80, seed=11)
    res = audit_native_1x_grid(native, len(PALETTE_6))
    assert res.is_native_1x is True
    assert res.reasons == ()

    # Binary 2-color icon with thick 3px strokes must not be falsely flagged
    for palette_size in (2, 6):
        res_bin = audit_native_1x_grid(_binary_icon(), palette_size)
        assert res_bin.is_native_1x is True
        assert res_bin.reasons == ()
        assert res_bin.palette_size == palette_size


def test_low_color_art_with_transparency() -> None:
    icon = _binary_icon()
    icon[6:12, 12:15] = 2
    icon[15:26, 12:15] = 3
    result = audit_native_1x_grid(icon, palette_size=16, transparent_index=0)
    assert result.is_native_1x
    assert result.reasons == ()

    enlarged = icon.repeat(9, axis=0).repeat(9, axis=1)
    result = audit_native_1x_grid(enlarged, palette_size=16, transparent_index=0)
    assert "exact_9x_upscale" in result.reasons

    solid = np.zeros((36, 36), dtype=np.int32)
    assert audit_native_1x_grid(solid, palette_size=16).is_native_1x


def test_audit_rejects_fractional_nearest_neighbor_upscale() -> None:
    # 21x17 -> 80x64 gives alternating 3px and 4px cells (GCD == 1, like cavestory-nx__startup)
    src = _make_native_1x_art(17, 21, seed=19)
    upscaled = _fractional_nn_upscale(src, 64, 80)
    res = audit_native_1x_grid(upscaled, len(PALETTE_6))
    assert res.is_native_1x is False
    assert "non_integer_upscale" in res.reasons
    assert res.edge_2x2_ratio >= 0.90


def test_audit_rejects_exact_2x_integer_upscale() -> None:
    src = _make_native_1x_art(32, 32, seed=23)
    upscaled = np.repeat(np.repeat(src, 2, axis=0), 2, axis=1)
    res = audit_native_1x_grid(upscaled, len(PALETTE_6))
    assert res.is_native_1x is False
    assert "exact_2x_upscale" in res.reasons


@pytest.mark.parametrize("scale", [3, 9, 17])
def test_audit_recognizes_exact_integer_blocks_of_any_size(scale: int) -> None:
    source = np.indices((16, 19)).sum(axis=0) % 4
    result = audit_native_1x_grid(source.repeat(scale, 0).repeat(scale, 1), palette_size=4)
    assert not result.is_native_1x
    assert f"exact_{scale}x_upscale" in result.reasons
    assert "non_integer_upscale" not in result.reasons


def test_one_off_grid_pixel_breaks_exact_integer_blocks() -> None:
    source = np.indices((16, 16)).sum(axis=0) % 4
    grid = source.repeat(9, 0).repeat(9, 1)
    grid[1, 1] = 1
    result = audit_native_1x_grid(grid, palette_size=4)
    assert not any(reason.startswith("exact_") for reason in result.reasons)


def test_audit_rejects_scanline_doubled_1x2_even_with_1x_hud_overlay() -> None:
    # Mimics Sharp X68000 512x256 artwork line-doubled to 512x512 with a thin 1x HUD strip
    src = _make_native_1x_art(64, 128, seed=31)
    doubled = np.repeat(src, 2, axis=0)  # 128x128, 1x along X, 2x along Y
    # Overlay a small 1x text-like strip at bottom (breaks naive GCD == 1)
    doubled[120:125, 8:40:2] = 5
    doubled[121:124, 9:41:2] = 4

    res = audit_native_1x_grid(doubled, len(PALETTE_6))
    assert res.is_native_1x is False
    assert "scanline_doubled_y" in res.reasons
    assert res.row_phase_ratio <= 0.18


def test_merge_corpora_filter_non_1x_drops_bad_and_keeps_good(tmp_path: Path) -> None:
    src_dir = tmp_path / "corpus"
    good = _make_native_1x_art(64, 64, seed=41)
    bad_frac = _fractional_nn_upscale(_make_native_1x_art(17, 21, seed=42), 64, 80)
    bad_scan = np.repeat(_make_native_1x_art(64, 96, seed=43), 2, axis=0)

    _save_grid(src_dir / "good_1x.pixelart", good)
    _save_grid(src_dir / "bad_frac.pixelart", bad_frac)
    _save_grid(src_dir / "bad_scan.pixelart", bad_scan)

    out_manifest = tmp_path / "merged" / "clean1x.jsonl"
    report = merge_corpora(
        include_paths=[src_dir],
        output_manifest=out_manifest,
        filter_non_1x=True,
    )
    assert report.filter_non_1x is True
    assert report.included_works == 1
    assert report.dropped_non_1x == 2
    assert {w["work_id"] for w in report.dropped_non_1x_works} == {"bad_frac", "bad_scan"}
    assert [p.name for p in load_manifest_paths(out_manifest)] == ["good_1x.pixelart"]


def test_cli_corpus_audit_strict_exit_codes_and_json(tmp_path: Path) -> None:
    good_dir = tmp_path / "good"
    bad_dir = tmp_path / "bad"
    _save_grid(good_dir / "clean.pixelart", _make_native_1x_art(64, 64, seed=51))
    _save_grid(
        bad_dir / "upscaled.pixelart",
        _fractional_nn_upscale(_make_native_1x_art(17, 21, seed=52), 64, 80),
    )

    ok_proc = subprocess.run(
        [sys.executable, "-m", "pixelarter.cli", "corpus", "audit", str(good_dir), "--strict", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    ok_payload = json.loads(ok_proc.stdout)
    assert ok_payload["scanned"] == 1
    assert ok_payload["flagged_count"] == 0

    fail_proc = subprocess.run(
        [sys.executable, "-m", "pixelarter.cli", "corpus", "audit", str(good_dir), str(bad_dir), "--strict", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail_proc.returncode == 1
    fail_payload = json.loads(fail_proc.stdout)
    assert fail_payload["scanned"] == 2
    assert fail_payload["flagged_count"] == 1
    assert fail_payload["flagged"][0]["work_id"] == "upscaled"

    # Also verify audit_corpus_paths directly
    direct = audit_corpus_paths([good_dir, bad_dir])
    assert direct["flagged_count"] == 1


def test_corpus_filter_keeps_builtin_icon_and_drops_9x_upscale(tmp_path: Path) -> None:
    icon = _save_grid(tmp_path / "icon.pixelart", _binary_icon(), palette_id="pxa-16-v1")
    source = np.indices((16, 16)).sum(axis=0) % 4
    enlarged = _save_grid(tmp_path / "enlarged.pixelart", source.repeat(9, 0).repeat(9, 1))
    audit = audit_corpus_paths([icon, enlarged])
    assert [work["work_id"] for work in audit["flagged"]] == ["enlarged"]

    manifest = tmp_path / "clean.jsonl"
    report = merge_corpora(include_paths=[icon, enlarged], output_manifest=manifest, filter_non_1x=True)
    assert load_manifest_paths(manifest) == [icon]
    assert [work["work_id"] for work in report.dropped_non_1x_works] == ["enlarged"]
