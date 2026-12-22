import json
import os
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from pixelarter.ingest.models import Verdict
from pixelarter.ingest.pipeline import inspect_image, process_ingest
from pixelarter.palette.registry import DB16


def _hex_to_rgba(hex_str: str) -> list[int]:
    h = hex_str.lstrip("#")
    return [int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255]


def _make_clean_pixelart() -> np.ndarray:
    data = np.zeros((16, 16, 4), dtype=np.uint8)
    data[:, :, 3] = 255
    data[0:8, 0:8, 0] = 255
    data[8:16, 8:16, 2] = 255
    data[2, 10, 1] = 255
    data[10, 2, 1] = 255
    return data


def _make_upscaled_pixelart() -> np.ndarray:
    data = np.zeros((4, 4, 4), dtype=np.uint8)
    data[:, :, 3] = 255
    data[0:2, 0:2] = [255, 0, 0, 255]
    data[0:2, 2:4] = [0, 255, 0, 255]
    data[2:4, 0:2] = [0, 0, 255, 255]
    data[2:4, 2:4] = [255, 255, 0, 255]
    return data


def _make_upscaled_8x() -> np.ndarray:
    base = np.zeros((4, 4, 4), dtype=np.uint8)
    base[:, :, 3] = 255
    base[0:2, 0:2] = [255, 0, 0, 255]
    base[0:2, 2:4] = [0, 255, 0, 255]
    base[2:4, 0:2] = [0, 0, 255, 255]
    base[2:4, 2:4] = [255, 255, 0, 255]
    base[1, 2] = [255, 255, 255, 255]
    return np.repeat(np.repeat(base, 8, axis=0), 8, axis=1)


def _make_checkerboard_4x() -> np.ndarray:
    base = np.zeros((4, 4, 4), dtype=np.uint8)
    base[:, :, 3] = 255
    for y in range(4):
        for x in range(4):
            base[y, x] = [255, 0, 0, 255] if (x + y) % 2 == 0 else [0, 0, 255, 255]
    return np.repeat(np.repeat(base, 4, axis=0), 4, axis=1)


def _make_shifted_grid() -> np.ndarray:
    return _make_checkerboard_4x()[1:, 1:].copy()


def _make_mixels() -> np.ndarray:
    base = np.zeros((8, 8, 4), dtype=np.uint8)
    base[:, :, 3] = 255
    for y in range(8):
        for x in range(8):
            base[y, x] = [220, 40, 40, 255] if (x + y) % 2 == 0 else [40, 40, 220, 255]
    data = np.repeat(np.repeat(base, 4, axis=0), 4, axis=1)
    data[5, 5] = [255, 255, 0, 255]
    data[6, 5] = [255, 255, 0, 255]
    return data


def _make_rgb_aa() -> np.ndarray:
    data = np.full((24, 24, 4), [20, 20, 20, 255], dtype=np.uint8)
    data[6:18, 6:18] = [220, 220, 220, 255]
    mid = [120, 120, 120, 255]
    data[5, 6:18] = mid
    data[18, 6:18] = mid
    data[6:18, 5] = mid
    data[6:18, 18] = mid
    return data


def _make_dirty_alpha() -> np.ndarray:
    data = np.zeros((16, 16, 4), dtype=np.uint8)
    data[2:14, 2:14] = [255, 0, 0, 255]
    data[2, 2:14, 3] = 128
    return data


def _make_orphan_noise() -> np.ndarray:
    data = np.full((16, 16, 4), [30, 30, 30, 255], dtype=np.uint8)
    data[0:8, 0:8] = [200, 50, 50, 255]
    coords = [(1, 10), (3, 12), (5, 14), (10, 1), (12, 3), (14, 5)]
    for idx, (y, x) in enumerate(coords):
        data[y, x] = [10 + idx * 35, 200 - idx * 20, 50 + idx * 30, 255]
    return data


def _make_db16_clean() -> np.ndarray:
    c0, c1, c2 = _hex_to_rgba(DB16[0]), _hex_to_rgba(DB16[6]), _hex_to_rgba(DB16[11])
    data = np.full((16, 16, 4), c0, dtype=np.uint8)
    data[0:8, 0:8] = c1
    data[2, 10] = c2
    data[10, 2] = c2
    return data


def _make_transparent_border() -> np.ndarray:
    data = np.zeros((6, 6, 4), dtype=np.uint8)
    data[1:5, 1:5, :] = [255, 0, 0, 255]
    return data


def _make_noisy_rejected() -> np.ndarray:
    np.random.seed(42)
    data = np.random.randint(0, 256, (10, 10, 4), dtype=np.uint8)
    data[:, :, 3] = 255
    return data


_IMAGE_BUILDERS = {
    "clean_pixelart": _make_clean_pixelart,
    "upscaled_pixelart": _make_upscaled_pixelart,
    "upscaled_8x": _make_upscaled_8x,
    "shifted_grid": _make_shifted_grid,
    "mixels": _make_mixels,
    "rgb_aa": _make_rgb_aa,
    "dirty_alpha": _make_dirty_alpha,
    "orphan_noise": _make_orphan_noise,
    "db16_clean": _make_db16_clean,
    "transparent_border": _make_transparent_border,
    "noisy_rejected": _make_noisy_rejected,
}


def create_test_image(filepath, mode="clean_pixelart"):
    if mode not in _IMAGE_BUILDERS:
        raise ValueError(f"Unknown mode: {mode}")
    data = _IMAGE_BUILDERS[mode]()
    Image.fromarray(data, "RGBA").save(filepath)
    return data


def test_inspect_clean_pixelart(tmpdir):
    p = os.path.join(tmpdir, "clean.png")
    data = create_test_image(p, "clean_pixelart")

    res = inspect_image(data)
    assert res.verdict == Verdict.ACCEPTED
    assert res.score == 100
    assert res.pixel_perfect is True
    assert res.has_mixels is False
    assert res.has_rgb_antialiasing is False
    assert res.grid_phase_offset is None
    assert len(res.suggested_normalizations) == 0


def test_inspect_upscaled_pixelart(tmpdir):
    p = os.path.join(tmpdir, "upscaled.png")
    data = create_test_image(p, "upscaled_pixelart")

    res = inspect_image(data)
    assert res.verdict == Verdict.ACCEPTED_WITH_NORMALIZATION
    assert res.suspected_integer_scale == 2
    assert "collapse_integer_upscale" in res.suggested_normalizations
    assert res.pixel_perfect is False


def test_inspect_upscaled_8x_and_allow_upscale(tmpdir):
    p = os.path.join(tmpdir, "upscaled_8x.png")
    data = create_test_image(p, "upscaled_8x")

    # Default max_scale=16 detects 8x
    res_strict = inspect_image(data, strict=True)
    assert res_strict.suspected_integer_scale == 8
    assert res_strict.pixel_perfect is False
    assert res_strict.verdict == Verdict.REJECTED

    # With allow_strict_upscale=True, strict 8x nearest-neighbor passes as pixel-perfect
    res_allowed = inspect_image(data, strict=True, allow_strict_upscale=True)
    assert res_allowed.suspected_integer_scale == 8
    assert res_allowed.pixel_perfect is True
    assert res_allowed.verdict == Verdict.ACCEPTED_WITH_NORMALIZATION


def test_inspect_shifted_grid_rejected(tmpdir):
    p = os.path.join(tmpdir, "shifted.png")
    data = create_test_image(p, "shifted_grid")

    res = inspect_image(data, strict=True)
    assert res.suspected_integer_scale == 4
    assert res.grid_phase_offset == (3, 3)
    assert res.pixel_perfect is False
    assert res.verdict == Verdict.REJECTED
    assert any("Shifted or cropped" in r for r in res.reasons)


@pytest.mark.parametrize("scale", [2, 4])
@pytest.mark.parametrize("make_image", [_make_rgb_aa, _make_orphan_noise, _make_mixels])
def test_allowed_upscale_preserves_artifact_diagnostics(make_image, scale):
    original = make_image()
    reference = inspect_image(original, strict=True)
    enlarged = original.repeat(scale, axis=0).repeat(scale, axis=1)
    result = inspect_image(enlarged, strict=True, allow_strict_upscale=True)

    assert result.suspected_integer_scale == scale
    assert result.verdict == reference.verdict == Verdict.REJECTED
    assert result.pixel_perfect is False
    assert result.reasons == reference.reasons
    assert result.score == reference.score
    assert (result.logical_height, result.logical_width) == original.shape[:2]
    assert (result.source_height, result.source_width) == enlarged.shape[:2]
    for key in ("rgb_antialiasing", "structure", "mixels"):
        assert result.metadata[key] == reference.metadata[key]


@pytest.mark.parametrize(
    ("top", "left", "phase"),
    [(2, 2, (2, 2)), (2, 0, (0, 2)), (0, 0, (0, 0))],
)
def test_cropped_grid_beats_smaller_aligned_scale(tmp_path, top, left, phase):
    cropped = _make_checkerboard_4x()[top:top + 14, left:left + 14]
    result = inspect_image(cropped, strict=True, allow_strict_upscale=True)

    assert result.verdict == Verdict.REJECTED
    assert result.pixel_perfect is False
    assert result.suspected_integer_scale == 4
    assert result.grid_phase_offset == phase
    assert any("Shifted or cropped" in reason for reason in result.reasons)
    assert "collapse_integer_upscale" not in result.suggested_normalizations

    path = tmp_path / "cropped.png"
    Image.fromarray(cropped).save(path)
    pixelart, report = process_ingest(str(path))
    assert pixelart is not None
    assert (pixelart.width, pixelart.height) == (14, 14)
    assert report.grid_phase_offset == phase
    assert "collapse_integer_upscale" not in report.applied_normalizations


def test_inspect_mixels_rejected(tmpdir):
    p = os.path.join(tmpdir, "mixels.png")
    data = create_test_image(p, "mixels")

    res = inspect_image(data)
    assert res.has_mixels is True
    assert res.pixel_perfect is False
    assert res.metadata["mixels"]["dominant_scale"] == 4
    assert any("mixels" in r.lower() for r in res.reasons)

    res_strict = inspect_image(data, strict=True)
    assert res_strict.verdict == Verdict.REJECTED


def test_inspect_rgb_antialiasing_rejected(tmpdir):
    p = os.path.join(tmpdir, "rgb_aa.png")
    data = create_test_image(p, "rgb_aa")

    res = inspect_image(data, strict=True)
    assert res.has_rgb_antialiasing is True
    assert res.pixel_perfect is False
    assert res.verdict == Verdict.REJECTED
    assert res.metadata["rgb_antialiasing"]["aa_pixel_count"] > 0
    assert any("RGB anti-aliasing" in r for r in res.reasons)


def test_inspect_dirty_alpha_strict_rejected(tmpdir):
    p = os.path.join(tmpdir, "dirty_alpha.png")
    data = create_test_image(p, "dirty_alpha")

    res = inspect_image(data, strict=True, binarize_alpha_flag=True)
    assert res.pixel_perfect is False
    assert res.verdict == Verdict.REJECTED


def test_inspect_orphan_noise_strict_rejected(tmpdir):
    p = os.path.join(tmpdir, "orphans.png")
    data = create_test_image(p, "orphan_noise")

    res = inspect_image(data, strict=True)
    assert res.metadata["structure"]["noise_orphan_count"] >= 6
    assert res.pixel_perfect is False
    assert res.verdict == Verdict.REJECTED


def test_inspect_palette_compliance(tmpdir):
    p_ok = os.path.join(tmpdir, "db16_clean.png")
    data_ok = create_test_image(p_ok, "db16_clean")
    res_ok = inspect_image(data_ok, strict=True, palette_id="pxa-16-v1")
    assert res_ok.palette_compliant is True
    assert res_ok.pixel_perfect is True
    assert res_ok.verdict == Verdict.ACCEPTED

    p_bad = os.path.join(tmpdir, "clean_non_db16.png")
    data_bad = create_test_image(p_bad, "clean_pixelart")
    res_bad = inspect_image(data_bad, strict=True, palette_id="pxa-16-v1")
    assert res_bad.palette_compliant is False
    assert res_bad.pixel_perfect is False
    assert res_bad.verdict == Verdict.REJECTED
    assert res_bad.metadata["palette"]["off_palette_colors"] > 0


def test_inspect_transparent_border(tmpdir):
    p = os.path.join(tmpdir, "border.png")
    data = create_test_image(p, "transparent_border")

    res = inspect_image(data)
    assert res.verdict == Verdict.ACCEPTED_WITH_NORMALIZATION
    assert "crop_transparent_border" in res.suggested_normalizations
    assert res.pixel_perfect is False


def test_inspect_noisy_rejected(tmpdir):
    p = os.path.join(tmpdir, "noisy.png")
    data = create_test_image(p, "noisy_rejected")

    res = inspect_image(data)
    assert res.verdict == Verdict.REJECTED
    assert res.score < 60
    assert res.unique_colors > 50
    assert res.pixel_perfect is False


def test_ingest_upscaled(tmpdir):
    p = os.path.join(tmpdir, "upscaled.png")
    create_test_image(p, "upscaled_pixelart")

    pixelart, res = process_ingest(p)

    assert pixelart is not None
    assert res.verdict == Verdict.ACCEPTED_WITH_NORMALIZATION
    assert "collapse_integer_upscale" in res.applied_normalizations
    assert pixelart.width == 2
    assert pixelart.height == 2


def test_ingest_rejects_noisy(tmpdir):
    p = os.path.join(tmpdir, "noisy.png")
    create_test_image(p, "noisy_rejected")

    pixelart, res = process_ingest(p)

    assert pixelart is None
    assert res.verdict == Verdict.REJECTED


def test_ingest_force_noisy(tmpdir):
    p = os.path.join(tmpdir, "noisy.png")
    create_test_image(p, "noisy_rejected")

    pixelart, res = process_ingest(p, force=True)

    assert pixelart is not None
    assert res.verdict == Verdict.REJECTED


def test_cli_check_perfect_and_strict_exit_codes(tmpdir):
    clean_path = os.path.join(tmpdir, "clean.png")
    rgb_aa_path = os.path.join(tmpdir, "rgb_aa.png")
    up8_path = os.path.join(tmpdir, "up8.png")
    create_test_image(clean_path, "clean_pixelart")
    create_test_image(rgb_aa_path, "rgb_aa")
    create_test_image(up8_path, "upscaled_8x")

    # Clean 1x sprite passes check-perfect (exit 0)
    r_ok = subprocess.run(
        [sys.executable, "-m", "pixelarter.cli", "check-perfect", clean_path, "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_ok.returncode == 0
    payload_ok = json.loads(r_ok.stdout)
    assert payload_ok["pixel_perfect"] is True
    assert payload_ok["verdict"] == "accepted"

    # RGB-AA fails check-perfect (exit 1)
    r_fail = subprocess.run(
        [sys.executable, "-m", "pixelarter.cli", "check-perfect", rgb_aa_path, "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_fail.returncode == 1
    payload_fail = json.loads(r_fail.stdout)
    assert payload_fail["pixel_perfect"] is False
    assert payload_fail["has_rgb_antialiasing"] is True

    # 8x strict upscale fails default check-perfect, passes with --allow-upscale
    r_up_fail = subprocess.run(
        [sys.executable, "-m", "pixelarter.cli", "inspect-png", up8_path, "--strict"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_up_fail.returncode == 1

    r_up_ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "pixelarter.cli",
            "check-perfect",
            up8_path,
            "--allow-upscale",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_up_ok.returncode == 0
    payload_up = json.loads(r_up_ok.stdout)
    assert payload_up["pixel_perfect"] is True
    assert payload_up["suspected_integer_scale"] == 8


def _make_clean_binary_compact_sprite_with_orphans_and_aa() -> np.ndarray:
    """Clean binary-transparent sprite (<=64 colors) with repeated-palette 1px details
    and 1px intermediate shading edges (LPC-like character hair/shading)."""
    data = np.zeros((32, 32, 4), dtype=np.uint8)
    dark = [20, 20, 40, 255]
    mid = [110, 110, 140, 255]
    light = [200, 200, 240, 255]
    accent = [220, 180, 60, 255]

    # Touch all 4 edges (no empty transparent border) while keeping transparent corners
    data[0:32, 6:26] = dark
    data[6:26, 0:32] = dark
    data[1:31, 7:25] = mid
    data[7:25, 1:31] = mid
    data[2:30, 8:24] = light
    data[8:24, 2:30] = light

    # Repeated-palette 1px orphan accents (each color repeats multiple times => noise_orphan_count == 0)
    for y in range(4, 28, 2):
        for x in range(10, 22, 2):
            data[y, x] = accent
    return data


def _make_binary_sprite_with_noise_orphans() -> np.ndarray:
    """Binary-transparent compact sprite with single-occurrence stray noise orphans."""
    data = np.zeros((24, 24, 4), dtype=np.uint8)
    data[4:20, 4:20] = [40, 40, 40, 255]
    data[4:12, 4:12] = [200, 60, 60, 255]
    # 10 unique single-occurrence colors placed as isolated 1px orphans
    coords = [
        (5, 13), (5, 15), (5, 17), (7, 13), (7, 15),
        (13, 5), (13, 7), (15, 5), (15, 7), (17, 9),
    ]
    for idx, (y, x) in enumerate(coords):
        data[y, x] = [15 + idx * 23, 230 - idx * 19, 30 + idx * 21, 255]
    return data


def _make_binary_sprite_large_palette_rgb_aa() -> np.ndarray:
    """Binary-transparent sprite with >64 unique colors and RGB anti-aliasing."""
    data = np.zeros((32, 32, 4), dtype=np.uint8)
    dark = [0, 0, 0, 255]
    light = [240, 240, 240, 255]
    mid = [120, 120, 120, 255]
    data[4:28, 4:28] = dark
    data[6:26, 6:26] = light
    data[5, 6:26] = mid
    data[26, 6:26] = mid
    data[6:26, 5] = mid
    data[6:26, 26] = mid
    # Add 70 distinct colors inside the sprite so num_unique > 64 (not compact palette)
    for idx in range(70):
        y = 8 + (idx // 10)
        x = 8 + (idx % 10)
        data[y, x] = [(idx * 17) % 250 + 1, (idx * 31) % 250 + 1, (idx * 47) % 250 + 1, 255]
    return data


def test_strict_allows_clean_binary_compact_sprite_with_repeated_orphans_and_aa():
    from pixelarter.ingest.analyzer import analyze_orphans, analyze_rgb_antialiasing

    data = _make_clean_binary_compact_sprite_with_orphans_and_aa()
    orphan_count, noise_orphan_count, orphan_ratio = analyze_orphans(data)
    raw_aa, _, _ = analyze_rgb_antialiasing(data)
    assert orphan_count >= 5 and noise_orphan_count == 0 and orphan_ratio > 0.05
    assert raw_aa is True

    res = inspect_image(data, strict=True)
    assert res.verdict == Verdict.ACCEPTED
    assert res.has_rgb_antialiasing is False
    assert not any("orphan" in r.lower() for r in res.reasons)
    assert not any("anti-aliasing" in r.lower() for r in res.reasons)


def test_strict_rejects_binary_sprite_with_single_occurrence_noise_orphans():
    data = _make_binary_sprite_with_noise_orphans()
    res = inspect_image(data, strict=True)
    assert res.verdict == Verdict.REJECTED
    assert any("orphan" in r.lower() for r in res.reasons)


def test_strict_rejects_binary_sprite_large_palette_rgb_aa():
    data = _make_binary_sprite_large_palette_rgb_aa()
    res = inspect_image(data, strict=True)
    assert res.verdict == Verdict.REJECTED
    assert res.has_rgb_antialiasing is True
    assert any("anti-aliasing" in r.lower() for r in res.reasons)
