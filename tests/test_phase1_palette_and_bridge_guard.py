"""Phase 1 tests: chromatic-coverage OKLab palette and opt-in input-evidence bridge guard."""

from __future__ import annotations

import numpy as np

from pixelarter.lab.cache import RawPredKey
from pixelarter.lab.registry import ModelEntry
from pixelarter.lab.selector_probe import _parse_hysteresis_grid
from pixelarter.lab.server import fit_wild_palette
from pixelarter.models.selective_refiner import filter_unbacked_bridges
from pixelarter.palette.oklab import oklab_to_srgb_u8, srgb_to_oklab


def test_oklab_roundtrip_accuracy() -> None:
    grid = np.mgrid[0:256:51, 0:256:51, 0:256:51].reshape(3, -1).T.astype(np.uint8)
    reconstructed = oklab_to_srgb_u8(srgb_to_oklab(grid))
    max_err = int(np.abs(reconstructed.astype(np.int32) - grid.astype(np.int32)).max())
    assert max_err <= 1


def test_oklab_palette_preserves_neutral_gray_and_minority_emerald_under_dominant_bg() -> None:
    rng = np.random.default_rng(123)
    h, w = 64, 64
    canvas = np.zeros((h, w, 3), dtype=np.uint8)

    # 85% dominant blue sky + warm fire/skin gradients
    canvas[:36, :, 0] = rng.integers(38, 76, size=(36, w), dtype=np.uint8)
    canvas[:36, :, 1] = rng.integers(52, 92, size=(36, w), dtype=np.uint8)
    canvas[:36, :, 2] = rng.integers(88, 138, size=(36, w), dtype=np.uint8)

    canvas[36:, :, 0] = rng.integers(190, 245, size=(h - 36, w), dtype=np.uint8)
    canvas[36:, :, 1] = rng.integers(115, 165, size=(h - 36, w), dtype=np.uint8)
    canvas[36:, :, 2] = rng.integers(55, 135, size=(h - 36, w), dtype=np.uint8)

    # Small ash-gray hair patch (~2.5%) + 2x2 neutral gray star + small emerald patch (~2.5%)
    canvas[10:20, 26:36] = np.array([154, 152, 148], dtype=np.uint8)
    canvas[4:6, 4:6] = np.array([150, 150, 150], dtype=np.uint8)
    canvas[44:54, 4:14] = np.array([50, 108, 84], dtype=np.uint8)

    pal = np.asarray(fit_wild_palette(canvas, canvas, limit=24), dtype=np.float32)

    # Neutral ash-gray must map to a neutral gray slot, not warm peach/skin
    star = np.array([150.0, 150.0, 150.0], dtype=np.float32)
    nearest_gray = pal[int(np.argmin(np.linalg.norm(pal - star, axis=1)))]
    assert float(np.linalg.norm(nearest_gray - star)) < 18.0
    assert float(nearest_gray.max() - nearest_gray.min()) <= 18.0

    # Emerald green must map to a green slot (G > R and G > B), not blue sky
    emerald = np.array([50.0, 108.0, 84.0], dtype=np.float32)
    nearest_emerald = pal[int(np.argmin(np.linalg.norm(pal - emerald, axis=1)))]
    assert float(np.linalg.norm(nearest_emerald - emerald)) < 25.0
    assert nearest_emerald[1] > nearest_emerald[0] and nearest_emerald[1] > nearest_emerald[2]


def _make_eyebrow_scene() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact 2-eyebrow geometry separated by a 3px clean skin gap."""
    skin = np.array([208, 152, 130], dtype=np.uint8)
    brow = np.array([28, 20, 20], dtype=np.uint8)
    f_raw = np.broadcast_to(skin, (16, 20, 3)).copy()
    # Left eyebrow (x=3..7), 3px clean skin gap (x=8..10), right eyebrow (x=11..15)
    f_raw[8, 3:8] = brow
    f_raw[8, 11:16] = brow

    proposed = f_raw.copy()
    proposed[8, 8:11] = brow

    active = np.zeros((16, 20), dtype=bool)
    active[8, 8:11] = True
    src = f_raw.copy()
    return active, f_raw, proposed, src


def test_bridge_guard_denies_unbacked_unibrow_bridge() -> None:
    active, f_raw, proposed, src = _make_eyebrow_scene()
    # Completely clean uniform skin in source_rgb -> must suppress the 3px bridge
    out = filter_unbacked_bridges(active, f_raw, proposed, src, min_evidence_delta=10.0)
    assert int(out.sum()) == 0


def test_bridge_guard_allows_bridge_with_source_blur_evidence() -> None:
    active, f_raw, proposed, src = _make_eyebrow_scene()
    # Real blur/JPEG darkening on the middle gap pixel in source_rgb (~29 RGB units toward brow)
    src[8, 9] = np.array([185, 134, 115], dtype=np.uint8)
    out = filter_unbacked_bridges(active, f_raw, proposed, src, min_evidence_delta=10.0)
    assert np.array_equal(out, active)


def test_bridge_guard_allows_single_pixel_gap_and_non_bridge_edits() -> None:
    skin = np.array([208, 152, 130], dtype=np.uint8)
    brow = np.array([28, 20, 20], dtype=np.uint8)

    # 1px gap between two strokes -> always allowed (len < 2)
    f_raw = np.broadcast_to(skin, (12, 12, 3)).copy()
    f_raw[6, 2:5] = brow
    f_raw[6, 6:9] = brow
    proposed = f_raw.copy()
    proposed[6, 5] = brow
    active_1px = np.zeros((12, 12), dtype=bool)
    active_1px[6, 5] = True
    out_1px = filter_unbacked_bridges(active_1px, f_raw, proposed, f_raw, min_evidence_delta=10.0)
    assert np.array_equal(out_1px, active_1px)

    # 3px edit touching only one endpoint cluster -> not a bridge, allowed
    f_raw2 = np.broadcast_to(skin, (12, 12, 3)).copy()
    f_raw2[6, 2:5] = brow
    proposed2 = f_raw2.copy()
    proposed2[6, 5:8] = brow
    active_one_sided = np.zeros((12, 12), dtype=bool)
    active_one_sided[6, 5:8] = True
    out_one_sided = filter_unbacked_bridges(
        active_one_sided, f_raw2, proposed2, f_raw2, min_evidence_delta=10.0
    )
    assert np.array_equal(out_one_sided, active_one_sided)


def test_bridge_guard_registry_cache_and_probe_spec_backward_compatibility() -> None:
    base_key = RawPredKey(
        weights_sha256="a" * 64,
        input_rgb_sha256="b" * 64,
        height=32,
        width=32,
        window=128,
        target=64,
        gate_threshold=0.5,
        gate_high_threshold=0.99,
        gate_max_component_pixels=24,
    )
    none_key = RawPredKey(
        weights_sha256="a" * 64,
        input_rgb_sha256="b" * 64,
        height=32,
        width=32,
        window=128,
        target=64,
        gate_threshold=0.5,
        gate_high_threshold=0.99,
        gate_max_component_pixels=24,
        gate_bridge_guard_delta=None,
    )
    guarded_key = RawPredKey(
        weights_sha256="a" * 64,
        input_rgb_sha256="b" * 64,
        height=32,
        width=32,
        window=128,
        target=64,
        gate_threshold=0.5,
        gate_high_threshold=0.99,
        gate_max_component_pixels=24,
        gate_bridge_guard_delta=10.0,
    )
    assert base_key.digest == none_key.digest
    assert guarded_key.digest != base_key.digest

    entry = ModelEntry(
        alias="stage9e-bg10",
        job_id="200e58a4-8629-50f1-baf6-d8a960eeb904",
        role="candidate",
        architecture="selective_multiscale_refiner_cnn",
        base_channels=96,
        num_blocks=24,
        gate_threshold=0.5,
        gate_high_threshold=0.99,
        gate_max_component_pixels=24,
        gate_bridge_guard_delta=10.0,
    )
    d = entry.to_dict()
    assert d["gate_bridge_guard_delta"] == 10.0
    restored = ModelEntry.from_dict(d)
    assert restored.gate_bridge_guard_delta == 10.0

    specs = _parse_hysteresis_grid(
        [
            {"high": 0.99, "low": 0.50, "max_component_pixels": 24},
            {"high": 0.99, "low": 0.50, "max_component_pixels": 24, "bridge_guard_delta": 10.0},
        ]
    )
    assert [s.name for s in specs] == ["h0.99_l0.5_c24", "h0.99_l0.5_c24_bg10"]
    assert specs[0].bridge_guard_delta is None
    assert specs[1].bridge_guard_delta == 10.0
