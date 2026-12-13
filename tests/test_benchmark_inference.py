"""Output and work-count invariants for fast Unified inference and Lab comparison."""

from itertools import permutations
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from pixelarter.lab import (
    LabRunner,
    ModelEntry,
    ModelRegistry,
    paired_ab_breakdown,
    paired_vs_nearest_palette,
    runner,
)
from pixelarter.models.palette_refiner import (
    _compute_exact_rgb_peaks_hwc,
    _rgb_np_to_oklab,
    build_single_tile_stage82_palette,
    extract_global_canvas_palette,
)
from pixelarter.models.unified_palette import UnifiedPaletteCNN


@pytest.mark.parametrize("edge", [0, 255])
def test_peak_overlap_goes_to_first_owner_even_after_cap(edge):
    # 101 lies within radius one of both peaks. The final scan still adds its mass.
    reds = [100] * 12 + [102] * 7 + [101]
    arr = np.array([[[r, edge, edge] for r in reds]], dtype=np.int32)
    keys, masses, _, uniq, weights, *_ = _compute_exact_rgb_peaks_hwc(arr, max_peaks=2, max_scan=3)
    assert keys.tolist() == [uniq[0], uniq[2]]
    assert masses.tolist() == [weights[0] + weights[1], weights[2]]
    global_pal = extract_global_canvas_palette(arr.astype(np.uint8), max_peaks=2, max_scan=3)
    assert global_pal.cube_owner[int(uniq[1])] == 0
    assert len(global_pal.cube_owner) == 5 * 2 * 2
    assert np.array_equal(global_pal.peak_masses, masses)


def test_farthest_candidates_match_direct_float32_distances():
    image = np.random.default_rng(3).integers(0, 256, (19, 21, 3), dtype=np.uint8)
    rgb = image.reshape(-1, 3).astype(np.float32) / 255
    pixels = _rgb_np_to_oklab(rgb)
    palette = build_single_tile_stage82_palette(image)
    for slot in range(48, 64):
        anchors = _rgb_np_to_oklab(palette[:slot, :3])
        distances = np.sum((pixels[:, None] - anchors[None, :]) ** 2, axis=-1).min(axis=1)
        distances[distances < np.float32(1e-10)] = 0
        assert np.array_equal(palette[slot, :3], rgb[distances.argmax()])


def test_canvas_feature_reuse_is_bounded_exact_and_local(monkeypatch):
    torch.manual_seed(1337)
    net = UnifiedPaletteCNN(base_channels=8, num_blocks=1).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.normal_(0, 0.04)
    stem = Mock(wraps=net.stem_net.forward_with_features)
    monkeypatch.setattr(net.stem_net, "forward_with_features", stem)
    # Six 64x64 tiles with 11 float32 channels, 360448 bytes per two-tile batch.
    image = np.random.default_rng(24).integers(0, 256, (20, 35, 3), dtype=np.uint8)
    for canvas in (image, 255 - image):
        for limit, calls in ((0, 6), (1, 4), (2, 3), (None, 3)):
            stem.reset_mock()
            result = net.infer_full_canvas(
                canvas, batch_size=2, polish_strength=0.7, stem_cache_mib=limit
            )
            assert stem.call_count == calls
            if limit == 0:
                expected = result
            assert np.array_equal(result, expected)
        # A short final batch must be assembled in raster order.
        uncached = net.infer_full_canvas(canvas, batch_size=4, stem_cache_mib=0)
        assert np.array_equal(net.infer_full_canvas(canvas, batch_size=4), uncached)


def test_cuda_cache_retries_once_without_reuse(monkeypatch):
    net = UnifiedPaletteCNN(base_channels=8, num_blocks=1).eval()
    image = np.zeros((5, 9, 3), dtype=np.uint8)
    attempt = Mock(side_effect=[torch.cuda.OutOfMemoryError(), image])
    monkeypatch.setattr(net, "_infer_canvas", attempt)
    assert net.infer_full_canvas(image, device="cuda", stem_cache_mib=4) is image
    assert [call.args[-1] for call in attempt.call_args_list] == [4 << 20, 0]
    attempt.side_effect = torch.cuda.OutOfMemoryError
    with pytest.raises(torch.cuda.OutOfMemoryError):
        net.infer_full_canvas(image, device="cuda", stem_cache_mib=0)
    assert attempt.call_count == 3


def test_pairwise_counts_match_rgb_reference_and_project_only_once(tmp_path, monkeypatch):
    rng = np.random.default_rng(77)
    palette = np.array([[0, 0, 0], [255, 255, 255], [255, 0, 0]], dtype=np.uint8)
    truth = palette[rng.integers(0, 3, (9, 15))]
    vis = rng.random((9, 15)) > 0.3
    source = rng.integers(0, 256, truth.shape, dtype=np.uint8)
    preds = {name: palette[rng.integers(0, 3, vis.shape)] for name in ("a", "b", "c")}
    preds["d"] = preds["b"].copy()
    registry = ModelRegistry(
        models=[ModelEntry(name, name, "candidate", "residual_cnn", 8, 1) for name in preds]
    )
    registry.set_ab_roles("a", "b")
    work = {
        "id": "art",
        "target_rgba": np.dstack([truth, vis.astype(np.uint8) * 255]),
        "palette_rgb": palette,
        "inputs": {"case": source},
    }
    project = Mock(wraps=runner.project_to_palette)
    monkeypatch.setattr(runner, "project_to_palette", project)
    ui, _ = LabRunner(tmp_path, device="cpu").evaluate_paired_cases(
        registry, [work], precomputed={(k, "art", "case"): v for k, v in preds.items()}
    )
    assert project.call_count == 1
    for a, b in permutations(preds, 2):
        expected = paired_ab_breakdown(preds[a], preds[b], truth, vis)
        rows = ui["pair_regressions"].get(f"{a}->{b}", [])
        assert len(rows) == int(bool(expected["a_right_b_wrong"] or expected["a_wrong_b_right"]))
        for row in rows:
            for key in ("visible_pixels", "a_right_b_wrong", "a_wrong_b_right"):
                assert row[key] == expected[key]
    for row in ui["leaderboard"]:
        expected = paired_vs_nearest_palette(preds[row["alias"]], source, truth, palette, vis)
        assert row["vs_nearest_palette"] == {
            "damaged_clean_cells": expected["a_right_b_wrong"],
            "fixed_dirty_cells": expected["a_wrong_b_right"],
            "visible_pixels": expected["visible_pixels"],
        }
