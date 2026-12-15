import numpy as np
import pytest

from pixelarter.data.strokes import Stroke, candidates, corrupt_strokes
from pixelarter.lab.cache import RawPredKey, TwoLevelCache, hash_rgb_bytes
from pixelarter.lab.registry import ModelEntry
from pixelarter.lab.stage9_diagnostics import (
    cached_reader,
    diagnose,
    openings,
    score_gaps,
    score_openings,
)
from pixelarter.lab.strokes import _score_events

INK = (209, 17, 67)


def line(n, edge=False):
    rgb = np.full((13, 20, 3), 42, np.uint8)
    if edge:
        rgb[7:] = 211
    rgb[6, 3 : 10 + n] = INK
    return rgb, np.ones(rgb.shape[:2], bool)


def gap(n, edge=False):
    rgb, vis = line(n, edge)
    rgb[6, 7 : 7 + n] = 42
    return rgb, vis


@pytest.mark.parametrize("n", [3, 4, 5])
@pytest.mark.parametrize("edge", [False, True])
def test_include_flat_and_split_background_without_altering_v1(n, edge):
    rgb, vis = gap(n, edge)
    tag = "boundary" if edge else "dashed"
    e = Stroke(6, 6, 0, 1, n, tag)
    assert e in list(openings(rgb, vis))
    assert e not in list(candidates(rgb, vis, bridge=True))
    if edge:
        pristine, _ = line(n, True)
        damaged, _ = corrupt_strokes(
            pristine, vis, bridge=False, rng=np.random.default_rng(0), limit=1, lengths=(n,)
        )
        assert np.array_equal(damaged, rgb)
        assert e not in list(candidates(rgb, vis, bridge=True, lengths=(n,)))
    vis[6, 7] = False
    assert e not in list(openings(rgb, vis))


@pytest.mark.parametrize("n", [3, 4, 5])
def test_parallel_rails_glyph_and_dots(n):
    art = np.zeros((16, 32, 3), np.uint8)
    vis = np.ones(art.shape[:2], bool)
    art[2:14, [4, 5 + n]] = INK
    art[8, 4 : 6 + n] = INK
    span = Stroke(4, 4, 0, 1, n, "parallel")
    assert span in list(openings(art, vis))
    glyph = Stroke(4, 4, 0, 1, n, "glyph")
    painted = art.copy()
    painted[4, 5] = INK
    metrics = score_openings(art, painted, [glyph])[f"glyph_{n}"]
    assert metrics["void_changed"] == metrics["ink_intrusion"] == 1
    assert metrics["false_join"] == metrics["filled"] == 0
    painted[4, 5 : 5 + n] = INK
    assert score_openings(art, painted, [glyph])[f"glyph_{n}"]["false_join"] == 1
    painted[4, 4] = 0
    metrics = score_openings(art, painted, [glyph])[f"glyph_{n}"]
    assert metrics["anchors_changed"] == metrics["filled"] == 1 and metrics["false_join"] == 0
    art[:] = 0
    art[5, 4 : 4 + 3 * (n + 1) : n + 1] = INK
    assert Stroke(5, 4, 0, 1, n, "dotted") in list(openings(art, vis))


def test_visible_thirds_and_heterogeneous_rail_not_filled():
    rgb, vis = gap(4, True)
    rgb[6, 8] = [0, 33, 0]
    assert not list(openings(rgb, vis))
    rgb, vis = gap(3, True)
    rgb = rgb.swapaxes(0, 1)
    assert Stroke(6, 6, 1, 0, 3, "boundary") in list(openings(rgb, vis.T))
    vis[6, 5] = False
    assert not list(openings(rgb, vis.T))


@pytest.mark.parametrize("n", [3, 4, 5])
def test_whole_line_equals_v1_and_failed_repairs_are_explained(n):
    truth, _ = line(n, True)
    damaged, _ = gap(n, True)
    e = Stroke(6, 6, 0, 1, n, "boundary")
    p = np.array([INK, (42, 42, 42), (211, 211, 211)])
    for repaired in range(n + 1):
        for anchors in (0, 1, 2):
            out = damaged.copy()
            out[6, 7 : 7 + repaired] = INK
            if anchors:
                out[6, 6] = 42
            if anchors == 2:
                out[6, 7 + n] = 42
            v = score_gaps(truth, damaged, out, out, [e], p)[f"boundary_{n}"]
            from pixelarter.data.pseudo_pixelart import _pack_rgb

            old = _score_events(_pack_rgb(truth), _pack_rgb(out), [e], False)
            assert v["whole"] == old["gap_long_hits"] == int(repaired == n and not anchors)
            assert v["inner_hits"] == v["raw_closer"] == repaired
            assert v["anchors_changed"] == anchors
            assert v["failed_only_anchors"] == int(repaired == n and bool(anchors))
            assert v["target_missing_from_eval_palette"] == 0


def test_cache_miss_and_mismatch_fail_closed(tmp_path):
    entry = ModelEntry(
        "F",
        "job",
        "champion",
        "unified_palette_cnn",
        128,
        16,
        weights_sha256="b" * 64,
        polish_strength=1.0,
    )
    cache = TwoLevelCache(tmp_path)
    read = cached_reader(cache, entry)
    rgb, _ = line(3)
    with pytest.raises(FileNotFoundError):
        read(rgb)
    key = RawPredKey(entry.weights_sha256, hash_rgb_bytes(rgb), 13, 20, 64, 16, polish_strength=1.0)
    cache.put_raw(key, rgb)
    assert np.array_equal(read(rgb), rgb)
    with pytest.raises(FileNotFoundError):
        cached_reader(cache, entry, 32)(rgb)
    cache._raw_path(key).write_bytes(b"broken")
    with pytest.raises(FileNotFoundError):
        read(rgb)
    entry.base_model_alias = "another"
    with pytest.raises(ValueError):
        cached_reader(cache, entry)


def test_no_truth_palette_to_predict_and_verify_fingerprint_before_inference():
    rgb, vis = line(5, True)
    rgba = np.dstack([rgb, vis.astype(np.uint8) * 255])
    work = {
        "id": "sample",
        "target_rgba": rgba,
        "palette_rgb": np.array([INK, (42, 42, 42), (211, 211, 211)], np.uint8),
    }
    calls = []

    def copy(image, mask):
        assert not np.shares_memory(image, rgba)
        assert np.array_equal(mask, vis)
        calls.append(1)
        return image

    with pytest.raises(ValueError, match="fingerprint"):
        diagnose([work], "d", copy, expected="changed")
    with pytest.raises(ValueError, match="Repeated"):
        diagnose([work, work], "d", copy)
    assert not calls
    first = diagnose([work], "d", copy)
    assert calls and first == diagnose([work], "d", copy, expected=first["strokes_sha256"])
    assert np.array_equal(rgba[:, :, :3], rgb)


def test_near_color_gate_disagrees_with_correct_projection():
    from pixelarter.lab.stage9_diagnostics import decision_counts

    truth = np.full((2, 3, 3), 25, np.uint8)
    vis = np.ones((2, 3), bool)
    vis[0, 0] = False
    raw = truth + 1
    assert decision_counts(truth, raw, truth, vis) == {
        "visible": 5,
        "raw_off": 5,
        "projection_wrong": 0,
        "raw_off_projected_right": 5,
        "off_one_projected_right": 5,
    }


def test_missing_base_is_rejected(tmp_path):
    entry = ModelEntry(
        "s", "job", "candidate", "selective_multiscale_refiner_cnn", 96, 8, weights_sha256="b" * 64
    )
    with pytest.raises(ValueError, match="base model"):
        cached_reader(TwoLevelCache(tmp_path), entry)


def test_paired_wins_damage_and_mask():
    from pixelarter.lab.stage9_diagnostics import _paired

    truth, vis = line(4, True)
    bad, _ = gap(4, True)
    span = Stroke(6, 6, 0, 1, 4, "boundary")
    new = truth.copy()
    new[1, 1] = 0
    new[1, 2] = 0
    vis[1, 1] = False
    counts = _paired(truth, vis, bad, new, [span], positive=True)
    assert counts == {"repaired": 4, "damaged": 1, "won_events": 1, "lost_events": 0, "events": 1}
    assert _paired(bad, vis, bad, new, [span], positive=False)["lost_events"] == 1


def test_cached_pair_on_same_input(tmp_path):
    from pixelarter.lab.registry import ModelRegistry

    model = ModelEntry(
        "F", "c", "champion", "unified_palette_cnn", 128, 16, weights_sha256="1" * 64
    )
    refiner = ModelEntry(
        "R",
        "ref",
        "candidate",
        "palette_refiner_cnn",
        32,
        2,
        weights_sha256="2" * 64,
        base_model_alias="F",
    )
    reg = ModelRegistry(models=[model, refiner])
    image, _ = line(4)
    cache = TwoLevelCache(tmp_path)
    read = cached_reader(cache, refiner, registry=reg)
    for stage, x, y in [(model, image, image + 1), (refiner, image + 1, image + 2)]:
        cache.put_raw(RawPredKey(stage.weights_sha256, hash_rgb_bytes(x), 13, 20, 64, 16), y)
    assert np.array_equal(read(image), image + 2)
