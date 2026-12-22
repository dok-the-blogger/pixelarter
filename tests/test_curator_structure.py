"""Guard against both admitting independent noise and losing intentional single pixels."""

import hashlib
import json

import numpy as np
import pytest
from PIL import Image

from pixelarter.curator.build import build, review
from pixelarter.curator.library import scan
from pixelarter.curator.profiles import CACHE_VERSION, describe, measure
from pixelarter.data.inbox_ingest import _evaluate_lossless


def screen(index, visible=None):
    rgb = np.repeat(index[..., None].astype("u1"), 3, axis=2)
    if visible is None:
        visible = np.ones(index.shape, bool)
    return measure(rgb, visible, check_structure=True)["structure"]


def noise(colors, seed=742):
    return (np.random.default_rng(seed).integers(0, colors, (56, 80)) * 100).astype("u1")


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "inbox").mkdir()
    (tmp_path / "curator.json").write_text('{"schema_version": 1}')
    return tmp_path


@pytest.mark.parametrize("colors", [2, 3])
def test_noise_is_rejected_before_dedup_even_at_integer_scale(folder, colors):
    data = noise(colors)
    for scale in (1, 4):
        Image.fromarray(data.repeat(scale, 0).repeat(scale, 1)).save(
            folder / "inbox" / f"{scale}.png"
        )
    _, pool, skipped, _ = scan(folder, {})
    assert not pool and len(skipped) == 2
    first, second = skipped
    assert first["id"] == second["id"]
    assert first["structure"] == second["structure"]
    assert first["reason"] == second["reason"] == "random_texture"
    assert first["structure"]["chance"] == pytest.approx(1 / colors, abs=0.005)
    assert first["structure"]["peak"] < 0.085
    assert first["details"] and second["scale"] == 4


def test_tiny_sparse_mask_one_ink_and_noisy_fill_are_not_hard_rejections():
    x = noise(2)
    assert screen(x[:4, :5])["verdict"] == "review"
    assert screen(x[:24, :24])["verdict"] == "review"
    assert screen(np.ones_like(x))["reason"] == "little_evidence"
    visible = np.zeros_like(x, bool)
    visible[::5, ::5] = True
    assert screen(x, visible)["verdict"] == "review"
    visible[3:-3, 3:-3] = True
    first = screen(x, visible)
    assert first["verdict"] == "review"
    x[~visible] = 170
    assert screen(x, visible) == first
    # A repeated one-ink glyph on a transparent background has structure in the mask.
    glyph = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0], [1, 0, 0, 0]], bool)
    letters = np.tile(glyph, (8, 12))
    assert screen(np.zeros_like(letters), letters)["mask_peak"] == 1


@pytest.mark.parametrize("scale", [1, 3])
def test_dense_checker_only_recovers_for_curator_review(folder, scale):
    y, x = np.indices((56, 80))
    data = np.where(x < 74, (x + y) % 2 * 200, 120).astype("u1")
    path = folder / "inbox" / "dither.png"
    Image.fromarray(data.repeat(scale, 0).repeat(scale, 1)).save(path)
    ordinary, report = _evaluate_lossless(path, "sha", "id", 16)
    assert ordinary is None and "Very low discreteness" in report.reasons[0]
    # A cached v3 rejection must not shadow the improved verdict.
    old = folder / "cache" / "profile-v3" / "pool"
    old.mkdir(parents=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (old / f"{digest}.json").write_text('{"reason":"grid_or_noise"}')
    _, pool, skipped, _ = scan(folder, {})
    assert not skipped
    assert pool[0]["scale"] == scale
    assert pool[0]["structure"]["reason"] == "dense_dither"
    assert pool[0]["structure"]["verdict"] == "review"
    assert (folder / "cache" / CACHE_VERSION / "pool" / f"{digest}.json").is_file()
    assert _evaluate_lossless(path, "sha", "id", 16)[0] is None


def test_non_checker_low_flatness_and_bad_alpha_still_fail(folder):
    y, x = np.indices((56, 80))
    data = (((x + y) % 3) * 100).astype("u1")
    Image.fromarray(data).save(folder / "inbox" / "diagonal.png")
    img = Image.fromarray(((x + y) % 2 * 255).astype("u1")).convert("RGBA")
    img.putpixel((10, 10), (0, 0, 0, 128))
    img.save(folder / "inbox" / "masked.png")
    _, pool, skipped, _ = scan(folder, {})
    assert not pool
    assert {r["reason"] for r in skipped} == {"grid_or_noise", "semi_alpha"}


def test_manual_aa_partial_and_irregular_dither_strokes_tiles_and_sprites(folder):
    y, x = np.indices((56, 80))
    # One-pixel intermediate tones on a diagonal, a deliberate one-pixel slash,
    # irregular ordered stipple on a ramp and non-axis-aligned hatching.
    aa = np.where(x == y, 120, np.where(x > y, 220, 20))
    partial = np.where(x < 34, (x + y) % 2 * 200, 0)
    hatching = np.where((x + 2 * y) % 5 == 0, 200, 0)
    stagger = ((x * 13 + y * 7 + (y % 3) * x) % 31 < x * 31 // 80) * 180
    tile = (((x % 8 == 1) | (y % 7 == 2)) & (x != y)) * 200
    sprite = (np.abs(x - 7) + np.abs(y - 7) < 6)[:15, :15] * 240
    for i, pixels in enumerate([aa, partial, hatching, stagger, tile, sprite]):
        path = folder / "inbox" / f"{i}.png"
        Image.fromarray(pixels.astype("u1")).save(path)
        row = describe(path, folder, candidate=True)
        assert "reason" not in row, (i, row)
        assert row["structure"]["verdict"] != "noise"
        if i == 0:
            assert row["metrics"]["colors"] == 3
        if i == 2:
            assert row["structure"]["reason"] == "hatching"
        if i == 1:
            assert row["metrics"]["sustained_dither"] > 1000
            assert row["structure"]["peak"] > 0.9


@pytest.mark.parametrize("vote", ["star", "use", "more", "reject"])
def test_screen_is_cached_separately_from_votes_and_tags(folder, vote):
    path = folder / "inbox" / "existing.png"
    Image.fromarray(noise(3)).save(path)
    raw = describe(path, folder, candidate=True)
    key = raw["id"]
    assert raw["structure"]["verdict"] == "noise"
    (folder / "metadata.jsonl").write_text(
        json.dumps({"path": path.name, "author": "Artist", "tags": ["pixelart", "NSFW", "lewd"]})
    )
    review(folder, {key: vote})
    saved = (folder / "feedback.json").read_bytes()
    for _ in range(2):
        summary = build(folder)
        assert summary["accepted"] == summary["structure"]["review"] == 1
        assert summary["structure"]["retained_by_rating"] == 1
        assert summary["structure"]["rejected"] == 0
        row = json.loads((folder / "curator-report.json").read_text())["pool"][0]
        assert row["id"] == key and row["rating"] == vote
        assert row["structure"]["reason"] == "random_texture"
        assert (folder / "feedback.json").read_bytes() == saved
    review(folder, {key: None})
    summary = build(folder)
    assert summary["structure"]["rejected"] == 1 and not summary["accepted"]
    assert not (folder / "draft" / "train-additions.jsonl").read_bytes()
    assert path.is_file()


def test_reduced_palette_and_mixed_texture_are_warnings_only():
    # A coarse image with approximately balanced populations and fine boundary changes.
    rng = np.random.default_rng(96)
    reduced = rng.integers(0, 8, (28, 40)).repeat(2, 0).repeat(2, 1)
    reduced[::5, ::3] = rng.integers(0, 8, reduced[::5, ::3].shape)
    assert screen(reduced)["reason"] == "quantized"
    y, x = np.indices(reduced.shape)
    mixed = np.where(x < 32, 50 + (x + y) % 2, reduced)
    result = screen(mixed)
    assert result["verdict"] == "review" and result["reason"] == "mixed_pattern"


def test_faint_edges_need_several_similar_pairs_and_strong_contrast():
    # Only the blue channel changes. Packed RGB distance would miss the faint steps.
    index = np.tile(np.repeat(np.arange(4), 3), (48, 5))
    rgb = np.zeros((*index.shape, 3), dtype="u1")
    visible = np.ones(index.shape, bool)

    def check(colors):
        rgb[:, :, 2] = np.array(colors)[index]
        return measure(rgb, visible, check_structure=True)["structure"]

    result = check([0, 4, 8, 101])
    assert result["verdict"] == "review" and result["reason"] == "faint_edges"
    assert "structure" not in measure(rgb, visible)
    assert check([0, 4, 15, 101])["verdict"] == "pass"
    assert check([0, 4, 8, 16])["verdict"] == "pass"
    visible[index == 3] = False
    assert check([0, 4, 8, 101]).get("reason") != "faint_edges"


def test_reduced_icon_is_reviewed_even_after_an_old_pass(folder):
    y, x = np.mgrid[-1:1:512j, -1:1:512j]
    mask = np.hypot(np.maximum(0, np.abs(x) - 0.36), y) < 0.38
    mask &= np.hypot(x - 0.36, y) >= 0.25
    image = Image.fromarray(np.where(mask, 32, 245).astype("u1")).convert("RGB")
    path = folder / "inbox" / "switch.png"
    image.resize((64, 64), Image.Resampling.LANCZOS).quantize(8, dither=Image.Dither.NONE).save(
        path
    )
    prior = folder / "cache" / "profile-v4" / "pool"
    prior.mkdir(parents=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (prior / f"{digest}.json").write_text('{"structure":{"verdict":"pass"}}')
    row = describe(path, folder, candidate=True)
    assert row["structure"]["verdict"] == "review"
    assert row["structure"]["reason"] == "faint_edges"
    summary = build(folder)
    assert summary["accepted"] == summary["structure"]["review"] == 1
    assert summary["profile_version"] == 4
