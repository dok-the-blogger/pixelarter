"""Check disjoint absolute sampling shares, without model initialization or training."""

import json
import random

import pytest

from pixelarter.config import DatasetConfig, DegradationConfig
from pixelarter.data.indexed import IndexedPixelartDataset


def sampler(tmp_path, pools, weight=0.05, art=0.5):
    manifest = tmp_path / "works.jsonl"
    rows = []
    for i, pool in enumerate(pools):
        path = tmp_path / f"work{i}.pixelart"
        path.touch()
        rows.append(json.dumps({"path": path.name, "pool": pool}))
    manifest.write_text("\n".join(rows), encoding="utf8")
    cfg = DatasetConfig(
        str(manifest), source_format="pixelart", art_v4_pool_prob=art, fonts_ui_pool_prob=weight
    )
    return IndexedPixelartDataset(cfg, DegradationConfig(enabled=False))


@pytest.mark.parametrize("p", [float("nan"), float("inf"), True, -0.01, 0.5, 1, "0.05", None])
def test_invalid_pool_probability(p):
    with pytest.raises(ValueError, match="fonts_ui"):
        DatasetConfig(".", art_v4_pool_prob=0.5, fonts_ui_pool_prob=p)


def test_pool_boundaries_and_stroke_metadata(tmp_path, monkeypatch):
    ds = sampler(tmp_path, ["art_v4", "fonts_ui", None])
    ds.enable_stroke_metadata()
    assert list(ds.stroke_ids.values()) == [(0, 1), (1, 0), (2, 0)]
    for u, i in [(0, 0), (0.49999, 0), (0.5, 1), (0.54999, 1), (0.55, 2), (0.99999, 2)]:
        monkeypatch.setattr("pixelarter.data.indexed.random", lambda v=u: v)
        assert ds._choose_work() == ds.image_paths[i]


@pytest.mark.parametrize("pools", [["art_v4", None], ["art_v4", "fonts_ui"], ["fonts_ui", None]])
def test_no_silent_pool_fallback(tmp_path, pools):
    with pytest.raises(ValueError, match="fonts_ui"):
        sampler(tmp_path, pools)


def test_two_pools_without_art(tmp_path):
    ds = sampler(tmp_path, ["fonts_ui", None], art=0)
    assert not ds._art_pool_paths
    assert ds._fonts_ui_pool_paths == ds.image_paths[:1]
    assert ds._base_pool_paths == ds.image_paths[1:]


@pytest.mark.parametrize(
    "pools", [["art_v4", "fonts_ui", None, None], ["art_v4"], ["fonts_ui", None]]
)
def test_disabled_preserves_legacy_random_stream(tmp_path, pools):
    ds = sampler(tmp_path, pools, weight=0.0)
    old = random.Random(8603)
    state = random.getstate()
    try:
        random.seed(8603)
        for _ in range(500):
            if "art_v4" in pools and len(pools) > 1:
                expected = old.choice(
                    ds.image_paths[:1] if old.random() < 0.5 else ds.image_paths[1:]
                )
            else:
                expected = old.choice(ds.image_paths)
            assert ds._choose_work() == expected
        assert random.getstate() == old.getstate()
    finally:
        random.setstate(state)


def test_duplicate_path_cannot_enter_two_pools(tmp_path):
    manifest = tmp_path / "works.jsonl"
    sampler(tmp_path, ["art_v4", "fonts_ui", None])
    with manifest.open("a", encoding="utf-8") as f:
        f.write('\n{"path":"./work1.pixelart"}\n')
    cfg = DatasetConfig(str(manifest), art_v4_pool_prob=0.5, fonts_ui_pool_prob=0.05)
    with pytest.raises(ValueError, match="unique work paths"):
        IndexedPixelartDataset(cfg, DegradationConfig(enabled=False))


@pytest.mark.parametrize("source", ["auto", "raster"])
def test_raster_cannot_silently_ignore_fonts(tmp_path, source):
    from pixelarter.data.dataset import PixelartDataset

    cfg = DatasetConfig(str(tmp_path), source_format=source, fonts_ui_pool_prob=0.05)
    with pytest.raises(ValueError, match="fonts_ui"):
        PixelartDataset(cfg, DegradationConfig(enabled=False))
