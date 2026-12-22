"""Network-free checks for the public feed adapters, task sampler and attribution rules."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pytest

from pixelarter.curator import feeds, harvest
from pixelarter.curator.library import DuplicateIndex, source_rows
from pixelarter.curator.profiles import _trace, measure
from pixelarter.curator.ranking import _selection, lab_signals, plan
from pixelarter.data.strokes import _fade

PNG = Path(__file__).parents[1] / "examples" / "small_demo.png"
REV = "f" * 40


def test_github_batch_revision_blob_and_restart(tmp_path, monkeypatch):
    data = PNG.read_bytes()
    sha = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    paths = ["fonts/One.png", "fonts/Two.png", "fonts/Broken.png", "fonts/bad.py"]
    calls = []

    def get(url):
        calls.append(url)
        if url.endswith("/git/ref/heads/main"):
            return json.dumps({"object": {"sha": REV}})
        if url.endswith(f"/git/trees/{REV}?recursive=1"):
            return json.dumps(
                {
                    "tree": [
                        {
                            "type": "blob",
                            "size": len(data),
                            "mode": "100644",
                            "sha": sha,
                            "path": path,
                        }
                        for path in paths
                    ]
                }
            )
        assert url.startswith(f"https://raw.githubusercontent.com/ianhan/BitmapFonts/{REV}/fonts/")
        assert url.endswith(".png")
        return b"corrupt" if url.endswith("Broken.png") else data

    monkeypatch.setattr(feeds, "_get", get)
    result = harvest.collect(tmp_path, 5, ["fonts"])
    assert result["downloaded"] == result["duplicate_files"] == len(result["errors"]) == 1
    [row] = list(source_rows(tmp_path))
    assert row["revision"] == REV and not row["author"] and "license" not in row
    assert row["path"].startswith(result["batch"] + "/")
    assert (tmp_path / "inbox" / row["path"]).read_bytes() == data
    assert row["sha256"] == hashlib.sha256(data).hexdigest()
    calls.clear()
    second = harvest.collect(tmp_path, 5, ["fonts"])
    assert second["downloaded"] == 0 and second["batch"] is None
    # Unchanged indices are cached. Only the failed original can retry.
    assert len(calls) == 2 and calls[-1].endswith("/Broken.png")
    assert len(list((tmp_path / "inbox").iterdir())) == 1


def test_portrait_credits_and_source_isolation(tmp_path, monkeypatch):
    def get(url):
        if "BitmapFonts" in url:
            raise OSError("offline")
        if url.endswith("/git/ref/heads/master"):
            return json.dumps({"object": {"sha": REV}})
        if url.endswith("/git/trees/" + REV):
            return json.dumps({"tree": [{"type": "tree", "path": "portrait", "sha": "a" * 40}]})
        if url.endswith("/git/trees/" + "a" * 40):
            return json.dumps(
                {"tree": [{"type": "tree", "path": x, "sha": "b" * 40} for x in ["0000", "0042"]]}
            )
        if url.endswith("/credit_names.txt"):
            return b"Name\tID\nAdel\tid1\n<@123>\tid2"
        if url.endswith("/0042/credits.txt"):
            return b"d\tid1\tCUR\tby\tNormal,Happy\nd\tid2\tCUR\taa\tHappy\nd\tid2\tOLD\taa\tNormal"
        assert url.endswith("portrait/0042/Normal.png")
        return PNG.read_bytes()

    monkeypatch.setattr(feeds, "_get", get)
    result = harvest.collect(tmp_path, 10, ["fonts", "pmd"])
    assert result["by_source"] == {"pmd": 1}
    assert result["errors"][0]["feed"] == "fonts"
    [row] = list(source_rows(tmp_path))
    assert row["author"] == "Adel" and row["credit_file"].endswith("/credits.txt")
    assert not feeds.portrait_credit(b"d\ta\tCUR\ta\tNormal\nd\tb\tCUR\ta\tNormal", {"a": "Adel"})[
        "author"
    ]


@pytest.mark.parametrize("limit", [0, -1, True, 1001, 1.5])
def test_bounded_collect(tmp_path, limit):
    with pytest.raises(ValueError):
        harvest.collect(tmp_path, limit)
    with pytest.raises(ValueError):
        harvest.collect(tmp_path, 1, ["https://invalid.invalid/"])
    with pytest.raises(ValueError):
        feeds.raw_url(feeds.FEEDS["gb"], REV, "../unsafe")


def test_daily_is_opt_in_and_manual_refresh_bypasses_timer(tmp_path, monkeypatch):
    calls = []

    def collect(folder):
        calls.append("collect")
        result = {"downloaded": 2, "completed": time.time()}
        (folder / "last-harvest.json").write_text(json.dumps(result))
        return result

    monkeypatch.setattr(harvest, "collect", collect)
    monkeypatch.setattr(harvest, "build", lambda folder: calls.append("build"))
    assert harvest.refresh(tmp_path, automatic=True)["skipped"]
    harvest.set_daily(tmp_path, True)
    assert harvest.refresh(tmp_path, automatic=True)["downloaded"] == 2
    assert harvest.refresh(tmp_path, automatic=True)["skipped"]
    assert harvest.refresh(tmp_path)["downloaded"] == 2
    (tmp_path / "last-harvest.json").write_text('{"completed": 1}')
    assert harvest.refresh(tmp_path, automatic=True)["downloaded"] == 2
    assert calls == ["collect", "build"] * 3


def test_estimated_faded_interiors_and_natural_openings():
    rgb = np.zeros((30, 32, 3), np.uint8)
    rgb[6, 2:26] = 255
    rgb[15, 4:11:3] = 255
    rgb[22, 4:11] = 255
    rgb[22, 13:20] = 255
    valid = np.ones(rgb.shape[:2], bool)
    m = measure(rgb, valid)
    assert (
        0 < m["separated"] < m["trace75"] == m["long_interior"] == sum(m["interior_by_length"][2:])
    )
    assert m["openings"] >= m["dotted"] + m["dashed"] and m["dashed"] and m["dotted"]
    assert m["crossbars"] > 0
    low = measure((rgb > 0).astype(np.uint8), valid)
    assert low["long_interior"] == m["long_interior"] and low["trace75"] == low["separated"] == 0
    for x in range(10):
        for y in range(10):
            assert _trace(x, y) == (_fade(np.array([x]), np.array([y]), 0.75) is not None)


def test_transparent_ink_collision_and_mirror():
    def row(key, mask, role="inbox"):
        return {
            "id": key,
            "role": role,
            "dhash": "0",
            "mirror": "0",
            "shape": [1, 8],
            "silhouette": mask,
        }

    index = DuplicateIndex(3)
    index.add(row("a", "c0"))
    assert index.match(row("b", "18")) is None
    assert index.match(row("c", "03"))[1] == "near"
    index.add(row("d", "80", "protected"))
    assert index.match(row("e", "18"))[0]["id"] == "d"


def test_credits_are_per_contributor_and_license_is_optional():
    def row(members):
        return {
            "author_id": ",".join(members),
            "contributors": members,
            "rating": "use",
            "source": "catalog",
        }

    pool = [row(["s", "t"]), row(["t"]), row(["x", "r"]), row(["s", "u"])]
    totals = plan([], pool, {"max_per_author": 1, "unseen_authors": ["u"]}, {"reserved": ["r"]})
    assert totals == {"train": 1, "quota": 1, "protected": 1, "unverified": 1}


def test_shortlist_and_holdout_signal_polarity():
    signal = lab_signals(
        {
            "strokes": {
                "models": {
                    "gaps": {
                        "false_join": {"hits": 2, "total": 10},
                        "gap_long_interior": {"hits": 1, "total": 6},
                    }
                }
            }
        },
        "gaps",
    )
    assert signal["Авторские просветы"] == {"hits": 8, "total": 10}
    assert signal["Выцветание 3–5 px"]["hits"] == 1
    m = dict.fromkeys(
        [
            "separated",
            "openings",
            "crossbars",
            "sustained_dither",
            "parallel",
            "dotted",
            "isolated",
        ],
        1,
    )
    rows = [
        {
            "metrics": m,
            "feed": str(i % 3),
            "author_id": str(i % 8),
            "priority": 50,
            "cluster": i % 6,
            "novelty": 0.7,
            "rating": "star" if i == 0 else None,
        }
        for i in range(36)
    ]
    _selection(rows)
    selected = [r for r in rows if "pick" in r]
    assert sorted(r["pick"] for r in selected) == list(range(1, 25))
    assert len({r["pick_reason"] for r in selected}) == 6
    assert len({r["author_id"] for r in selected}) == 8
    assert not rows[0].get("pick")


def test_failed_records_yield_to_fresh_entries_and_can_recover(tmp_path):
    data = PNG.read_bytes()
    digest = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()

    class Feed:
        revision = REV

        def tree(self):
            return [(f"fonts/{i}.png", digest) for i in range(4)]

        def read(self, path):
            if path in broken:
                raise OSError("Unavailable")
            return data

    repo = Feed()
    ordered = harvest._order(list(feeds.catalog("fonts", repo)), set(), {})
    broken = {ordered.popleft()["source_file"] for _ in range(3)}

    def attempt():
        return harvest.collect(tmp_path, 6, ["fonts"], factory=lambda key: repo)

    first = attempt()
    assert not first["downloaded"] and len(first["errors"]) == 3
    assert attempt()["downloaded"] == 1
    broken.clear()
    assert attempt()["duplicate_files"] == 3


def test_sparse_transparent_canvas_uses_bbox_dhash_without_touching_global_dhash(tmp_path):
    from PIL import Image

    from pixelarter.curator.profiles import CACHE_VERSION, describe
    from pixelarter.data.corpus import dhash64

    assert CACHE_VERSION == "profile-v6"

    def save_sprite(name: str, patch: np.ndarray) -> Path:
        canvas = np.zeros((128, 256, 4), dtype=np.uint8)
        h, w = patch.shape[:2]
        canvas[48 : 48 + h, 96 : 96 + w] = patch
        out = tmp_path / name
        Image.fromarray(canvas, "RGBA").save(out)
        return out

    # Two distinct 24x24 sprites on a sparse 256x128 transparent sheet (~1.8% visible)
    patch_a = np.zeros((24, 24, 4), dtype=np.uint8)
    patch_a[2:22, 4:20] = [220, 40, 40, 255]
    patch_a[4:10, 6:18] = [250, 230, 80, 255]
    patch_a[12:20, 6:12] = [30, 30, 120, 255]

    patch_b = np.zeros((24, 24, 4), dtype=np.uint8)
    patch_b[6:18, 2:22] = [30, 180, 90, 255]
    patch_b[8:16, 12:20] = [240, 240, 240, 255]
    patch_b[2:8, 10:14] = [40, 40, 40, 255]

    patch_a_mirror = patch_a[:, ::-1].copy()

    curator_dir = tmp_path / "curator"
    rec_a = describe(save_sprite("a.png", patch_a), curator_dir, candidate=True)
    rec_b = describe(save_sprite("b.png", patch_b), curator_dir, candidate=True)
    rec_a_mir = describe(save_sprite("a_mir.png", patch_a_mirror), curator_dir, candidate=True)

    # Distinct sparse sprites must NOT collide in DuplicateIndex
    index = DuplicateIndex(3)
    index.add({**rec_a, "role": "inbox"})
    assert index.match({**rec_b, "role": "inbox"}) is None
    # Mirrored copy of the same sparse sprite MUST still match as near-duplicate
    mir_match = index.match({**rec_a_mir, "role": "inbox"})
    assert mir_match is not None and mir_match[1] == "near"

    # Global corpus.dhash64 remains uncropped and unchanged
    full_a = np.asarray(Image.open(tmp_path / "a.png").convert("RGBA"))
    full_vis = full_a[:, :, :3].copy()
    full_vis[full_a[:, :, 3] == 0] = 128
    assert f"{dhash64(full_vis):016x}" != rec_a["dhash"]
