"""Offline Demozoo feed tests with synthetic PNGs, archives, credits and votes."""

import hashlib
import io
import json
import zipfile
from urllib.error import HTTPError

import numpy as np
import pytest
from PIL import Image

from pixelarter.curator import demozoo as dz
from pixelarter.curator import harvest
from pixelarter.curator.build import build, review
from pixelarter.curator.library import source_rows


def png(n=1, scale=1):
    a = np.zeros((32, 32, 3), np.uint8)
    a[2:20, 4:15] = [n, 255, 0]
    a[11:29, 8:28] = [255, 0, 0]
    out = io.BytesIO()
    Image.fromarray(a.repeat(scale, 0).repeat(scale, 1)).save(out, format="PNG")
    return out.getvalue()


def package(files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, content in files.items():
            z.writestr(name, content)
    return out.getvalue()


def record(i, data, ext="png", author=1):
    return {
        "id": i,
        "title": f"Example {i}",
        "tags": ["pixelart"],
        "authors": {str(author): f"A{author}"},
        "choices": [
            {
                "path": f"/parties/2025/demo/{i}.{ext}",
                "kind": ext,
                "url": "https://invalid.invalid/other",
                "size": len(data),
                "sha1": hashlib.sha1(data).hexdigest(),
            }
        ],
    }


def install(folder, records):
    (folder / "curator.json").write_text('{"schema_version":1}')
    f = dz.catalog_path(folder)
    f.parent.mkdir(exist_ok=True)
    f.write_text("".join(json.dumps(r) + "\n" for r in records))


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(dz.time, "sleep", lambda _: None)
    monkeypatch.setattr(dz, "_get", lambda url: pytest.fail(url))


def test_demozoo_live_stages_credits_and_dedup(tmp_path, monkeypatch):
    art = png(1)
    zip_data = package(
        {
            "entry/final.png": art,
            "entry/final_1280_901.png": png(2),
            "entry/steps/001.png": png(3),
            "entry/stages/002.png": png(4),
            "entry/unused.exe": b"ignore",
            "__MACOSX/._test.png": b"ignore",
        }
    )
    row = record(3, zip_data, "zip")
    row["authors"]["17"] = "B"
    install(tmp_path, [row, record(2, art)])
    calls = []

    def get(url):
        assert url.startswith("https://archive.scene.org/pub/parties/2025/demo/")
        calls.append(url)
        return zip_data if url.endswith(".zip") else art

    monkeypatch.setattr(dz, "_get", get)
    assert harvest.settings(tmp_path)["demozoo"]
    install(tmp_path, [row])
    result = harvest.handle(tmp_path, "collect", {"automatic": False, "feed": "demozoo"})
    assert result["stages"] == 2 and result["by_source"] == {"demozoo": 1}
    [item] = list(source_rows(tmp_path))
    assert item["member"] == "entry/final.png" and item["author"] == "A1, B"
    assert item["source"] == "https://demozoo.org/graphics/3/"
    assert (tmp_path / "inbox" / item["path"]).read_bytes() == art
    assert len(list((tmp_path / "inbox").rglob("*.png"))) == 1
    assert len(list((tmp_path / "demozoo" / "stages").rglob("*.png"))) == 2
    [candidate] = json.loads((tmp_path / "curator-report.json").read_text())["pool"]
    assert candidate["contributors"] == ["demozoo:1", "demozoo:17"] and candidate["stages"] == 2
    assert not candidate.get("decision")
    install(tmp_path, [row, record(2, art)])
    assert harvest.collect(tmp_path, 4, ["demozoo"])["duplicate_files"] == 1
    assert not harvest.collect(tmp_path, 4, ["demozoo"])["downloaded"] and len(calls) == 2


def test_live_star_includes_coauthor_and_clear(tmp_path, monkeypatch):
    row = record(3, png(3))
    row["authors"]["4"] = "Guest"
    install(tmp_path, [row, record(2, png(2), author=2), record(1, png(1), author=4)])

    def get(url):
        return png(int(url.split("/")[-1][0]))

    monkeypatch.setattr(dz, "_get", get)
    harvest.collect(tmp_path, 1, ["demozoo"])
    build(tmp_path)
    [r] = json.loads((tmp_path / "curator-report.json").read_text())["pool"]
    review(tmp_path, {r["id"]: "star"})
    assert dz._starred(tmp_path) == {"demozoo:1", "demozoo:4"}
    harvest.collect(tmp_path, 1, ["demozoo"])
    assert {x["origin"] for x in source_rows(tmp_path)} == {"demozoo:3", "demozoo:1"}
    review(tmp_path, {r["id"]: None})
    assert not dz._starred(tmp_path)


@pytest.mark.parametrize(
    "name", ["../outside.png", "C:/bad.png", "\\outside.png", "a/../../bad.png"]
)
def test_no_zip_traversal(name):
    with pytest.raises(ValueError, match="unsafe_archive"):
        dz._archive(package({name: png(), "ok.png": png()}))


def test_ambiguous_or_unusable_zip(monkeypatch):
    with pytest.raises(ValueError, match="ambiguous_final"):
        dz._archive(package({"a.png": png(), "b.png": png(2)}))
    with pytest.raises(ValueError, match="no_final_png"):
        dz._archive(package({"stage1.png": png(), "b.iff": b"ignore", "nested.zip": b"ignore"}))
    monkeypatch.setattr(dz, "MAX_EXPANDED", 10)
    with pytest.raises(ValueError, match="archive_limit"):
        dz._archive(package({"entry.png": png()}))


def test_catalog_boundary_and_shared_file(tmp_path):
    r = record(3, png())
    install(tmp_path, [r, {**r, "id": 4}])
    result = harvest.collect(tmp_path, 2, ["demozoo"])
    assert [a["error"] for a in result["errors"]] == ["shared_download"] * 2
    for name in (
        "https://example.org/x.png",
        "/parties/../x.png",
        "//evil/x.png",
        "/parties/x.jpg",
    ):
        r["choices"][0]["path"] = name
        install(tmp_path, [r])
        assert (
            harvest.collect(tmp_path, 1, ["demozoo"])["errors"][0]["error"] == "invalid_scene_path"
        )
    with pytest.raises(ValueError):
        harvest.handle(tmp_path, "collect", {"automatic": True, "feed": "demozoo"})


def test_mismatch_retry_and_stop_on_throttle(tmp_path, monkeypatch):
    install(tmp_path, [record(i, png(i)) for i in [3, 2, 1]])
    calls = []

    def get(url):
        calls.append(url)
        if len(calls) == 1:
            return b"wrong"
        if len(calls) == 2:
            raise HTTPError(url, 429, "Slow down", None, None)
        return png(1)

    monkeypatch.setattr(dz, "_get", get)
    assert [e["error"] for e in harvest.collect(tmp_path, 3, ["demozoo"])["errors"]] == [
        "download_mismatch",
        "http_429",
    ]
    assert len(calls) == 2
    assert harvest.collect(tmp_path, 1, ["demozoo"])["downloaded"] == 1
    assert calls[-1].endswith("/1.png")


def test_exact_scale_and_native_memory_limit(monkeypatch):
    data = png(4, 20)
    out, g = dz._normalize(data)
    assert g == 20 and Image.open(io.BytesIO(out)).size == (32, 32)
    arr = np.array(Image.open(io.BytesIO(data)))
    arr[101, 101] = [7, 11, 23]
    f = io.BytesIO()
    Image.fromarray(arr).save(f, format="PNG")
    monkeypatch.setattr(dz, "MAX_ANALYSIS_PIXELS", 100000)
    with pytest.raises(ValueError, match="oversize_native_grid"):
        dz._normalize(f.getvalue())


def test_mixed_batch_includes_at_most_four(tmp_path, monkeypatch):
    install(tmp_path, [record(i, png(i), author=i) for i in range(1, 9)])
    monkeypatch.setattr(dz, "_get", lambda url: png(int(url.split("/")[-1][0])))

    def unavailable(key):
        raise OSError(key)

    result = harvest.collect(tmp_path, 24, factory=unavailable)
    assert result["by_source"] == {"demozoo": 4}
    assert result["downloaded"] == 4


def test_manual_review_and_seen_url_stay_outside_queue(tmp_path):
    install(tmp_path, [record(5, png()), record(6, png())])
    review_dir = tmp_path / "demozoo" / "review"
    review_dir.mkdir()
    (review_dir / "manual.png").write_bytes(png())
    (review_dir / "review.json").write_text('[{"origin":"demozoo:5","path":"manual.png"}]')
    url = dz._url(record(6, png())["choices"][0])
    (tmp_path / "metadata.jsonl").write_text(json.dumps({"path": "other.png", "url": url}))
    result = harvest.collect(tmp_path, 2, ["demozoo"])
    assert result["downloaded"] == 0 and not result["errors"]


def test_stage_retry_is_idempotent_and_detects_changes(tmp_path):
    steps = [("step1.png", png())]
    dz._store_stages(tmp_path, 1, steps)
    dz._store_stages(tmp_path, 1, steps)
    with pytest.raises(ValueError, match="stage_conflict"):
        dz._store_stages(tmp_path, 1, [("step1.png", png(6))])


def test_direct_variants_prefer_named_art_not_numbered_steps():
    r = record(4, png())
    choices = r["choices"]
    choices.extend(
        {**choices[0], "path": "/parties/" + name} for name in ["done.png", "1920x1080-done.png"]
    )
    assert dz._choice(r, {c["path"]: 1 for c in choices})["path"] == "/parties/done.png"


def test_projector_and_presentation_variants():
    original = png(1)
    files = {
        "Entry.png": original,
        "Entry_x4.png": png(2),
        "Entry_4_Beamer.png": png(3),
        "Entry_cropped_256c.png": png(4),
        "Entry_nosig.png": png(5),
        "PaletteProof.png": png(6),
        "unfinished/001.png": png(7),
    }
    name, data, steps = dz._archive(package(files))
    assert name == "Entry.png" and data == original
    assert steps == [("unfinished/001.png", png(7))]
