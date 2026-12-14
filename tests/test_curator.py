"""Exercise real native grids, author splits, opt-in Lab builds and the local browser API."""

import hashlib
import http.client
import json
import shutil
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pixelarter.curator import sources, vision
from pixelarter.curator.build import add_png, annotate, build, review
from pixelarter.curator.library import scan
from pixelarter.curator.profiles import measure
from pixelarter.curator.ranking import coverage, lab_signals, plan, rank
from pixelarter.data.corpus import load_manifest_paths
from pixelarter.data.strokes import candidates
from pixelarter.formats.pixelart import save_pixelart
from pixelarter.lab import LabLiveWorkspace, LabRunner, ModelRegistry, create_lab_http_server
from pixelarter.models.pixelart import PixelArtImage

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def dump(path, value):
    path.write_text(json.dumps(value), encoding="utf8")


def write_art(path, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    indices = np.random.default_rng(seed).integers(0, 3, (23, 28), dtype=np.uint8)
    save_pixelart(
        PixelArtImage(28, 23, "embedded", None, ["#1a1111", "#ffffff", "#333333"], None, indices),
        path,
    )
    return path


@pytest.fixture
def folder(tmp_path):
    target = tmp_path / "curator"
    (target / "inbox").mkdir(parents=True)
    dump(target / "curator.json", {"schema_version": 1})
    return target


def test_profile_native_metrics_ignore_alpha_and_count_exact_stroke_events():
    rgb = np.zeros((20, 21, 3), dtype=np.uint8)
    rgb[6, 2:19] = 255
    rgb[13, 10] = 255
    visible = np.ones(rgb.shape[:2], bool)
    m = measure(rgb, visible)
    assert m["isolated"] == 1
    assert m["gap_total"] == len(list(candidates(rgb, visible, bridge=False)))
    assert m["gap_total"] > 0 and m["gaps"][-1] > 0
    assert m["color_pairs"] == 1 and m["mean_width"] == 1
    visible[-1] = False
    first = measure(rgb, visible)
    rgb[-1] = 134
    assert measure(rgb, visible) == first
    board = (np.indices((10, 12)).sum(0) % 2).astype(np.uint8)
    d = measure(np.repeat(board[:, :, None], 3, axis=2), np.ones(board.shape, bool))
    assert d["dither_ratio"] == 1 and d["sustained_dither"] == 99
    assert not d["diagonal_ratio"]
    assert measure(rgb[:1, :1], visible[:1, :1])["mean_width"] is None


def test_inbox_scale_hash_alpha_malformed_and_stale_credits(folder):
    inbox = folder / "inbox"
    with Image.open(EXAMPLES / "small_demo.png") as src:
        src.resize((src.width * 3, src.height * 3), Image.Resampling.NEAREST).save(inbox / "a.png")
        partial = src.convert("RGBA")
        partial.putpixel((0, 0), (255, 0, 0, 150))
        partial.save(inbox / "alpha.png")
    shutil.copy(EXAMPLES / "small_embedded_v2.pixelart", inbox / "b.pixelart")
    (inbox / "bad.png").write_bytes(b"invalid")
    write_art(inbox / "c.pixelart", 10)
    dump(inbox / "sources.jsonl", {"path": "c.pixelart", "sha256": "0" * 64})
    _, pool, skipped, _ = scan(folder.resolve(), {})
    # The fixture is a 4x preview of a 4×4 logical grid.
    assert len(pool) == 1 and pool[0]["scale"] == 12
    assert pool[0]["metrics"]["width"] == 4
    reasons = {r["path"]: r["reason"] for r in skipped}
    assert reasons == {
        "alpha.png": "semi_alpha",
        "b.pixelart": "exact",
        "bad.png": "invalid",
        "c.pixelart": "invalid",
    }
    assert len(list(inbox.iterdir())) == 6


def test_reference_manifest_excludes_exact_mirror_and_reserved_artists(folder):
    root = folder.parent
    d = root / "datasets"
    train = write_art(d / "train" / "one.pixelart", 7)
    hold = write_art(d / "test" / "two.pixelart", 9)
    dump(d / "training.jsonl", {"path": "train/one.pixelart"})
    config = {"train": ["datasets/training.jsonl"], "protect": ["datasets/test"]}
    shutil.copy(train, folder / "inbox" / "repeat.pixelart")
    shutil.copy(hold, folder / "inbox" / "copy.pixelart")
    from pixelarter.formats.pixelart import load_pixelart

    art = load_pixelart(hold)
    art.indices = art.indices[:, ::-1]
    save_pixelart(art, folder / "inbox" / "mirror.pixelart")
    dump(folder / "metadata.jsonl", {"path": "datasets/test/two.pixelart", "author": " Jane  DOE "})
    ref, pool, skipped, guard = scan(folder, config)
    assert len(ref) == 1 and not pool and guard["reserved"] == ["jane doe"]
    assert sorted((r["reason"], r["against"]) for r in skipped) == [
        ("exact", "protected"),
        ("exact", "train"),
        ("near", "protected"),
    ]
    with pytest.raises(ValueError, match="protected set"):
        scan(folder, dict(config, protect=["datasets/train"]))
    dump(d / "training.jsonl", {"path": "../../outside.pixelart"})
    with pytest.raises(ValueError, match="outside collection"):
        scan(folder, config)


def test_rank_and_export_split_by_author_no_training_mutations(folder):
    cfg = {
        "schema_version": 1,
        "train": ["datasets/train"],
        "unseen_authors": ["Sato"],
        "max_per_author": 1,
    }
    dump(folder / "curator.json", cfg)
    original = write_art(folder.parent / "datasets/train/ref.pixelart", 2)
    before = original.read_bytes()
    meta = [{"path": "datasets/train/ref.pixelart", "author": "Lin"}]
    for i, author in enumerate(["  sato", "SATO", "kira", "que", "lin", ""]):
        filename = f"{i}.pixelart"
        write_art(folder / "inbox" / filename, 100 + i)
        meta.append(
            {
                "path": filename,
                "author": author,
                "source": "owned",
                "license": "CC0" if i != 3 else "check",
            }
        )
    (folder / "metadata.jsonl").write_text("".join(json.dumps(x) + "\n" for x in meta))
    first = build(folder)
    assert first["selection"] == {} and first["accepted"] == 6
    report = json.loads((folder / "curator-report.json").read_text("utf8"))
    assert len({r["id"] for r in report["pool"]}) == 6
    assert report["pool"][4]["explore"]
    assert all(r["similar"] == report["train"][0]["id"] for r in report["pool"])
    votes = {r["id"]: ("reject" if r["author_id"] == "lin" else "more") for r in report["pool"]}
    review(folder, votes)
    result = build(folder)
    assert result["learned"]
    assert result["selection"] == {"train": 2, "unseen": 1, "quota": 1, "metadata": 1}
    paths = [
        load_manifest_paths(folder / "draft" / (name + ".jsonl"))
        for name in ["train-additions", "calib-unseen"]
    ]
    assert len(paths[0]) == 2 and len(paths[1]) == 1 and not set(paths[0]) & set(paths[1])
    previous = (folder / "curator-report.json").read_bytes()
    assert build(folder) == result
    assert previous == (folder / "curator-report.json").read_bytes()
    assert original.read_bytes() == before
    review(folder, dict.fromkeys(votes))
    assert build(folder)["selection"] == {}
    assert not (folder / "draft/train-additions.jsonl").read_bytes()


def test_missing_and_colliding_authors_never_enter_unseen():
    def row(author):
        return {
            "author_id": author,
            "source": "x",
            "license": "CC0",
            "cleared": False,
            "rating": "star",
        }

    cfg = {"unseen_authors": ["jane"], "unseen_fraction": 1}
    pool = [row("jane"), row("sato"), row("reserved"), row("")]
    assert plan([row("jane"), row("")], pool, cfg, {"reserved": ["reserved"]}) == {
        "metadata": 1,
        "unverified": 2,
        "protected": 1,
    }


def test_measurement_drives_ranking_and_empty_corpus(folder):
    assert build(folder)["groups"] == 0
    for i in range(3):
        write_art(folder / "inbox" / f"{i}.pixelart", i)
    _, pool, _, _ = scan(folder, {})
    signals = lab_signals(
        {
            "strokes": {
                "models": {
                    "model": {
                        "gap_long": {"hits": 0, "total": 10},
                        "gap_short": {"hits": 0, "total": 0},
                    }
                }
            }
        },
        "model",
    )
    assert signals == {"Длинные штрихи": {"hits": 0, "total": 10}}
    table = coverage([], pool, {"topics": ["портрет"]}, signals)
    assert next(t for t in table if t["name"] == "портрет")["train"] == 0
    for i, r in enumerate(pool):
        r["metrics"]["long_density"] = i * 0.1
    rank(folder, [], pool, {}, table, signals)
    assert pool[0]["focus"] == "Длинные штрихи" and pool[0]["priority"] > pool[-1]["priority"]
    with pytest.raises(ValueError, match="No supported"):
        lab_signals({"paired": None}, "bad")
    (folder / vision.WEIGHTS).write_bytes(b"untrusted")
    with pytest.raises(ValueError, match="Unexpected SqueezeNet"):
        build(folder)


def test_review_rename_annotation_batch_validation(folder):
    item = write_art(folder / "inbox" / "a.pixelart", 3)
    rec = scan(folder, {})[1][0]
    key = rec["id"]
    review(folder, {key: "star"})
    annotate(
        folder,
        {
            "id": key,
            "author": "Andy",
            "title": "<img>",
            "source": "own",
            "license": "CC0",
            "era": "1990",
            "tags": "Face, Eye",
        },
    )
    item.rename(folder / "inbox" / "b.pixelart")
    with pytest.raises(ValueError):
        review(folder, {key: "reject", "not-a-hash": "use"})
    assert build(folder)["selection"] == {"train": 1}
    assert "<img>" not in (folder / "curator-data.js").read_text("utf8")
    assert scan(folder, {})[1][0]["tags"] == ["eye", "face"]
    assert json.loads((folder / "feedback.json").read_text()) == {key: "star"}
    with pytest.raises(ValueError):
        annotate(folder, {"id": key, "path": "something"})


@pytest.mark.parametrize("author, admission", [("Test Artist", "train"), ("", "train_by_source")])
def test_topic_labels_survive_fetch_review_and_training_export(
    folder, monkeypatch, author, admission
):
    # Only metadata changes. Use the same four-by-four demo throughout.
    image = (EXAMPLES / "small_demo.png").read_bytes()
    monkeypatch.setattr(sources, "_get", lambda url: image)
    catalog = folder / "catalog.jsonl"
    dump(
        catalog,
        {
            "title": "Demo (NSFW)",
            "url": "https://opengameart.org/sites/default/files/demo-LEWD.png",
            "author": author,
            "source": "https://opengameart.org/content/example",
            "source_group": "Demo series",
            "tags": [" NSFW ", "LeWd", "nsfw"],
        },
    )
    assert sources.fetch(folder, catalog, [], 1)["downloaded"] == 1
    assert build(folder)["selection"] == {}
    report_path = folder / "curator-report.json"
    [marked] = json.loads(report_path.read_text("utf8"))["pool"]
    assert marked["tags"] == ["lewd", "nsfw"] and marked["admission"] == admission
    metadata = {key: marked[key] for key in ("id", "author", "source", "title", "era", "license")}
    metadata["source_group"] = "Demo series"
    dump(folder / "metadata.jsonl", {"path": marked["path"], "author": "Correction"})
    [corrected] = scan(folder, {})[1]
    assert corrected["author"] == "Correction" and corrected["tags"] == marked["tags"]
    (folder / "metadata.jsonl").unlink()
    annotate(folder, {**metadata, "tags": ""})
    build(folder)
    [plain] = json.loads(report_path.read_text("utf8"))["pool"]
    assert plain["tags"] == [] and plain["admission"] == admission
    assert marked["priority"] >= plain["priority"]
    annotate(folder, {**metadata, "tags": "portrait, city"})
    build(folder)
    [control] = json.loads(report_path.read_text("utf8"))["pool"]
    assert marked["priority"] == control["priority"]
    annotate(folder, {**metadata, "tags": "ＮＳＦＷ, lewd"})
    review(folder, {marked["id"]: "use"})
    assert build(folder)["selection"] == {"train": 1}
    draft = folder / "draft/train-additions.jsonl"
    row = json.loads(draft.read_text("utf8"))
    assert row["tags"] == ["lewd", "nsfw"] and row["admission"] == admission
    assert load_manifest_paths(draft) == [
        (folder / "normalized" / (marked["id"] + ".pixelart")).resolve()
    ]
    review(folder, {marked["id"]: "reject"})
    assert build(folder)["selection"] == {} and not draft.read_bytes()


def test_reference_tags_merge_by_path_and_count_each_label_once(folder):
    root = folder.parent
    d = root / "datasets"
    v3 = root / "corpus-v3"
    v3.mkdir()
    write_art(d / "corpus-v3/a.pixelart", 1)
    write_art(d / "corpus-v4/b.pixelart", 2)
    dump(
        v3 / "manifest.json",
        {
            "samples": [
                {"path": "a.pixelart", "category": "sprite", "tags": ["NSFW", 42]},
            ]
        },
    )
    dump(d / "corpus-v4/manifest.jsonl", {"path": "b.pixelart", "tags": ["LEWD"]})
    entries = [
        {"path": "corpus-v3/a.pixelart", "tags": ["nsfw", "LEWD"]},
        {"path": "corpus-v4/b.pixelart", "tags": "malformed"},
    ]
    (d / "train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in entries))
    dump(
        folder / "curator.json",
        {
            "schema_version": 1,
            "train": ["datasets/train.jsonl", "datasets/corpus-v3"],
            "catalogs": ["corpus-v3/manifest.json", "datasets/corpus-v4/manifest.jsonl"],
        },
    )
    summary = build(folder)
    counts = {row["name"]: row["train"] for row in summary["coverage"]}
    assert summary["train"] == 2 and summary["untagged"] == 0
    assert counts["спрайты"] == counts["nsfw"] == 1 and counts["lewd"] == 2
    report = json.loads((folder / "curator-report.json").read_text("utf8"))
    first, second = report["train"]
    assert first["tags"] == ["lewd", "nsfw", "спрайты"] and second["tags"] == ["lewd"]
    annotate(
        folder,
        {
            "id": first["id"],
            "author": "",
            "title": "Demo",
            "source": "",
            "license": "",
            "era": "",
            "tags": "",
        },
    )
    assert build(folder)["untagged"] == 1


def test_fetch_catalogue_hash_and_public_search(folder, monkeypatch):
    data = (EXAMPLES / "small_demo.png").read_bytes()
    url = "https://opengameart.org/sites/default/files/example.png"
    row = {
        "url": url,
        "title": "demo",
        "license": "CC0",
        "source": "test",
        "author": "artist",
        "tags": ["portrait"],
    }
    entries = [
        row,
        {**row, "url": "http://localhost/bad.png"},
        {**row, "url": url.replace("example", "second"), "sha256": "wrong"},
    ]
    path = folder / "catalog.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in entries))
    monkeypatch.setattr(sources, "_get", lambda url: data)
    assert not sources.fetch(folder, path, ["city"], 3)["matched"]
    res = sources.fetch(folder, path, ["PORTRAIT"], 3)
    assert res["downloaded"] == 1 and len(res["errors"]) == 2
    assert sources.fetch(folder, path, [], 3)["downloaded"] == 0
    assert scan(folder, {})[1][0]["sha256"] == hashlib.sha256(data).hexdigest()
    item = {
        "index": 1,
        "title": "File:face",
        "imageinfo": [
            {
                "descriptionurl": "page",
                "url": url,
                "size": 10,
                "mime": "image/png",
                "extmetadata": {
                    "Artist": {"value": "<a>John</a>"},
                    "LicenseShortName": {"value": "CC0"},
                },
            }
        ],
    }
    monkeypatch.setattr(sources, "_get", lambda url: json.dumps({"query": {"pages": [item]}}))
    assert list(sources.commons("face", 1))[0]["author"] == "John"


def test_curator_lab_end_to_end_http(folder, monkeypatch):
    data = (EXAMPLES / "small_demo.png").read_bytes()
    assert add_png(folder, data) == add_png(folder, data)
    with pytest.raises(OSError):
        add_png(folder, b"broken")
    reg = ModelRegistry()
    stats = LabRunner(folder, device="cpu").publish(reg)
    assert not stats.model_forward_calls and (folder / "index.html").read_text("utf8").startswith(
        "<!doctype"
    )
    assert json.loads((folder / "ai_digest.json").read_text("utf8"))["curator"]["accepted"] == 1
    sibling = folder.parent / "lab"
    sibling.mkdir()
    LabRunner(sibling, device="cpu").publish(reg)
    assert "curator" not in json.loads((sibling / "ai_digest.json").read_text("utf8"))
    workspace = LabLiveWorkspace(sibling, device="cpu")
    token = "a" * 48
    with create_lab_http_server(workspace, host="127.0.0.1", port=0, token=token) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def req(route, body=None, auth=True, headers=None):
            conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
            try:
                hdr = {"X-Local-Lab-Token": token} if auth else {}
                conn.request(
                    "GET" if body is None else "POST", route, body, headers=hdr | (headers or {})
                )
                result = conn.getresponse()
                return result.status, result.read()
            finally:
                conn.close()

        try:
            assert req("/curator/", auth=False)[0] == 401
            assert req("/curator/")[0] == 200
            assert req("/curator/images/../feedback.json")[0] == 404
            assert (
                req("/api/curator/build", "{}", headers={"Origin": "https://example.org"})[0] == 403
            )
            key = json.loads((folder / "curator-report.json").read_text("utf8"))["pool"][0]["id"]
            assert req(f"/curator/images/{key}.png")[1].startswith(b"\x89PNG")
            assert req("/api/curator/review", json.dumps({key: "use"}), auth=False)[0] == 401
            assert req("/api/curator/review", json.dumps({key: "invalid"}))[0] == 400
            assert req("/api/curator/review", json.dumps({key: "more"}))[0] == 200
            assert req("/api/curator/upload", data)[0] == 200
            assert json.loads(req("/api/curator/settings", "{}")[1])["daily"] is False
            assert req("/api/curator/settings", '{"daily":"yes"}')[0] == 400
            assert req("/api/curator/collect", '{"url":"https://example.org/"}')[0] == 400
            assert req("/api/curator/collect", '{"automatic":true}', auth=False)[0] == 401
            assert json.loads(req("/api/curator/collect", '{"automatic":true}')[1]) == {
                "skipped": True
            }
            assert json.loads(req("/api/curator/settings", '{"daily":true}')[1])["daily"] is True
            calls = []
            monkeypatch.setattr(
                "pixelarter.curator.harvest.refresh",
                lambda p, automatic: calls.append((p, automatic)),
            )
            server._next_check = 0
            server.service_actions()
            server._collector.join(timeout=3)
            server.service_actions()
            assert calls == [(folder, True)]
            assert req("/api/curator/build", "{}")[0] == 200
            assert b"more" in req("/curator/curator-data.js")[1]
        finally:
            server.shutdown()
            thread.join(timeout=5)


def test_prior_corpora_metadata_and_stage_digest(folder):
    root = folder.parent
    sample = write_art(root / "datasets/corpus-v3/train/pixelart/a.pixelart", 1)
    write_art(root / "datasets/corpus-v4/works/b.pixelart", 3)
    dump(
        root / "datasets/corpus-v4/manifest.jsonl",
        {"path": "works/b.pixelart", "pool": "x68000", "source_repo": "src"},
    )
    (root / "corpus-v3").mkdir()
    dump(
        root / "corpus-v3/manifest.json",
        {
            "sources": [{"id": "team", "listed_author": "A"}],
            "samples": [
                {
                    "path": "train/pixelart/a.pixelart",
                    "source_group": "team",
                    "category": "sprite",
                    "licenses": ["CC0"],
                }
            ],
        },
    )
    merged = root / "datasets/merged"
    merged.mkdir()
    (merged / "all.jsonl").write_text(
        '{"path":"../corpus-v3/train/pixelart/a.pixelart"}\n{"path":"../corpus-v4/works/b.pixelart"}\n'
    )
    (root / "lab-stage86/art").mkdir(parents=True)
    dump(
        root / "lab-stage86/art/ai_digest.json",
        {
            "paired": {
                "leaderboard": [
                    {
                        "alias": "stage86-gaps",
                        "single_pixel": {
                            "authorial_1px_total": 51,
                            "authorial_1px_color_matched": 40,
                        },
                    }
                ]
            },
            "strokes": {"models": {"stage86-gaps": {"gap_short": {"hits": 1, "total": 34}}}},
        },
    )
    dump(
        folder / "curator.json",
        {
            "schema_version": 1,
            "model": "stage86-gaps",
            "lab_digest": "lab-stage86/art/ai_digest.json",
            "train": ["datasets/merged/all.jsonl"],
            "catalogs": ["corpus-v3/manifest.json", "datasets/corpus-v4/manifest.jsonl"],
        },
    )
    summary = build(folder)
    assert summary["train"] == 2 and summary["artists"] == 1 and summary["unknown_authors"] == 1
    assert summary["platforms"] == {"x68000": 1}
    assert summary["signals"]["Одиночные пиксели"]["hits"] == 40
    assert summary["signals"]["Тонкие штрихи"]["total"] == 34
    assert sample.exists()


@pytest.mark.parametrize("legacy", [True, False])
def test_catalog_keeps_same_filename_credits_disjoint(folder, legacy):
    root = folder.parent
    corpus = "corpus-v3" if legacy else "datasets/corpus-v4"
    train = f"datasets/{Path(corpus).name}/train/pixelart"
    protect = f"{corpus}/holdout/pixelart"
    write_art(root / train / "001.pixelart", 10)
    write_art(root / protect / "001.pixelart", 20)
    write_art(folder / "inbox/001.pixelart", 30)
    rows = [
        {"path": "holdout/pixelart/001.pixelart", "artist": "Alice"},
        {"path": "train/pixelart/001.pixelart", "artist": "Bob"},
    ]
    manifest = corpus + ("/manifest.json" if legacy else "/manifest.jsonl")
    if legacy:
        dump(root / manifest, {"samples": rows})
    else:
        (root / manifest).write_text("".join(json.dumps(row) + "\n" for row in rows))
    config = {"catalogs": [manifest], "train": [train], "protect": [protect]}
    ref, pool, _, guard = scan(folder, config)
    assert ref[0]["author"] == "Bob" and not pool[0]["author"]
    assert guard["reserved"] == ["alice"] and not guard["author_overlap"]
    pool[0].update(author_id="alice", source="x", license="CC0", rating="use")
    assert plan(ref, pool, config, guard) == {"protected": 1}


def test_local_vision_features_match_torchvision():
    import torch
    from torchvision.models import squeezenet1_1

    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(23)
        model = squeezenet1_1(weights=None).eval()
        batch = torch.rand(2, 3, 112, 112)
        actual = vision._pool(batch, model.state_dict())
        torch.testing.assert_close(actual, model.features(batch).mean(dim=(2, 3)), rtol=0, atol=0)


def test_reviewed_original_survives_earlier_sorting_batch(folder):
    from pixelarter.formats.pixelart import load_pixelart

    original = write_art(folder / "inbox" / "batch-ffff" / "one.pixelart", 21)
    dump(
        original.parent / "sources.jsonl", {"path": original.name, "author": "C.", "source": "Test"}
    )
    build(folder)
    [row] = json.loads((folder / "curator-picks.json").read_text("utf8"))
    review(folder, {row["id"]: "star"})
    assert build(folder)["selection"] == {"train": 1}
    art = load_pixelart(original)
    art.indices = art.indices[:, ::-1]
    other = folder / "inbox" / "batch-0000"
    other.mkdir()
    save_pixelart(art, other / "mirror.pixelart")
    # A different file can also carry identical logical pixels with missing credits.
    shutil.copy(original, other / "same.pixelart")
    assert build(folder)["selection"] == {"train": 1}
    [kept] = json.loads((folder / "curator-report.json").read_text("utf8"))["pool"]
    assert kept["id"] == row["id"] and kept["path"] == row["path"]
    review(folder, {row["id"]: "reject"})
    assert not build(folder)["shortlist"]


def test_protected_group_blocks_uncredited_variants_even_with_different_pixels(folder):
    hold = write_art(folder.parent / "datasets/holdout" / "ref.pixelart", 42)
    write_art(folder / "inbox" / "a.pixelart", 3)
    write_art(folder / "inbox" / "b.pixelart", 4)
    write_art(folder / "inbox" / "c.pixelart", 5)
    before = hold.read_bytes()
    source = "https://example.org/packs/tiles"
    rows = [
        {"path": "datasets/holdout/ref.pixelart", "source": source, "source_group": "Tiles"},
        {"path": "a.pixelart", "source": "Local Archive", "source_group": "TILES"},
        {"path": "b.pixelart", "source": source + "?page=1", "source_group": "Another label"},
        {"path": "c.pixelart", "source": "https://example.org/other"},
    ]
    (folder / "metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    dump(folder / "curator.json", {"schema_version": 1, "protect": ["datasets/holdout"]})
    initial = build(folder)
    assert initial["admission"] == {"protected_source": 2, "train_by_source": 1}
    review(folder, {r["id"]: "more" for r in initial["shortlist"]})
    assert build(folder)["selection"] == {"protected_source": 2, "train": 1}
    assert hold.read_bytes() == before
