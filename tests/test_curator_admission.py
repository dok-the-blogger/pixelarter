"""Draft selection by credited contributor or, for training only, documented provenance."""

import json
from pathlib import Path

import pytest

from pixelarter.curator.build import annotate, build, review
from pixelarter.curator.provenance import source_group
from pixelarter.curator.ranking import plan


def candidate(artist="", source="https://example.org/project/forest", **kwargs):
    return {"author_id": artist, "source": source, "rating": "use", **kwargs}


def decide(rows, train=(), reserved=(), **options):
    return plan(train, rows, options, {"reserved": reserved})


def test_games_match_across_platforms_regions_and_existing_training_catalog():
    earlier = candidate(
        "anna", "libretro-thumbnails/Sharp_-_X68000", source_file="Named_Snaps/Sky (Japan).png"
    )
    usa = candidate(feed="gb", group=" SKy (USA)", rating="more")
    jp = candidate(feed="gg", group="sky", rating="star")
    separate = candidate(feed="ngc", group="sky 2")
    assert {source_group(r) for r in (earlier, usa, jp)} == {"game:sky"}
    assert decide([usa, jp, separate], max_per_source_group=1, unseen_fraction=1) == {
        "train": 2,
        "source_quota": 1,
    }
    assert usa["decision"] == "source_quota" and jp["decision"] == "train"
    assert not jp["author_id"] and jp["admission"] == "train_by_source"
    named = candidate("new", feed="gb", group="sky")
    assert decide([named], [earlier], unseen_authors=["new"]) == {"unverified": 1}


def test_unsigned_project_quota_is_stable_and_independent_of_author_quota():
    url = "https://github.com/Org/Fonts/blob/"
    first = candidate(source=url + "aaa/first.png", feed="fonts", group="fonts/first.png")
    second = candidate(source=url + "bbb/second.png", feed="fonts", group="fonts/second.png")
    artist = candidate("project:org/fonts", url + "aaa/third.png")
    rows = [first, second, artist]
    assert decide(rows, max_per_author=1) == {"train": 2, "source_quota": 1}
    assert first["source_group"] == second["source_group"] == "project:org/fonts"
    assert artist["decision"] == "train"
    assert decide(rows, max_per_author=1, max_per_source_group=2, limit=2) == {
        "train": 2,
        "quota": 1,
    }
    with pytest.raises(ValueError, match="limits"):
        decide(rows, max_per_source_group=0)


@pytest.mark.parametrize(
    "source", ["", " ", "unknown", "?", "—", "https://example.org/", "local.png"]
)
def test_missing_provenance_cannot_use_filename_or_platform(source):
    row = candidate(source=source, platform="Game Boy", title="An RPG", source_file="local.png")
    assert decide([row], unseen_fraction=1) == {"metadata": 1}
    assert decide([candidate(source="", source_group="Game:Sky")]) == {"metadata": 1}


def test_unknown_does_not_create_an_author_or_bypass_protection():
    anonymous = candidate("unknown", source="Archive", source_group=" Collection: Fonts ")
    assert decide([anonymous], unseen_fraction=1) == {"train": 1}
    assert anonymous["admission"] == "train_by_source"
    assert decide([candidate("a", contributors=["a", "b"])], reserved=["b"]) == {"protected": 1}
    assert decide([candidate("a, unknown", contributors=["a", "unknown"])]) == {"unverified": 1}


@pytest.mark.parametrize("reverse", [False, True])
def test_draft_itself_cannot_leak_into_unseen(reverse):
    test = candidate("test", source="https://example.org/artist/art")
    other = candidate()
    rows = [test, other]
    if reverse:
        rows.reverse()
    assert decide(rows, unseen_authors=["test"]) == {"train": 1, "unverified": 1}
    assert test["decision"] == "unverified"
    other["rating"] = "reject"
    assert decide(rows, unseen_authors=["test"]) == {"unseen": 1}
    assert "decision" not in other
    assert decide(rows, train=[candidate()], unseen_authors=["test"]) == {"unverified": 1}
    other.update(author_id="kim", rating="star", source=test["source"] + "?view=full")
    assert decide(rows, unseen_authors=["test"]) == {"unverified": 1, "train": 1}


def test_annotated_local_work_draft_roundtrip(tmp_path):
    folder = tmp_path / "curator"
    (folder / "inbox").mkdir(parents=True)
    (folder / "curator.json").write_text('{"schema_version":1,"unseen_fraction":1}')
    (folder / "inbox" / "sample.png").write_bytes(
        (Path(__file__).parents[1] / "examples" / "small_demo.png").read_bytes()
    )
    [pick] = build(folder)["shortlist"]
    key = pick["id"]
    record = {
        "id": key,
        "title": "Forest",
        "author": "",
        "source": "Artist archive",
        "source_group": "project:Forest",
        "license": "",
        "tags": "",
        "era": "",
    }
    annotate(folder, record)
    result = build(folder)
    assert not result["selection"] and result["train_by_source"]["eligible"] == 1
    review(folder, {key: "use"})
    result = build(folder)
    assert result["selection"] == {"train": 1} and result["train_by_source"]["selected"] == 1
    draft = folder / "draft" / "train-additions.jsonl"
    unseen = folder / "draft" / "calib-unseen.jsonl"
    row = json.loads(draft.read_text("utf8"))
    assert not row["author_id"] and not row["contributors"] and not row["author"]
    assert row["source_group"] == "project:forest" and row["admission"] == "train_by_source"
    assert row["source"] == "Artist archive" and not row["license"] and not unseen.read_bytes()
    annotate(folder, dict(record, author="Reed"))
    assert build(folder)["selection"] == {"unseen": 1}
    assert not draft.read_bytes() and json.loads(unseen.read_text("utf8"))["author_id"] == "reed"
    review(folder, {key: None})
    assert not build(folder)["selection"] and not unseen.read_bytes()


def test_only_allocated_training_groups_block_unseen():
    selected = candidate("alice", "https://example.org/a", rating="star")
    excess = candidate("alice", "https://example.org/b")
    held = candidate("bob", "https://example.org/b")
    rows = [selected, excess, held]
    assert decide(rows, unseen_authors=["bob"], max_per_author=1) == {
        "train": 1,
        "quota": 1,
        "unseen": 1,
    }
    assert held["decision"] == "unseen" and excess["decision"] == "quota"
    # A global limit can keep the training row out as well.
    assert decide([held, excess], unseen_authors=["bob"], limit=1) == {"unseen": 1, "quota": 1}
    assert decide(rows, unseen_authors=["bob"], max_per_author=2) == {"train": 2, "unverified": 1}


def test_refilling_after_conflict_rechecks_newly_selected_groups():
    first = candidate("a", "https://example.org/first", rating="star")
    second = candidate("b", "https://example.org/second", rating="star")
    x = candidate("x", first["source"])
    y = candidate("y", second["source"])
    z = candidate("z", "https://example.org/third")
    # Initially x displaces a. Freeing that slot lets y displace b, then z fits.
    out = decide([first, second, x, y, z], unseen_authors=["a", "b", "z"], limit=3)
    assert out == {"train": 2, "unverified": 2, "unseen": 1}
    assert z["decision"] == "unseen"


def test_auto_strict_pass_off_by_default_and_strictly_filters_unrated_candidates():
    from pixelarter.curator.ranking import is_strict_auto_candidate

    manual = candidate(
        "alice",
        "https://example.org/a",
        rating="use",
        native=True,
        structure={"verdict": "review"},
        priority=10.0,
        id="0" * 64,
    )
    auto_ok = candidate(
        "bob",
        "https://example.org/b",
        rating=None,
        native=True,
        structure={"verdict": "pass"},
        priority=80.0,
        id="1" * 64,
    )
    auto_review = candidate(
        "carol",
        "https://example.org/c",
        rating=None,
        native=True,
        structure={"verdict": "review"},
        priority=95.0,
        id="2" * 64,
    )
    auto_non_native = candidate(
        "dave",
        "https://example.org/d",
        rating=None,
        native=False,
        structure={"verdict": "pass"},
        priority=99.0,
        id="3" * 64,
    )
    auto_rejected = candidate(
        "eve",
        "https://example.org/e",
        rating="reject",
        native=True,
        structure={"verdict": "pass"},
        priority=99.0,
        id="4" * 64,
    )
    auto_unseen = candidate(
        "frank",
        "https://example.org/f",
        rating=None,
        native=True,
        structure={"verdict": "pass"},
        priority=99.0,
        id="5" * 64,
    )
    rows = [manual, auto_ok, auto_review, auto_non_native, auto_rejected, auto_unseen]

    # Default: only manual votes are selected.
    assert decide(rows, unseen_authors=["frank"]) == {"train": 1}
    assert manual["decision"] == "train" and manual["selection_mode"] == "manual"
    assert "decision" not in auto_ok

    # Opt-in auto_strict_pass: includes only unrated 1x native structure=='pass' train candidates.
    out = decide(rows, unseen_authors=["frank"], auto_strict_pass=True)
    assert out == {"train": 2}
    assert manual["decision"] == "train" and manual["selection_mode"] == "manual"
    assert auto_ok["decision"] == "train" and auto_ok["selection_mode"] == "auto_strict_pass"
    assert is_strict_auto_candidate(auto_ok) is True
    for skipped in (auto_review, auto_non_native, auto_rejected, auto_unseen):
        assert "decision" not in skipped
        assert is_strict_auto_candidate(skipped) is False


def test_auto_strict_pass_respects_manual_priority_and_feed_caps():
    manual_low_prio = candidate(
        "manual_artist",
        "https://example.org/m",
        rating="use",
        native=True,
        structure={"verdict": "pass"},
        priority=5.0,
        id="a" * 64,
    )
    lpc_rows = [
        candidate(
            f"lpc_{i}",
            f"https://example.org/lpc/{i}",
            feed="lpc",
            rating=None,
            native=True,
            structure={"verdict": "pass"},
            priority=90.0 - i,
            id=f"{i:064x}",
        )
        for i in range(4)
    ]
    pmd_row = candidate(
        "pmd_artist",
        "https://example.org/pmd/1",
        feed="pmd",
        rating=None,
        native=True,
        structure={"verdict": "pass"},
        priority=50.0,
        id="f" * 64,
    )
    rows = [manual_low_prio, *lpc_rows, pmd_row]
    out = decide(rows, auto_strict_pass=True, feed_caps={"lpc": 2}, limit=4)
    assert out == {"train": 4, "feed_quota": 2}
    assert manual_low_prio["selection_mode"] == "manual"
    assert sum(r["decision"] == "train" for r in lpc_rows) == 2
    assert sum(r["decision"] == "feed_quota" for r in lpc_rows) == 2
    assert pmd_row["decision"] == "train" and pmd_row["selection_mode"] == "auto_strict_pass"

    with pytest.raises(ValueError, match="limits"):
        decide(rows, auto_strict_pass=True, feed_caps={"lpc": 0})


def test_auto_strict_pass_roundtrip_via_build_and_cli_feed_caps(tmp_path):
    from PIL import Image

    from pixelarter.curator.__main__ import parse_feed_caps

    assert parse_feed_caps(["LPC=25", "demozoo=100"]) == {"lpc": 25, "demozoo": 100}
    with pytest.raises(ValueError):
        parse_feed_caps(["lpc=0"])
    with pytest.raises(ValueError):
        parse_feed_caps(["bad_format"])

    folder = tmp_path / "curator"
    (folder / "inbox").mkdir(parents=True)
    (folder / "curator.json").write_text('{"schema_version":1,"unseen_fraction":0}')
    # One crisp 1x structured scene (verdict=='pass') + one tiny demo ('review').
    scene = Image.new("RGB", (64, 64), (24, 32, 48))
    px = scene.load()
    for y in range(64):
        for x in range(64):
            if 10 <= x < 54 and 10 <= y < 54:
                px[x, y] = (220, 180, 120)
            if x in (10, 53) and 10 <= y < 54:
                px[x, y] = (20, 20, 20)
            if y in (10, 53) and 10 <= x < 54:
                px[x, y] = (20, 20, 20)
            if 20 <= x < 44 and 22 <= y < 30 and (x + y) % 2 == 0:
                px[x, y] = (140, 70, 50)
            if 24 <= x < 40 and 38 <= y < 44:
                px[x, y] = (60, 110, 180)
    scene.save(folder / "inbox" / "crisp_scene.png")
    (folder / "inbox" / "small_demo.png").write_bytes(
        (Path(__file__).parents[1] / "examples" / "small_demo.png").read_bytes()
    )

    build(folder)
    report = json.loads((folder / "curator-report.json").read_text("utf-8"))
    by_title = {r["title"]: r for r in report["pool"]}
    crisp_id = by_title["crisp_scene"]["id"]
    review_id = by_title["small_demo"]["id"]
    assert by_title["crisp_scene"]["structure"]["verdict"] == "pass"
    assert by_title["small_demo"]["structure"]["verdict"] == "review"

    for key, title in ((crisp_id, "Crisp"), (review_id, "Small")):
        annotate(
            folder,
            {
                "id": key,
                "title": title,
                "author": "Reed",
                "source": f"https://example.org/artist/{title.lower()}",
                "source_group": f"project:{title}",
                "license": "CC-BY-4.0",
                "tags": "портреты",
                "era": "",
            },
        )

    # Default build keeps unrated works out of draft/train-additions.jsonl.
    default_summary = build(folder)
    assert not default_summary["selection"]
    assert default_summary["auto_strict_pass"]["enabled"] is False
    assert default_summary["auto_strict_pass"]["eligible"] == 1
    assert not (folder / "draft" / "train-additions.jsonl").read_bytes()

    # Opt-in build exports only the structure=='pass' work, without mutating curator.json.
    auto_summary = build(folder, auto_strict_pass=True, limit=500, feed_caps={"lpc": 25})
    assert auto_summary["selection"] == {"train": 1}
    assert auto_summary["auto_strict_pass"] == {
        "enabled": True,
        "eligible": 1,
        "selected": 1,
        "manual_selected": 0,
        "feed_caps": {"lpc": 25},
    }
    row = json.loads((folder / "draft" / "train-additions.jsonl").read_text("utf-8"))
    assert row["pixel_sha256"] == crisp_id
    assert row["selection_mode"] == "auto_strict_pass"
    assert json.loads((folder / "curator.json").read_text("utf-8")) == {
        "schema_version": 1,
        "unseen_fraction": 0,
    }
