"""Compile a local Curator gallery. Nothing here mutates train, holdouts or a model."""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import Counter
from importlib.resources import files
from pathlib import Path

from pixelarter.curator.library import inside, scan
from pixelarter.curator.ranking import (
    RATINGS,
    coverage,
    is_native_dither_candidate,
    is_strict_auto_candidate,
    lab_signals,
    plan,
    rank,
)
from pixelarter.curator.structure import NOTES
from pixelarter.lab.registry import atomic_write_json, atomic_write_text

LOCK = threading.RLock()
ID = re.compile(r"[0-9a-f]{64}")


def _read(path):
    return json.loads(path.read_text("utf-8-sig"))


def template():
    return files("pixelarter.lab").joinpath("templates/curator.html").read_text(encoding="utf-8")


def votes(folder):
    path = inside(folder, folder / "feedback.json")
    data = _read(path) if path.exists() else {}
    if not isinstance(data, dict) or any(
        not ID.fullmatch(k) or v not in RATINGS for k, v in data.items()
    ):
        raise ValueError("Invalid feedback")
    return data


def review(folder, changes):
    """Merge decisions by logical pixel hash so renaming an image cannot lose a vote."""
    if not isinstance(changes, dict) or not changes:
        raise ValueError("Expected decisions by pixel hash")
    with LOCK:
        data = votes(folder)
        for key, value in changes.items():
            if not ID.fullmatch(key) or not (folder / "images" / (key + ".png")).is_file():
                raise ValueError("Unknown artwork")
            if value is None:
                data.pop(key, None)
            elif isinstance(value, str) and value in RATINGS:
                data[key] = value
            else:
                raise ValueError("Unknown rating")
        atomic_write_json(folder / "feedback.json", data)
        return data


def annotate(folder, change):
    """Keep credits separate from the vendor manifest and independent of file names."""
    fields = {"title", "author", "source", "license", "era", "tags"}
    if "source_group" in change:
        fields.add("source_group")
    key = change.get("id")
    if (
        not isinstance(key, str)
        or not ID.fullmatch(key)
        or not (folder / "images" / (key + ".png")).is_file()
    ):
        raise ValueError("Unknown artwork")
    if set(change) != fields | {"id"} or not all(
        isinstance(change[k], str) and len(change[k]) <= 1000 for k in fields
    ):
        raise ValueError("Invalid artwork metadata")
    with LOCK:
        path = inside(folder, folder / "annotations.json")
        data = _read(path) if path.is_file() else {}
        data[key] = {k: change[k].strip() for k in fields}
        data[key]["tags"] = [s.strip() for s in change["tags"].split(",") if s.strip()]
        atomic_write_json(path, data)
        return data[key]


def add_png(folder, content):
    from io import BytesIO

    from PIL import Image

    from pixelarter.curator.profiles import MAX_PIXELS

    with Image.open(BytesIO(content)) as im:
        if im.format != "PNG" or im.width * im.height > MAX_PIXELS or im.n_frames != 1:
            raise ValueError("Expected one PNG, up to 16 megapixels")
        im.verify()
    key = hashlib.sha256(content).hexdigest()
    path = inside(folder, folder / "inbox" / (key + ".png"))
    with LOCK:
        if not path.exists():
            with path.open("xb") as handle:
                handle.write(content)
    return key


def _publish_draft(folder, pool):
    """Relative paths are directly readable by pixelarter.data.corpus."""
    for split, filename in (("train", "train-additions"), ("unseen", "calib-unseen")):
        entries = []
        for row in pool:
            if row.get("decision") == split:
                fields = {
                    k: row[k]
                    for k in (
                        "author",
                        "author_id",
                        "contributors",
                        "admission",
                        "source_group",
                        "origin",
                        "feed",
                        "revision",
                        "source_file",
                        "credit_file",
                        "source",
                        "license",
                        "cleared",
                        "rating",
                        "sha256",
                        "tags",
                        "era",
                        "url",
                    )
                }
                fields.update(
                    path=f"../normalized/{row['id']}.pixelart", pixel_sha256=row["id"], split=split
                )
                if row.get("selection_mode"):
                    fields["selection_mode"] = row["selection_mode"]
                entries.append(json.dumps(fields, ensure_ascii=False))
        atomic_write_text(
            folder / "draft" / (filename + ".jsonl"), "".join(s + "\n" for s in entries)
        )


def _lab(folder, config):
    if not config.get("lab_digest"):
        return {}
    source = inside(folder.parent, folder.parent / config["lab_digest"])
    if source.name != "ai_digest.json" or not source.relative_to(folder.parent).parts[0].startswith(
        "lab"
    ):
        raise ValueError("Expected a Lab digest")
    return lab_signals(_read(source), config["model"])


def _breakdown(train, pool, skipped):
    def entry(name):
        return {
            "name": name,
            "files": 0,
            "passed": 0,
            "credited": 0,
            "long": 0,
            "internal": 0,
            "faded": 0,
            "spaced": 0,
            "openings": 0,
            "bars": 0,
            "trace_works": 0,
        }

    counts = {}
    for row in [*train, *pool, *skipped]:
        if row.get("role") == "train":
            parts = Path(row["path"]).parts
            group = parts[1] if parts[0] == "datasets" and len(parts) > 2 else parts[0]
            split = "train"
        else:
            split = "pool"
            group = row.get("platform") or (
                "OpenGameArt"
                if row.get("source", "").startswith("https://opengameart.org/")
                else "Локальные"
            )
        r = counts.setdefault((split, group), dict(entry(group), split=split))
        r["files"] += 1
        if row.get("reason"):
            continue
        r["passed"] += 1
        r["credited"] += bool(row.get("author_id"))
        m = row["metrics"]
        r["long"] += sum(m["gaps"][2:])
        r["internal"] += m["long_interior"]
        r["faded"] += m["trace75"]
        r["spaced"] += m["separated"]
        r["trace_works"] += bool(m["separated"])
        r["openings"] += m["openings"]
        r["bars"] += m["crossbars"]
    return [counts[k] for k in sorted(counts)]


def _demozoo_stats(pool, skipped):
    passed = [r for r in pool if r.get("feed") == "demozoo"]
    excluded = [r for r in skipped if r.get("feed") == "demozoo"]
    return {
        "input": len(passed) + len(excluded),
        "accepted": len(passed),
        "artists": len({a for r in passed for a in r["contributors"]}),
        "review": sum(r["structure"]["verdict"] == "review" for r in passed),
        "stages": sum(r.get("stages", 0) for r in passed + excluded),
        "reasons": dict(Counter(r["reason"] for r in excluded)),
    }


def _summary(train, pool, skipped, config, guard, signals, feedback, table, stats, selection):
    authors = Counter(r["author_id"] for r in train if r["author_id"])
    by_source = [r for r in pool if r["admission"] == "train_by_source"]
    cap = int(config.get("max_per_source_group", config.get("max_per_author", 8)))
    groups = {r["source_group"] for r in by_source}
    return {
        "profile_version": 4,
        "structure": {
            "review": sum(r["structure"]["verdict"] == "review" for r in pool),
            "rejected": sum(r["reason"] == "random_texture" for r in skipped),
            "retained_by_rating": sum(bool(r["structure"].get("retained_by_rating")) for r in pool),
            "notes": NOTES,
        },
        "admission": dict(Counter(r["admission"] for r in pool)),
        "train_by_source": {
            "eligible": len(by_source),
            "groups": len(groups),
            "cap": cap,
            "spaced": sum(r["metrics"]["separated"] for r in by_source),
            "selected": sum(r.get("decision") == "train" for r in by_source),
            "shortlisted": sum("pick" in r for r in by_source),
        },
        "auto_strict_pass": {
            "enabled": bool(config.get("auto_strict_pass", False)),
            "eligible": sum(
                is_strict_auto_candidate(
                    r, allow_native_dither=bool(config.get("allow_native_dither", False))
                )
                for r in pool
            ),
            "selected": sum(
                r.get("decision") == "train"
                and r.get("selection_mode") in ("auto_strict_pass", "auto_native_dither")
                for r in pool
            ),
            "manual_selected": sum(
                r.get("decision") == "train" and r.get("selection_mode") == "manual" for r in pool
            ),
            "feed_caps": dict(config.get("feed_caps") or {}),
        },
        "native_dither_amnesty": {
            "enabled": bool(config.get("allow_native_dither", False)),
            "eligible": sum(is_native_dither_candidate(r) for r in pool),
            "selected": sum(
                r.get("decision") == "train" and r.get("selection_mode") == "auto_native_dither"
                for r in pool
            ),
        },
        "breakdown": _breakdown(train, pool, skipped),
        "demozoo": _demozoo_stats(pool, skipped),
        "pool_credits": len({r["author_id"] for r in pool if r["author_id"]}),
        "new_credits": len({r["author_id"] for r in pool if r["author_id"]} - set(authors)),
        "shortlist": [
            {"id": r["id"], "title": r["title"], "why": r["pick_reason"]}
            for r in sorted(pool, key=lambda x: x.get("pick", 999))
            if "pick" in r
        ],
        "train": len(train),
        "artists": len(authors),
        "unknown_authors": sum(not r["author_id"] for r in train),
        "untagged": sum(not r["tags"] for r in train),
        "non_native": sum(not r["native"] for r in train),
        "platforms": dict(Counter(r["platform"] for r in train if r["platform"])),
        "eras": dict(Counter(r["era"] for r in train if r["era"])),
        "input": len(pool) + len(skipped),
        "accepted": len(pool),
        "reasons": dict(Counter(r["reason"] for r in skipped)),
        "model": config.get("model"),
        "signals": signals,
        "target": config.get("target_per_topic", 12),
        "ratings": len(feedback),
        "coverage": table,
        "selection": selection,
        **guard,
        **stats,
    }


def build(
    folder: Path,
    *,
    auto_strict_pass: bool | None = None,
    allow_native_dither: bool | None = None,
    limit: int | None = None,
    feed_caps: dict[str, int] | None = None,
):
    with LOCK:
        return _build(
            folder.resolve(),
            auto_strict_pass=auto_strict_pass,
            allow_native_dither=allow_native_dither,
            limit=limit,
            feed_caps=feed_caps,
        )


def _build(
    folder,
    *,
    auto_strict_pass: bool | None = None,
    allow_native_dither: bool | None = None,
    limit: int | None = None,
    feed_caps: dict[str, int] | None = None,
):
    config = dict(_read(inside(folder, folder / "curator.json")))
    if auto_strict_pass is not None:
        config["auto_strict_pass"] = bool(auto_strict_pass)
    if allow_native_dither is not None:
        config["allow_native_dither"] = bool(allow_native_dither)
    if limit is not None:
        config["limit"] = int(limit)
    if feed_caps is not None:
        merged_caps = dict(config.get("feed_caps") or {})
        merged_caps.update(feed_caps)
        config["feed_caps"] = merged_caps
    if config.get("schema_version") != 1:
        raise ValueError("Expected Curator config v1")
    for sub in ("inbox", "cache", "images", "normalized", "draft"):
        inside(folder, folder / sub)
    signals = _lab(folder, config)
    feedback = votes(folder)
    train, pool, skipped, guard = scan(folder, config, feedback)
    for r in train + pool:
        r["rating"] = feedback.get(r["id"])
    table = coverage(train, pool, config, signals)
    stats = rank(folder, train, pool, feedback, table, signals)
    selection = plan(train, pool, config, guard)
    summary = _summary(
        train, pool, skipped, config, guard, signals, feedback, table, stats, selection
    )
    receipt = inside(folder, folder / "last-harvest.json")
    summary["last_batch"] = _read(receipt).get("batch") if receipt.is_file() else None
    for r in train + pool:
        r.pop("layout", None)
    report = {
        "schema_version": 1,
        "summary": summary,
        "pool": pool,
        "train": train,
        "skipped": skipped,
        "votes": feedback,
    }
    _publish_draft(folder, pool)
    picks = sorted((r for r in pool if "pick" in r), key=lambda r: r["pick"])
    atomic_write_json(inside(folder, folder / "curator-picks.json"), picks)
    atomic_write_json(inside(folder, folder / "curator-summary.json"), summary)
    atomic_write_json(folder / "curator-report.json", report)
    js = json.dumps(report, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    atomic_write_text(folder / "curator-data.js", "window.CURATOR=" + js + ";\n")
    atomic_write_text(folder / "curator.html", template())
    return summary
