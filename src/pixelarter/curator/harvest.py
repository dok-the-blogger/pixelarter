"""Incremental discovery and downloads for private curation. No training or promotion."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
import tempfile
import threading
import time
import uuid
from collections import Counter, deque
from pathlib import Path

from PIL import Image

from pixelarter.curator import demozoo
from pixelarter.curator.build import LOCK, build
from pixelarter.curator.feeds import FEEDS, GitHub, catalog, complete_credit, image
from pixelarter.curator.library import inside, source_rows
from pixelarter.curator.profiles import MAX_PIXELS
from pixelarter.curator.provenance import canonical
from pixelarter.curator.sources import MAX_BYTES
from pixelarter.lab.registry import atomic_write_json

COLLECT_LOCK = threading.RLock()
MAX_BATCH = 1000
MAX_TOTAL_BYTES = 64 * 1024 * 1024
SOURCE_ERRORS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    csv.Error,
    SyntaxError,
    Image.DecompressionBombError,
)


def _check(data):
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Oversize or empty file")
    with Image.open(io.BytesIO(data)) as im:
        if im.format != "PNG" or im.width * im.height > MAX_PIXELS or im.n_frames != 1:
            raise ValueError("Expected a single PNG up to 16 MP")
        im.verify()


def _index(folder, key, repo):
    cache = inside(folder, folder / "cache" / "feeds-v1" / (key + ".json"))
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists() and isinstance(repo, GitHub):
        saved = json.loads(cache.read_text("utf8"))
        if saved["revision"] == repo.revision:
            return saved["rows"]
    rows = list(catalog(key, repo))
    atomic_write_json(cache, {"revision": repo.revision, "rows": rows})
    return rows


def _order(rows, seen, needs, retries=None):
    # Fewer failures first, so broken items rotate behind fresh records. A new
    # revision resets these counts. Transient failures remain eligible for retry.
    attempts = retries or {}

    def priority(row):
        gap = max((needs.get(canonical(t), 0) for t in row.get("tags", [])), default=0)
        return attempts.get(row["origin"], 0), -gap, hashlib.sha256(row["origin"].encode()).digest()

    return deque(sorted((r for r in rows if r["origin"] not in seen), key=priority))


def _prepare(folder, keys, factory, saved):
    seen, hashes = set(), set()
    for r in source_rows(folder):
        seen.update((r.get("origin"), r.get("url")))
        hashes.add(r.get("sha256"))
    report = inside(folder, folder / "curator-report.json")
    coverage = (
        json.loads(report.read_text("utf8"))["summary"]["coverage"] if report.exists() else []
    )
    needs = {canonical(r["name"]): r["need"] for r in coverage}
    feeds, queues, errors = {}, {}, []
    for key in dict.fromkeys(keys):
        try:
            repo = factory(key)
            rows = _index(folder, key, repo)
            feeds[key] = repo
            if saved.get(key, {}).get("revision") != repo.revision:
                saved[key] = {"revision": repo.revision, "duplicates": {}, "credits": {}}
            # A removed original may be acquired again, even at the same revision.
            duplicates = {k for k, sha in saved[key]["duplicates"].items() if sha in hashes}
            queues[key] = _order(
                rows, seen | duplicates, needs, saved[key].setdefault("retries", {})
            )
        except SOURCE_ERRORS as exc:
            errors.append({"feed": key, "error": type(exc).__name__})
    # Each round gives smaller collections a place even in a large archive.
    schedule = deque(k for i in range(1, 5) for k in queues if FEEDS[k].weight >= i)
    return schedule, queues, feeds, errors, seen, hashes


def _fill_credit(key, row, repo, credits):
    if key == "pmd":
        if row["origin"] not in credits:
            complete_credit(repo, row)
            credits[row["origin"]] = {k: row[k] for k in ("author", "license", "credit_file")}
        else:
            row.update(credits[row["origin"]])


def _download(temp, limit, saved, prepared, budget, attempts):
    schedule, queues, feeds, errors, seen, hashes = prepared
    stats = Counter()
    cap = max(2, limit // 35) if len(queues) > 1 else limit
    accepted, authors, failures = [], Counter(), Counter()
    size = 0
    while schedule and len(accepted) < limit and stats["attempted"] < attempts:
        key = schedule.popleft()
        if not queues[key] or failures[key] >= 3:
            continue
        schedule.append(key)
        row = queues[key].popleft()
        if row["origin"] in seen or row["url"] in seen:
            continue
        try:
            counted = key == "pmd" and row["origin"] not in saved[key]["credits"]
            stats["attempted"] += int(counted)
            _fill_credit(key, row, feeds[key], saved[key]["credits"])
            credit = canonical(row.get("author"))
            if credit and authors[credit] >= cap:
                stats["deferred"] += 1
                continue
            stats["attempted"] += int(not counted)
            data = image(feeds[key], row)
            _check(data)
        except SOURCE_ERRORS as exc:
            failures[key] += 1
            retries = saved[key]["retries"]
            retries[row["origin"]] = retries.get(row["origin"], 0) + 1
            errors.append({"feed": key, "error": type(exc).__name__, "file": row["source_file"]})
            continue
        saved[key]["retries"].pop(row["origin"], None)
        sha = hashlib.sha256(data).hexdigest()
        seen.add(row["origin"])
        if sha in hashes:
            saved[key]["duplicates"][row["origin"]] = sha
            stats["duplicate_files"] += 1
            continue
        if size + len(data) > budget:
            stats["byte_limit"] = 1
            break
        size += len(data)
        hashes.add(sha)
        if credit:
            authors[credit] += 1
        name = sha + ".png"
        (temp / name).write_bytes(data)
        accepted.append(dict(row, path=name, sha256=sha))
    return accepted, {
        "bytes": size,
        "authors": len(authors),
        "errors": errors,
        **stats,
    }


def _collect(folder, limit, keys, factory):
    if type(limit) is not int or not 1 <= limit <= MAX_BATCH:
        raise ValueError("Expected 1–1000 new files")
    if not keys or not set(keys) <= (FEEDS.keys() | {"demozoo"}):
        raise ValueError("Unknown or empty feed list")
    inbox = inside(folder, folder / "inbox")
    inbox.mkdir(exist_ok=True)
    history = inside(folder, folder / "cache" / "feeds-v1" / "history.json")
    saved = json.loads(history.read_text("utf8")) if history.is_file() else {}
    history.parent.mkdir(parents=True, exist_ok=True)
    github_keys = [k for k in keys if k != "demozoo"]
    prepared = _prepare(folder, github_keys, factory, saved)
    batch = "batch-" + uuid.uuid4().hex[:12]
    temp = Path(tempfile.mkdtemp(prefix="curator-", dir=folder))
    try:
        accepted, extra = [], Counter()
        if "demozoo" in keys:
            _, _, _, errors, seen, hashes = prepared
            slots = min(limit, 4) if github_keys else limit
            accepted, extra = demozoo.acquire(
                folder, temp, slots, saved, seen, hashes, errors, MAX_TOTAL_BYTES
            )
        remaining = MAX_TOTAL_BYTES - extra["bytes"] - extra["stage_bytes"]
        more, stats = _download(
            temp, limit - len(accepted), saved, prepared, remaining, limit * 2 - extra["attempted"]
        )
        accepted.extend(more)
        for key, n in extra.items():
            stats[key] = stats.get(key, 0) + n
        if accepted:
            (temp / "sources.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in accepted), encoding="utf8"
            )
            with LOCK:
                temp.rename(inbox / batch)
        atomic_write_json(history, saved)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    return {
        "batch": batch if accepted else None,
        "completed": int(time.time()),
        "downloaded": len(accepted),
        "by_source": dict(Counter(r["feed"] for r in accepted)),
        **stats,
    }


def collect(folder: Path, limit=24, keys=None, *, factory=GitHub):
    with COLLECT_LOCK:
        folder = folder.resolve()
        if keys is None:
            keys = list(FEEDS)
            if demozoo.catalog_path(folder).is_file():
                keys.append("demozoo")
        result = _collect(folder, limit, keys, factory)
        atomic_write_json(inside(folder, folder / "last-harvest.json"), result)
        return result


def settings(folder):
    path = inside(folder, folder / "harvest.json")
    config = json.loads(path.read_text("utf-8-sig")) if path.is_file() else {}
    receipt = inside(folder, folder / "last-harvest.json")
    last = json.loads(receipt.read_text("utf8")) if receipt.is_file() else {}
    return {
        "daily": config.get("daily") is True,
        "last": last,
        "demozoo": demozoo.catalog_path(folder).is_file(),
    }


def set_daily(folder, daily):
    if not isinstance(daily, bool):
        raise ValueError("Expected a boolean")
    atomic_write_json(inside(folder, folder / "harvest.json"), {"daily": daily})
    return settings(folder)


def refresh(folder, *, automatic=False, demozoo_only=False):
    """Daily catch-up on Live Lab visits. Recheck the clock under lock across browser tabs."""
    with COLLECT_LOCK:
        config = settings(folder)
        if automatic and (
            not config["daily"] or time.time() - config["last"].get("completed", 0) < 86400
        ):
            return {"skipped": True}
        result = collect(folder, keys=["demozoo"]) if demozoo_only else collect(folder)
        if result["downloaded"]:
            build(folder)
        return result


def handle(folder, operation, data):
    if not isinstance(data, dict):
        raise ValueError("Expected object")
    if operation == "settings":
        if not data:
            return settings(folder)
        if set(data) == {"daily"}:
            return set_daily(folder, data["daily"])
    if (
        operation == "collect"
        and set(data) == {"automatic"}
        and isinstance(data["automatic"], bool)
    ):
        return refresh(folder, automatic=data["automatic"])
    if (
        operation == "collect"
        and data.get("automatic") is False
        and data == {"automatic": False, "feed": "demozoo"}
        and demozoo.catalog_path(folder).is_file()
    ):
        return refresh(folder, demozoo_only=True)
    raise ValueError("Invalid collection request")
