"""Read a local Demozoo snapshot and fetch only bounded public scene.org art."""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import shutil
import stat
import tempfile
import time
import zipfile
import zlib
from collections import Counter
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError
from urllib.parse import quote

import numpy as np
from PIL import Image

from pixelarter.curator.build import votes
from pixelarter.curator.library import inside
from pixelarter.curator.profiles import MAX_PIXELS
from pixelarter.curator.sources import MAX_BYTES, _get
from pixelarter.lab.registry import atomic_write_json

HOST = "https://archive.scene.org/pub"
MAX_EXPANDED = 64 * 1024 * 1024
MAX_ANALYSIS_PIXELS = 4 * 1024 * 1024
STAGE = re.compile(
    r"(?<![a-z])(stages?|steps?|phases?|wips?|progress|unfinished|sketch(?:es)?)(?![a-z])", re.I
)
PREVIEW = re.compile(
    r"preview|screen|thumb|upscal|beamer|(?:^|[\W_])(?:cropped|nosig|x\d+|\d+k|\d{3,5}[x_-]\d{3,5}|\d+x)(?:$|[\W_])",
    re.I,
)
ERRORS = (
    AttributeError,
    IndexError,
    RuntimeError,
    ValueError,
    OSError,
    TypeError,
    KeyError,
    SyntaxError,
    OverflowError,
    EOFError,
    zipfile.BadZipFile,
    NotImplementedError,
    Image.DecompressionBombError,
    zlib.error,
)


def catalog_path(folder):
    return inside(folder, folder / "demozoo" / "priority.jsonl")


def _url(item):
    path = item["path"]
    kind = item["kind"]
    size = item["size"]
    if (
        kind not in ("png", "zip")
        or type(size) is not int
        or not 0 < size <= MAX_BYTES
        or not isinstance(path, str)
        or not path.startswith(("/parties/", "/graphics/"))
        or any(p in ("", ".", "..") for p in path.split("/")[1:])
        or re.search(r"[\\\x00-\x1f]", path)
        or not path.lower().endswith("." + kind)
    ):
        raise ValueError("invalid_scene_path")
    return HOST + quote(path, safe="/")


def _catalog(folder):
    path = catalog_path(folder)
    if path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("oversize_catalog")
    data = path.read_bytes()
    rows = {}
    paths = Counter()
    for line in data.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        i = r["id"]
        if (
            type(i) is not int
            or i <= 0
            or i in rows
            or not isinstance(r["title"], str)
            or not isinstance(r["authors"], dict)
            or not r["authors"]
            or not all(
                re.fullmatch(r"[1-9][0-9]*", k) and isinstance(v, str) and v.strip()
                for k, v in r["authors"].items()
            )
            or not isinstance(r["tags"], list)
            or not all(isinstance(t, str) for t in r["tags"])
            or not isinstance(r["choices"], list)
            or not r["choices"]
        ):
            raise ValueError("invalid_demozoo_record")
        for f in r["choices"]:
            _url(f)
        paths.update({f["path"] for f in r["choices"]})
        rows[i] = r
    return rows, paths, hashlib.sha256(data).hexdigest()


def _png(data):
    if not 0 < len(data) <= MAX_BYTES:
        raise ValueError("oversize_png")
    with Image.open(io.BytesIO(data), formats=["PNG"]) as im:
        if im.width * im.height > 2 * MAX_PIXELS or im.n_frames != 1:
            raise ValueError("oversize_or_animated")
        im.verify()
    with Image.open(io.BytesIO(data), formats=["PNG"]) as im:
        im.load()
        return im.size


def _normalize(data):
    # Some competition files are exact 10x or 20x copies. Only collapse a
    # complete grid when every colour transition is on a cell boundary.
    w, h = _png(data)
    if max(w, h) <= 512 and w * h <= MAX_ANALYSIS_PIXELS:
        return data, 1
    with Image.open(io.BytesIO(data)) as im:
        rgba = np.asarray(im.convert("RGBA"))
    v = rgba.view("<u4").reshape(h, w)
    g = math.gcd(w, h)
    for axis in (v, v.T):
        if g == 1:
            break
        edges = np.flatnonzero(np.any(axis[:, 1:] != axis[:, :-1], axis=0)) + 1
        g = math.gcd(g, int(np.gcd.reduce(edges)))
    if g > 1 and min(w, h) // g >= 8 and w * h // (g * g) <= MAX_ANALYSIS_PIXELS:
        buf = io.BytesIO()
        Image.fromarray(rgba[::g, ::g]).save(buf, format="PNG")
        if buf.tell() > MAX_BYTES:
            raise ValueError("oversize_png")
        return buf.getvalue(), g
    if w * h > MAX_ANALYSIS_PIXELS:
        raise ValueError("oversize_native_grid")
    return data, 1


def _entries(archive):
    entries = archive.infolist()
    if any(e.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED) for e in entries):
        raise ValueError("unsupported_compression")
    if len(entries) > 256 or sum(e.file_size for e in entries) > MAX_EXPANDED:
        raise ValueError("archive_limit")
    return entries


def _archive(data):
    # ZIP names are untrusted labels. No extraction, recursion or execution.
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries = _entries(archive)
        stages = []
        finals = []
        used = set()
        for e in entries:
            name = e.filename.replace(chr(92), "/")
            path = PurePosixPath(name)
            if (
                path.is_absolute()
                or ".." in path.parts
                or ":" in name
                or stat.S_ISLNK(e.external_attr >> 16)
                or e.flag_bits & 1
            ):
                raise ValueError("unsafe_archive")
            if (
                e.is_dir()
                or path.suffix.lower() != ".png"
                or "__MACOSX" in path.parts
                or path.name.startswith("._")
            ):
                continue
            if name.casefold() in used or e.file_size > MAX_BYTES:
                raise ValueError("invalid_member")
            used.add(name.casefold())
            with archive.open(e) as src:
                blob = src.read(MAX_BYTES + 1)
            if len(blob) != e.file_size:
                raise ValueError("invalid_length")
            w, h = _png(blob)
            if STAGE.search(name):
                stages.append((name, blob))
                continue
            if re.search(r"readme|thumb|palette|preview|logo[-_]small", path.stem, re.I):
                continue
            rank = (bool(PREVIEW.search(name)), "final" not in path.stem.lower(), len(path.parts))
            finals.append((rank, w * h, name, blob))
        if not finals:
            raise ValueError("no_final_png")
        finals.sort()
        best = finals[0]
        if any(f[0] == best[0] and f[3] != best[3] for f in finals[1:]):
            raise ValueError("ambiguous_final")
        return best[2], best[3], stages


def _store_stages(folder, work, steps):
    if not steps:
        return
    base = inside(folder, folder / "demozoo" / "stages")
    base.mkdir(parents=True, exist_ok=True)
    dest = inside(base, base / str(work))
    rows = []
    for index, (name, b) in enumerate(steps, 1):
        file = f"{index:03}.png"
        rows.append({"path": file, "member": name, "sha256": hashlib.sha256(b).hexdigest()})
    manifest = {"id": work, "stages": rows}
    if dest.exists():
        if json.loads(inside(base, dest / "index.json").read_text("utf8")) == manifest and all(
            hashlib.sha256(inside(base, dest / r["path"]).read_bytes()).hexdigest() == r["sha256"]
            for r in rows
        ):
            return
        raise ValueError("stage_conflict")
    tmp = Path(tempfile.mkdtemp(dir=base))
    try:
        for entry, (_, b) in zip(rows, steps, strict=True):
            (tmp / entry["path"]).write_bytes(b)
        atomic_write_json(tmp / "index.json", manifest)
        tmp.rename(dest)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def _artists(row):
    return ["demozoo:" + k for k in row["authors"]]


def _starred(folder):
    report = inside(folder, folder / "curator-report.json")
    if not report.is_file():
        return set()
    feedback = votes(folder)
    pool = json.loads(report.read_text("utf8"))["pool"]
    return {
        artist
        for r in pool
        if r.get("feed") == "demozoo" and feedback.get(r["id"]) == "star"
        for artist in r["contributors"]
    }


def _order(rows, stars, retries):
    def key(row):
        return (
            retries.get(str(row["id"]), 0),
            stars.isdisjoint(_artists(row)),
            not any(c["kind"] == "png" for c in row["choices"]),
            not bool(row.get("stages_tag")),
            -row["id"],
        )

    return sorted(rows, key=key)


def _row(r, choice, revision, member, steps, original, scale):
    authors = _artists(r)
    platform = ", ".join(p[1] for p in r.get("platforms", []))
    date = str(r.get("date") or "")
    return {
        "feed": "demozoo",
        "origin": f"demozoo:{r['id']}",
        "revision": revision,
        "title": r["title"],
        "source": f"https://demozoo.org/graphics/{r['id']}/",
        "author": ", ".join(r["authors"].values()),
        "author_id": authors[0],
        "contributors": authors,
        "source_file": choice["path"],
        "url": _url(choice),
        "member": member,
        "stages": len(steps),
        "platform": "Demozoo",
        "published": date,
        "era": date[:3] + "0s" if date[:4].isdigit() else "",
        "tags": ["demozoo", *r["tags"], *([platform] if platform else [])],
        "original_sha256": hashlib.sha256(original).hexdigest(),
        "original_scale": scale,
    }


def _read(choice, fetch):
    b = fetch(_url(choice))
    if len(b) != choice["size"] or (
        choice.get("sha1") and hashlib.sha1(b).hexdigest() != choice["sha1"]
    ):
        raise ValueError("download_mismatch")
    return b


def _choice(work, paths):
    available = [c for c in work["choices"] if paths[c["path"]] == 1]
    if not available:
        raise ValueError("shared_download")
    # An archive linked alongside a direct PNG can belong to another work.
    png = [c for c in available if c["kind"] == "png"]
    if len(png) > 1:
        png = [
            c
            for c in png
            if not PREVIEW.search(PurePosixPath(c["path"]).stem)
            and not PurePosixPath(c["path"]).stem.isdigit()
        ]
    if len(png) == 1:
        return png[0]
    if len(available) == 1 and all(c["kind"] == "zip" for c in work["choices"]):
        return available[0]
    raise ValueError("ambiguous_download")


def _unpack(work, choice, revision):
    payload = _read(choice, _get)
    if choice["kind"] == "zip":
        name, raw, steps = _archive(payload)
    else:
        name, raw, steps = "", payload, []
    data, scale = _normalize(raw)
    row = _row(work, choice, revision, name, steps, raw, scale)
    if name:
        row["archive_sha256"] = hashlib.sha256(payload).hexdigest()
    return row, data, steps


def _plan(folder, saved, seen, hashes):
    rows, paths, revision = _catalog(folder)
    if saved.get("demozoo", {}).get("revision") != revision:
        saved["demozoo"] = {"revision": revision, "duplicates": {}, "retries": {}}
    state = saved["demozoo"]
    review = inside(folder, folder / "demozoo" / "review" / "review.json")
    if review.is_file():
        for item in json.loads(review.read_text("utf8")):
            if inside(review.parent, review.parent / item["path"]).is_file():
                seen.add(item["origin"])
    pending = [
        r
        for i, r in rows.items()
        if f"demozoo:{i}" not in seen
        and state["duplicates"].get(str(i), "") not in hashes
        and not any(_url(c) in seen for c in r["choices"])
    ]
    ordered = _order(pending, _starred(folder), state["retries"])
    return ordered, paths, state


def _failure(exc):
    if isinstance(exc, HTTPError):
        return f"http_{exc.code}"
    if isinstance(exc, ValueError) and re.fullmatch("[a-z_]+", str(exc)):
        return str(exc)
    return type(exc).__name__


def _pace(stats, choice):
    if stats["transfer_bytes"]:
        time.sleep(0.5)
    stats["transfer_bytes"] += choice["size"]


def acquire(folder, temp, limit, saved, seen, hashes, errors, budget):
    """Stage one final per work. Share file hashes and the batch budget with Git feeds."""
    accepted = []
    stats = Counter()
    authors = Counter()
    try:
        queue, paths, state = _plan(folder, saved, seen, hashes)
    except ERRORS as exc:
        errors.append({"feed": "demozoo", "error": _failure(exc)})
        return accepted, stats
    for work in queue:
        if len(accepted) >= limit or stats["attempted"] >= limit * 2:
            break
        if any(authors[a] >= max(2, limit // 12) for a in _artists(work)):
            stats["deferred"] += 1
            continue
        key = str(work["id"])
        stats["attempted"] += 1
        try:
            choice = _choice(work, paths)
            if stats["transfer_bytes"] + choice["size"] > budget:
                stats["byte_limit"] = 1
                break
            _pace(stats, choice)
            row, data, steps = _unpack(work, choice, state["revision"])
            sha = hashlib.sha256(data).hexdigest()
            if sha in hashes:
                state["duplicates"][key] = sha
                stats["duplicate_files"] += 1
                continue
            stage_size = sum(len(b) for _, b in steps)
            if stats["bytes"] + stats["stage_bytes"] + len(data) + stage_size > budget:
                stats["byte_limit"] = 1
                break
            _store_stages(folder, work["id"], steps)
        except ERRORS as exc:
            errors.append({"feed": "demozoo", "work": work["id"], "error": _failure(exc)})
            state["retries"][key] = state["retries"].get(key, 0) + 1
            if isinstance(exc, HTTPError) and exc.code in (403, 429, 503):
                break
            continue
        state["retries"].pop(key, None)
        name = sha + ".png"
        (temp / name).write_bytes(data)
        accepted.append(dict(row, path=name, sha256=sha))
        hashes.add(sha)
        seen.update((row["origin"], row["url"]))
        authors.update(_artists(work))
        stats.update(bytes=len(data), stage_bytes=stage_size, stages=len(steps))
    stats["authors"] = len(authors)
    return accepted, stats
