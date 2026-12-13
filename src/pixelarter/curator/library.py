"""Read-only inventory of train, holdouts and incoming images with explicit provenance."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image

from pixelarter.curator.profiles import describe
from pixelarter.data.corpus import DEFAULT_DHASH_THRESHOLD

SUFFIXES = {".png", ".bmp", ".gif", ".pixelart", ".jpeg", ".jpg", ".webp"}
BIT_COUNT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


def canonical(name):
    return " ".join(unicodedata.normalize("NFKC", name or "").casefold().split())


def inside(base: Path, path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(base.resolve()):
        raise ValueError(f"Path outside collection: {path.name}")
    return resolved


def _items(path):
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            yield json.loads(line)


def _sources(root, names):
    """Only .pixelart works within known dataset trees, including manifest references."""
    for name in names:
        path = inside(root, root / name)
        parent = root / path.relative_to(root).parts[0] if path != root else root
        if parent.name not in {"datasets", "corpus-v1", "corpus-v2", "corpus-v3", "corpus-v4"}:
            raise ValueError("Expected a local dataset path")
        if path.suffix == ".jsonl":
            paths = [inside(parent, path.parent / item["path"]) for item in _items(path)]
        elif path.is_dir():
            paths = sorted(inside(parent, p) for p in path.rglob("*.pixelart"))
        else:
            paths = [path]
        if not paths or any(not p.is_file() or p.suffix.lower() != ".pixelart" for p in paths):
            raise ValueError(f"Missing or empty reference set: {name}")
        yield from paths


def _catalog(root, folder, config):
    """Read existing provenance only. Do not infer an artist from a folder or a platform."""
    sources = {}
    for name in config.get("catalogs", []):
        path = inside(root, root / name)
        if path.name not in ("manifest.json", "manifest.jsonl") or path.relative_to(root).parts[
            0
        ] not in ("datasets", "corpus-v2", "corpus-v3"):
            raise ValueError("Unexpected metadata manifest")
        if path.suffix == ".jsonl":
            for row in _items(path):
                work = inside(path.parent, path.parent / row["path"]).relative_to(root)
                sources[("catalog", work)] = {
                    "source": row.get("source_repo", ""),
                    "source_file": row.get("source_file", ""),
                    "platform": row.get("pool", ""),
                    "author": row.get("artist", ""),
                }
        else:
            raw = json.loads(path.read_text("utf-8-sig"))
            groups = {r["id"]: r for r in raw.get("sources", [])}
            for row in raw.get("samples", raw.get("works", [])):
                group = groups.get(row.get("source_group"), {})
                work = inside(path.parent, path.parent / row["path"]).relative_to(root)
                sources[("catalog", work)] = {
                    "author": row.get("artist") or group.get("listed_author", ""),
                    "source": row.get("source_url") or group.get("page_url", ""),
                    "license": ", ".join(row.get("licenses") or group.get("licenses") or []),
                    "tags": [row["category"]] if row.get("category") else [],
                    "group": row.get("source_group", ""),
                    "title": row.get("title_ru") or row.get("title", ""),
                }
    for path in (folder / "inbox" / "sources.jsonl", folder / "metadata.jsonl"):
        if inside(folder, path).is_file():
            for row in _items(path):
                key = row["path"]
                sources[key] = row
    annotations = inside(folder, folder / "annotations.json")
    if annotations.exists():
        sources.update(
            {("edit", k): v for k, v in json.loads(annotations.read_text("utf-8")).items()}
        )
    return sources


def _metadata(path, base, sources, rec, config):
    relative = path.relative_to(base)
    name = relative.as_posix()
    meta = sources.get(name)
    if meta is None and base.name != "inbox":
        meta = sources.get(("catalog", relative))
        # The merged manifest uses copies of v2/v3 under datasets/. Keep the
        # entire split and subdirectory path when matching the original credits.
        if meta is None and relative.parts[:2] in (
            ("datasets", "corpus-v2"),
            ("datasets", "corpus-v3"),
        ):
            meta = sources.get(("catalog", relative.relative_to("datasets")))
    meta = meta or {}
    if meta.get("sha256") and meta["sha256"] != rec["sha256"]:
        raise ValueError("metadata_hash_mismatch")
    edit = sources.get(("edit", rec.get("id", "")), {})
    if edit:
        if edit.get("author") != meta.get("author"):
            meta = {**meta, "author_id": ""}
        meta = {**meta, **edit}
    author = meta.get("author") or ""
    aliases = config.get("author_aliases", {})
    token = canonical(meta.get("author_id") or author)
    aid = canonical(aliases.get(token, token))
    if aid in ("anonymous", "unknown", "various", "неизвестно", "неизвестен", "n/a", "?", "-"):
        aid = ""
    tags = meta.get("tags") or []
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        raise ValueError("Expected a list of tags")
    return dict(
        path=name,
        title=meta.get("title") or path.stem,
        author=author,
        author_id=aid,
        tags=sorted({canonical(t) for t in tags if canonical(t)}),
        **{
            k: meta.get(k) or ""
            for k in (
                "source",
                "source_file",
                "url",
                "license",
                "era",
                "published",
                "platform",
                "group",
            )
        },
        cleared=meta.get("cleared") is True,
    )


class DuplicateIndex:
    """Exact native RGBA and a conservative mirrored dHash screen for likely variants."""

    def __init__(self, capacity):
        self.rows = []
        self.exact = {}
        self.hashes = np.zeros(capacity, dtype=np.uint64)

    def add(self, rec):
        self.exact.setdefault(rec["id"], rec)
        self.hashes[len(self.rows)] = int(rec["dhash"], 16)
        self.rows.append(rec)

    def match(self, rec):
        if rec["id"] in self.exact:
            return self.exact[rec["id"]], "exact", 0
        if self.rows:
            diffs = []
            for name in ("dhash", "mirror"):
                bits = self.hashes[: len(self.rows)] ^ np.uint64(int(rec[name], 16))
                diffs.append(BIT_COUNT[bits.view(np.uint8).reshape(-1, 8)].sum(axis=1))
            distances = np.minimum(*diffs)
            i = int(distances.argmin())
            if distances[i] <= DEFAULT_DHASH_THRESHOLD:
                return self.rows[i], "near", int(distances[i])
        return None


def _candidate(folder, path, catalog, config):
    try:
        rel = path.relative_to(folder / "inbox").as_posix()
        inside(folder / "inbox", path)
        rec = describe(path, folder, candidate=True)
        return {**rec, **_metadata(path, folder / "inbox", catalog, rec, config)}
    except (
        ValueError,
        TypeError,
        OSError,
        Image.DecompressionBombError,
        KeyError,
        IndexError,
        OverflowError,
        SyntaxError,
    ) as exc:
        return {"path": rel, "reason": "invalid", "details": [str(exc)[:240]]}


def scan(folder, config):
    root = folder.parent
    inbox = inside(folder, folder / "inbox")
    inbox.mkdir(exist_ok=True)
    catalog = _catalog(root, folder, config)
    paths = sorted(p for p in inbox.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES)
    train = list(dict.fromkeys(_sources(root, config.get("train", []))))
    protected = list(dict.fromkeys(_sources(root, config.get("protect", []))))
    index = DuplicateIndex(len(train) + len(protected) + len(paths))
    reference, pool, skipped = [], [], []
    reserved = set()
    overlap = []
    for path in protected:
        rec = describe(path, folder, candidate=False, protected=True)
        meta = _metadata(path, root, catalog, rec, config)
        reserved.add(meta["author_id"])
        index.add({**rec, **meta, "role": "protected"})
    reserved.discard("")
    for path in train:
        rec = describe(path, folder, candidate=False)
        meta = _metadata(path, root, catalog, rec, config)
        existing = index.exact.get(rec["id"])
        if existing and existing["role"] == "protected":
            raise ValueError(f"Training work in protected set: {path.name}")
        if meta["author_id"] in reserved:
            overlap.append(meta["author_id"])
        row = {**rec, **meta, "role": "train"}
        reference.append(row)
        index.add(row)
    for path in paths:
        rec = _candidate(folder, path, catalog, config)
        if rec.get("reason"):
            skipped.append(rec)
            continue
        match = index.match(rec)
        if match:
            other, kind, distance = match
            skipped.append(
                {k: v for k, v in rec.items() if k not in ("layout", "metrics")}
                | {
                    "reason": kind,
                    "against": other["role"],
                    "match": other["path"],
                    "distance": distance,
                }
            )
            continue
        rec.update(role="inbox")
        pool.append(rec)
        index.add(rec)
    return (
        reference,
        pool,
        skipped,
        {
            "protected": len(protected),
            "reserved": sorted(reserved),
            "author_overlap": sorted(set(overlap)),
        },
    )
