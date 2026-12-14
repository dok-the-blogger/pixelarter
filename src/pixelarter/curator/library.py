"""Read-only inventory of train, holdouts and incoming images with explicit provenance."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from pixelarter.curator.profiles import describe
from pixelarter.curator.provenance import UNKNOWN, canonical, group_keys, source_group
from pixelarter.curator.structure import NOTES
from pixelarter.data.corpus import DEFAULT_DHASH_THRESHOLD

SUFFIXES = {".png", ".bmp", ".gif", ".pixelart", ".jpeg", ".jpg", ".webp"}
BIT_COUNT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


def tag_name(tag):
    value = canonical(tag)
    return {
        "ui_font": "интерфейс",
        "tileset": "тайлы",
        "sprite": "спрайты",
        "background": "фоны",
    }.get(value, value)


def inside(base: Path, path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(base.resolve()):
        raise ValueError(f"Path outside collection: {path.name}")
    return resolved


def _items(path):
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            yield json.loads(line)


def _reference_tags(row):
    """Only string labels in a list are usable in external dataset manifests."""
    tags = row.get("tags")
    return [t for t in tags if isinstance(t, str)] if isinstance(tags, list) else []


def _sources(root, names):
    """Only .pixelart works within known dataset trees, including manifest references."""
    works = {}
    for name in names:
        path = inside(root, root / name)
        parent = root / path.relative_to(root).parts[0] if path != root else root
        if parent.name not in {"datasets", "corpus-v1", "corpus-v2", "corpus-v3", "corpus-v4"}:
            raise ValueError("Expected a local dataset path")
        if path.suffix == ".jsonl":
            entries = [
                (inside(parent, path.parent / row["path"]), _reference_tags(row))
                for row in _items(path)
            ]
        elif path.is_dir():
            entries = [(p, []) for p in sorted(inside(parent, p) for p in path.rglob("*.pixelart"))]
        else:
            entries = [(path, [])]
        if not entries or any(
            not p.is_file() or p.suffix.lower() != ".pixelart" for p, _ in entries
        ):
            raise ValueError(f"Missing or empty reference set: {name}")
        for work, tags in entries:
            works.setdefault(work, []).extend(tags)
    return works


def source_rows(folder):
    """Respect batch-local names, then explicit workspace overrides."""
    inbox = inside(folder, folder / "inbox")
    for manifest in sorted(inbox.rglob("sources.jsonl")):
        parent = manifest.parent.relative_to(inbox)
        for row in _items(inside(inbox, manifest)):
            key = Path(row["path"])
            if key.is_absolute() or ".." in key.parts:
                raise ValueError("Invalid batch path")
            yield {**row, "path": (parent / key).as_posix()}
    overlay = inside(folder, folder / "metadata.jsonl")
    if overlay.is_file():
        yield from _items(overlay)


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
                    "source": row.get("source_repo") or row.get("source", ""),
                    "source_group": row.get("source_group", ""),
                    "feed": row.get("feed", ""),
                    "group": row.get("group", ""),
                    "author_id": row.get("author_id", ""),
                    "source_file": row.get("source_file", ""),
                    "platform": row.get("pool", ""),
                    "tags": _reference_tags(row),
                    "author": row.get("artist") or row.get("author", ""),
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
                    "tags": _reference_tags(row)
                    + ([row["category"]] if row.get("category") else []),
                    "group": row.get("source_group", ""),
                    "title": row.get("title_ru") or row.get("title", ""),
                }
    for row in source_rows(folder):
        previous = sources.get(row["path"], {})
        if "tags" not in row and "tags" in previous:
            row = {**row, "tags": previous["tags"]}
        sources[row["path"]] = row
    annotations = inside(folder, folder / "annotations.json")
    if annotations.exists():
        sources.update(
            {("edit", k): v for k, v in json.loads(annotations.read_text("utf-8")).items()}
        )
    return sources


def _metadata(path, base, sources, rec, config, manifest_tags=()):
    relative = path.relative_to(base)
    name = relative.as_posix()
    meta = sources.get(name, {})
    if base.name != "inbox" and "tags" not in meta:
        catalog = sources.get(("catalog", relative))
        # The merged manifest uses copies of v2/v3 under datasets/. Keep the
        # entire split and subdirectory path when matching the original credits.
        if catalog is None and relative.parts[:2] in (
            ("datasets", "corpus-v2"),
            ("datasets", "corpus-v3"),
        ):
            catalog = sources.get(("catalog", relative.relative_to("datasets")))
        tags = (catalog or {}).get("tags", []) + list(manifest_tags)
        # An explicit local tag list (even an empty one) replaces imported labels.
        meta = {**(meta or catalog or {}), "tags": tags}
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
    if aid in UNKNOWN:
        aid = ""
    tags = meta.get("tags") or []
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        raise ValueError("Expected a list of tags")
    members = []
    if aid and meta.get("feed") == "demozoo" and meta.get("author_id"):
        members = sorted(
            {aid}
            | {
                canonical(aliases.get(canonical(t), t))
                for t in meta.get("contributors", [])
                if canonical(t)
            }
        )
    if aid and meta.get("feed") in ("pmd", "lpc"):
        members = sorted(
            {canonical(aliases.get(canonical(t), t)) for t in author.split(",") if canonical(t)}
        )
    return dict(
        path=name,
        source_group=source_group(meta),
        declared_group=meta.get("source_group") or "",
        title=meta.get("title") or path.stem,
        author=author,
        author_id=aid,
        contributors=members or ([aid] if aid else []),
        tags=sorted({tag_name(t) for t in tags if tag_name(t)}),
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
                "origin",
                "feed",
                "credit_file",
                "revision",
            )
        },
        **(
            {k: meta[k] for k in ("member", "stages", "original_scale", "repair") if k in meta}
            if meta.get("feed") == "demozoo"
            else {}
        ),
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

    @staticmethod
    def _same_mask(a, b):
        if not a.get("silhouette") or not b.get("silhouette"):
            return True
        if a["shape"] != b["shape"]:
            return False
        h, w = (min(x, 256) for x in a["shape"])

        def mask(r):
            return np.unpackbits(
                np.frombuffer(bytes.fromhex(r["silhouette"]), np.uint8), count=w * h
            ).reshape(h, w)

        x, y = mask(a), mask(b)
        return any((x & t).sum() >= 0.90 * max(1, (x | t).sum()) for t in (y, y[:, ::-1]))

    def match(self, rec):
        if rec["id"] in self.exact:
            return self.exact[rec["id"]], "exact", 0
        if self.rows:
            diffs = []
            for name in ("dhash", "mirror"):
                bits = self.hashes[: len(self.rows)] ^ np.uint64(int(rec[name], 16))
                diffs.append(BIT_COUNT[bits.view(np.uint8).reshape(-1, 8)].sum(axis=1))
            distances = np.minimum(*diffs)
            close = np.flatnonzero(distances <= DEFAULT_DHASH_THRESHOLD)
            for i in close[np.argsort(distances[close], kind="stable")]:
                other = self.rows[i]
                if other["role"] == "protected" or self._same_mask(rec, other):
                    return other, "near", int(distances[i])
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


def _prioritize_reviews(folder, rows, feedback):
    """Keep the rated logical image and prefer its established credit record on exact ties."""
    if not feedback:
        return
    previous = inside(folder, folder / "curator-report.json")
    pool = json.loads(previous.read_text("utf8"))["pool"] if previous.is_file() else []
    paths = {r["id"]: r["path"] for r in pool if r["id"] in feedback}
    rows.sort(key=lambda r: (r.get("id") not in feedback, paths.get(r.get("id")) != r["path"]))


def scan(folder, config, feedback=None):
    root = folder.parent
    inbox = inside(folder, folder / "inbox")
    inbox.mkdir(exist_ok=True)
    catalog = _catalog(root, folder, config)
    paths = sorted(
        (p for p in inbox.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES),
        key=lambda p: (p.parent != inbox, p),
    )
    train = _sources(root, config.get("train", []))
    protected = _sources(root, config.get("protect", []))
    index = DuplicateIndex(len(train) + len(protected) + len(paths))
    reference, pool, skipped = [], [], []
    reserved = set()
    protected_groups = set()
    overlap = []
    for path in protected:
        rec = describe(path, folder, candidate=False, protected=True)
        meta = _metadata(path, root, catalog, rec, config)
        reserved.update(meta["contributors"])
        protected_groups.update(group_keys(meta))
        index.add({**rec, **meta, "role": "protected"})
    reserved.discard("")
    for path, tags in train.items():
        rec = describe(path, folder, candidate=False)
        meta = _metadata(path, root, catalog, rec, config, tags)
        existing = index.exact.get(rec["id"])
        if existing and existing["role"] == "protected":
            raise ValueError(f"Training work in protected set: {path.name}")
        overlap.extend(reserved.intersection(meta["contributors"]))
        row = {**rec, **meta, "role": "train"}
        reference.append(row)
        index.add(row)
    rows = [_candidate(folder, path, catalog, config) for path in paths]
    _prioritize_reviews(folder, rows, feedback)
    for rec in rows:
        if rec.get("reason"):
            skipped.append(rec)
            continue
        # Cache the raw screen only. Reapply the current vote on every scan, including
        # after the owner clears a decision. Keep previous ratings visible for review.
        screen = rec["structure"]
        if screen["verdict"] == "noise":
            if not feedback or rec["id"] not in feedback:
                skipped.append(
                    {k: v for k, v in rec.items() if k not in ("layout", "metrics", "silhouette")}
                    | {"reason": "random_texture", "details": [NOTES["random_texture"]]}
                )
                continue
            rec["structure"] = dict(screen, verdict="review", retained_by_rating=True)
        match = index.match(rec)
        if match:
            other, kind, distance = match
            skipped.append(
                {k: v for k, v in rec.items() if k not in ("layout", "metrics", "silhouette")}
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
    for rec in reference + pool:
        rec.pop("silhouette", None)
    return (
        reference,
        pool,
        skipped,
        {
            "protected": len(protected),
            "reserved": sorted(reserved),
            "protected_groups": sorted(protected_groups),
            "author_overlap": sorted(set(overlap)),
        },
    )
