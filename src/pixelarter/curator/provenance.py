"""Stable source groups for split checks, independent of artist identities."""

from __future__ import annotations

import re
import unicodedata
from pathlib import PurePosixPath
from urllib.parse import unquote, urlsplit

UNKNOWN = {
    "",
    "anonymous",
    "unknown",
    "various",
    "uncredited",
    "неизвестно",
    "неизвестен",
    "автор неизвестен",
    "нет данных",
    "не указан",
    "n/a",
    "none",
    "?",
    "-",
    "—",
}


def canonical(name):
    return " ".join(unicodedata.normalize("NFKC", name or "").casefold().split())


def has_source(row):
    return canonical(row.get("source")) not in UNKNOWN


def _game(name):
    # Match the collector's title key across regional variants and hardware.
    title = re.split(r" \(", canonical(name), maxsplit=1)[0].strip()
    return "game:" + title if title not in UNKNOWN else ""


def _declared(value):
    kind, sep, name = canonical(value).partition(":")
    if not sep or kind not in ("game", "project", "collection"):
        kind, name = "collection", canonical(value)
    name = name.strip()
    if name in UNKNOWN:
        return ""
    return _game(name) if kind == "game" else kind + ":" + name


def _source_page(source):
    """Collapse repository revisions and file paths. Never use a local filename as a group."""
    try:
        parsed = urlsplit(source)
    except ValueError:
        return ""
    host = (parsed.hostname or "").removeprefix("www.")
    path = canonical(unquote(parsed.path)).strip("/")
    if parsed.scheme in ("http", "https") and host:
        if host in ("github.com", "raw.githubusercontent.com"):
            parts = path.split("/")
            return "project:" + "/".join(parts[:2]) if len(parts) >= 2 and all(parts[:2]) else ""
        if not path or path.endswith((".png", ".gif", ".bmp", ".pixelart", ".jpg", ".webp")):
            return ""
        return "collection:" + host + "/" + path
    if re.fullmatch(r"[\w.-]+/[\w.-]+", source) and not source.endswith((".png", ".pixelart")):
        return "project:" + source
    return ""


def source_group(row):
    """Prefer a declared grouping, a game title from a catalog or a stable source page."""
    declared = row.get("source_group")
    if declared:
        return _declared(declared)
    source = canonical(row.get("source"))
    path = row.get("source_file") or ""
    if row.get("feed") in {"gb", "gg", "ngc"} or (
        "libretro-thumbnails/" in source and path.startswith("Named_Snaps/")
    ):
        return _game(row.get("group") or PurePosixPath(path).stem)
    # On the other built-in feeds "group" is often an individual asset path.
    # A project-wide key keeps the quota stable across files and Git revisions.
    if not row.get("feed") and row.get("group"):
        return _declared(str(row["group"]))
    return _source_page(source)


def group_keys(row):
    """Also match a shared source page when two catalogs give it different labels."""
    key = source_group(row)
    keys = {key} if key else set()
    # Game catalogs index many distinct works in one repository.
    if not key.startswith("game:"):
        page = _source_page(canonical(row.get("source")))
        if page:
            keys.add(page)
    return keys
