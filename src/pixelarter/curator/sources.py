"""Explicit CLI-only acquisition. No credentials, model calls or uploads."""

from __future__ import annotations

import hashlib
import json
import re
from html import unescape
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from pixelarter.curator.library import canonical, inside
from pixelarter.lab.registry import atomic_write_text

MAX_BYTES = 8 * 1024 * 1024
ALLOWED = {
    "opengameart.org": "/sites/default/files/",
    "upload.wikimedia.org": "/wikipedia/commons/",
}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def _get(url):
    request = Request(
        url,
        headers={
            "User-Agent": "Pixelarter-Curator/1.0 (https://github.com/dok-the-blogger/pixelarter)"
        },
    )
    with build_opener(_NoRedirect()).open(request, timeout=20) as res:
        data = res.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("Response exceeds 8 MiB")
    return data


def _plain(text):
    return unescape(re.sub("<[^>]*>", "", text)).strip()[:200]


def commons(query, limit):
    """Public CC0 PNG discovery. Search terms are weak hints, not verified subject labels."""
    params = {
        "action": "query",
        "format": "json",
        "formatversion": 2,
        "generator": "search",
        "gsrnamespace": 6,
        "gsrlimit": min(50, limit * 4),
        "gsrsearch": f'"pixel art" {query} filetype:bitmap',
        "prop": "imageinfo",
        "iiprop": "url|mime|size|extmetadata",
        "iiextmetadatafilter": "Artist|LicenseShortName|DateTimeOriginal",
    }
    data = json.loads(_get("https://commons.wikimedia.org/w/api.php?" + urlencode(params)))
    if "error" in data:
        raise ValueError("Commons search failed: " + data["error"]["code"])
    for page in sorted(data.get("query", {}).get("pages", []), key=lambda p: p["index"]):
        if not page.get("imageinfo"):
            continue
        item = page["imageinfo"][0]
        meta = item.get("extmetadata", {})
        if (
            item["mime"] != "image/png"
            or item["size"] > MAX_BYTES
            or meta.get("LicenseShortName", {}).get("value") != "CC0"
        ):
            continue
        yield {
            "source": item["descriptionurl"],
            "url": item["url"],
            "author": _plain(meta.get("Artist", {}).get("value", "")),
            "title": page["title"].removeprefix("File:"),
            "license": "CC0-1.0",
            "era": _plain(meta.get("DateTimeOriginal", {}).get("value", "")),
            "query": query,
            "tags": [],
        }


def _download(row, inbox):
    target = urlsplit(row["url"])
    if (
        target.scheme != "https"
        or target.netloc not in ALLOWED
        or not target.path.startswith(ALLOWED[target.netloc])
        or not target.path.lower().endswith(".png")
        or target.query
        or target.fragment
    ):
        raise ValueError("Unsupported image URL")
    if not row.get("source") or row.get("license") not in {"CC0", "CC0-1.0"}:
        raise ValueError("Source and CC0 marking required")
    data = _get(row["url"])
    digest = hashlib.sha256(data).hexdigest()
    if not data.startswith(b"\x89PNG\r\n\x1a\n") or row.get("sha256", digest) != digest:
        raise ValueError("Invalid PNG or digest mismatch")
    name = digest + ".png"
    dest = inside(inbox, inbox / name)
    if not dest.exists():
        with dest.open("xb") as f:
            f.write(data)
    elif hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
        raise ValueError("Destination conflict")
    return {**row, "path": name, "sha256": digest}


def fetch(folder, catalog, tags, limit, query=None):
    if not 1 <= limit <= 100:
        raise ValueError("limit must be in 1..100")
    inbox = inside(folder, folder / "inbox")
    inbox.mkdir(parents=True, exist_ok=True)
    path = inside(folder, inbox / "sources.jsonl")
    lines = path.read_text("utf-8-sig").splitlines() if path.exists() else []
    seen = {json.loads(line).get("url") for line in lines if line.strip()}
    if query:
        rows = list(commons(query, limit))
    else:
        rows = [
            json.loads(line) for line in catalog.read_text("utf-8-sig").splitlines() if line.strip()
        ]
    report = folder / "curator-report.json"
    table = json.loads(report.read_text("utf-8"))["summary"]["coverage"] if report.exists() else []
    need = {r["name"]: r["need"] for r in table}
    wanted = {canonical(t) for t in tags}
    eligible = [
        r for r in rows if not wanted or wanted.intersection(map(canonical, r.get("tags", [])))
    ]
    eligible.sort(
        key=lambda r: -max((need.get(canonical(t), 0) for t in r.get("tags", [])), default=0)
    )
    errors = []
    done = 0
    for row in eligible:
        if done + len(errors) >= limit:
            break
        if row["url"] in seen:
            continue
        try:
            item = _download(row, inbox)
        except (OSError, ValueError) as exc:
            errors.append({"url": row["url"], "reason": str(exc)})
            continue
        lines.append(json.dumps(item, ensure_ascii=False))
        atomic_write_text(path, "\n".join(lines) + "\n")
        done += 1
        seen.add(row["url"])
    return {"downloaded": done, "errors": errors, "matched": len(eligible)}
