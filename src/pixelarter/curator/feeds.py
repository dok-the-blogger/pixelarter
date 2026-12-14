"""Read public, revision-pinned PNG collections without executing repository contents."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from urllib.parse import quote

from pixelarter.curator.sources import MAX_BYTES, _get


@dataclass(frozen=True)
class Feed:
    repo: str
    branch: str
    label: str
    pattern: str
    tags: tuple[str, ...] = ()
    artist: str = ""
    weight: int = 1


# A host, platform, game or repository owner is not automatically an artist.
FEEDS = {
    "fonts": Feed(
        "ianhan/BitmapFonts",
        "main",
        "BitmapFonts",
        r"fonts/[^/]+\.png",
        ("шрифты", "интерфейс"),
        weight=2,
    ),
    "zx": Feed(
        "ZXSpectrumVault/zx-fonts",
        "main",
        "ZX Spectrum",
        r"previews/[^/]+\.png",
        ("шрифты", "интерфейс"),
    ),
    "gb": Feed(
        "libretro-thumbnails/Nintendo_-_Game_Boy",
        "master",
        "Game Boy",
        r"Named_Snaps/[^/]+\.png",
        weight=2,
    ),
    "gg": Feed(
        "libretro-thumbnails/Sega_-_Game_Gear",
        "master",
        "Game Gear",
        r"Named_Snaps/[^/]+\.png",
        weight=2,
    ),
    "ngc": Feed(
        "libretro-thumbnails/SNK_-_Neo_Geo_Pocket_Color",
        "master",
        "Neo Geo Pocket Color",
        r"Named_Snaps/[^/]+\.png",
    ),
    "kt": Feed(
        "ktmeaton/pixelart",
        "master",
        "Pixilart Daily",
        r"(?:avatars|dailies|sprites|studies)/.+\.png",
        artist="ktmeaton",
    ),
    "ak": Feed(
        "akbarovskii/pixel-art-portfolio",
        "main",
        "Pixel Art & Sprites",
        r"Sprites/[^/]+\.png",
        ("спрайты",),
        "akbarovskii",
    ),
    "lpc": Feed(
        "LiberatedPixelCup/Universal-LPC-Spritesheet-Character-Generator",
        "master",
        "Liberated Pixel Cup",
        r"spritesheets/(?:hair|beards|head|feet|legs)/.+/(?:adult|male|female)/walk\.png",
        ("спрайты",),
        weight=2,
    ),
    "pmd": Feed(
        "PMDCollab/SpriteCollab",
        "master",
        "SpriteCollab",
        r"portrait/\d{4}/Normal\.png",
        ("портреты", "персонажи"),
        weight=4,
    ),
}

HEX = re.compile("[0-9a-f]{40}")


class GitHub:
    """Only public, built-in repositories and their raw files. No tokens or redirects."""

    def __init__(self, key):
        self.feed = FEEDS[key]
        self.api = "https://api.github.com/repos/" + self.feed.repo
        self.revision = json.loads(_get(self.api + "/git/ref/heads/" + self.feed.branch))["object"][
            "sha"
        ]
        if not HEX.fullmatch(self.revision):
            raise ValueError("Invalid Git revision")

    def tree(self):
        data = json.loads(_get(self.api + "/git/trees/" + self.revision + "?recursive=1"))
        if data.get("truncated"):
            raise ValueError("Incomplete Git tree")
        return [
            (e["path"], e["sha"])
            for e in data["tree"]
            if e["type"] == "blob"
            and e["mode"] in ("100644", "100755")
            and 0 < e["size"] <= MAX_BYTES
        ]

    def portrait_folders(self):
        def children(sha):
            if not HEX.fullmatch(sha):
                raise ValueError("Invalid tree revision")
            data = json.loads(_get(self.api + "/git/trees/" + sha))
            if data.get("truncated"):
                raise ValueError("Incomplete portrait index")
            return {e["path"]: e["sha"] for e in data["tree"] if e["type"] == "tree"}

        return children(children(self.revision)["portrait"]).keys()

    def read(self, path):
        return _get(raw_url(self.feed, self.revision, path))


def raw_url(feed, revision, path):
    if (
        not HEX.fullmatch(revision)
        or ".." in path.split("/")
        or path.startswith("/")
        or "\\" in path
    ):
        raise ValueError("Invalid source path")
    return f"https://raw.githubusercontent.com/{feed.repo}/{revision}/{quote(path)}"


def _artists(data):
    names = {}
    for line in data.decode("utf-8-sig").splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) >= 2 and parts[0].strip() and not parts[0].startswith("<@"):
            names[parts[1].strip()] = parts[0].strip()
    return names


def portrait_credit(data, names):
    credits, terms = [], []
    for line in data.decode("utf-8-sig").splitlines():
        cells = line.split("\t")
        if len(cells) >= 5 and cells[2] == "CUR" and "Normal" in cells[4].split(","):
            credits.append(names.get(cells[1], ""))
            terms.append(cells[3])
    return {
        "author": ", ".join(dict.fromkeys(credits)) if all(credits) else "",
        "license": ", ".join(dict.fromkeys(terms)),
    }


def _lpc(repo):
    records = csv.DictReader(io.StringIO(repo.read("CREDITS.csv").decode("utf-8-sig")))
    for item in records:
        path = "spritesheets/" + item["filename"].strip()
        if re.fullmatch(FEEDS["lpc"].pattern, path):
            yield (
                path,
                {
                    "title": " · ".join(path.split("/")[1:-2]).replace("_", " "),
                    "author": ", ".join(
                        sorted({t.strip() for t in item["authors"].split(",") if t.strip()})
                    ),
                    "license": item["licenses"].strip(),
                    "tags": ["спрайты", "волосы"]
                    if path.startswith("spritesheets/hair/")
                    else ["спрайты"],
                    "credit_file": "CREDITS.csv",
                },
            )


def catalog(key, repo):
    """Yield one base portrait, one regional game variant or one walk sheet per design."""
    f = FEEDS[key]
    if key == "lpc":
        entries = _lpc(repo)
    elif key == "pmd":
        entries = (
            (f"portrait/{i}/Normal.png", {"title": f"Portrait {i}"})
            for i in repo.portrait_folders()
            if re.fullmatch(r"\d{4}", i) and i != "0000"
        )
    else:
        entries = ((path, {"blob": sha}) for path, sha in repo.tree())
    seen = set()
    for path, extra in entries:
        p = PurePosixPath(path)
        if (
            not re.fullmatch(f.pattern, path, re.I)
            or p.name.startswith(".")
            or any(x in path for x in ("\\", "\r", "\n"))
            or ".." in p.parts
        ):
            continue
        if key == "kt" and re.search(r"(_\d+px|_reference|_gravatar)", path, re.I):
            continue
        group = path
        if key in ("gb", "gg", "ngc"):
            group = re.split(r" \(", p.stem, maxsplit=1)[0].strip().casefold()
        elif key == "lpc":
            group = p.parent.parent.as_posix()
        if group in seen:
            continue
        seen.add(group)
        yield {
            "origin": f.repo + "/" + group,
            "feed": key,
            "platform": f.label,
            "group": group,
            "source_file": path,
            "revision": repo.revision,
            "title": p.stem,
            "author": f.artist,
            "tags": list(f.tags),
            "url": raw_url(f, repo.revision, path),
            "source": f"https://github.com/{f.repo}/blob/{repo.revision}/{quote(path)}",
            **extra,
        }


def complete_credit(repo, row):
    path = row["source_file"]
    if row["feed"] == "pmd":
        credit_path = str(PurePosixPath(path).with_name("credits.txt"))
        if not hasattr(repo, "names"):
            repo.names = _artists(repo.read("credit_names.txt"))
        row.update(portrait_credit(repo.read(credit_path), repo.names), credit_file=credit_path)


def image(repo, row):
    data = repo.read(row["source_file"])
    if row.get("blob"):
        actual = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        if actual != row["blob"]:
            raise ValueError("Git blob mismatch")
    return data
