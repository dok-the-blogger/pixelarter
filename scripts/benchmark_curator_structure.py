"""Offline Curator comparison. Run this same script against either source revision."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from sklearn.datasets import load_sample_image

from pixelarter.curator.library import SUFFIXES, scan


def illustrations():
    """Continuous tone illustrations drawn at 8x the test resolution."""
    y, x = np.mgrid[-1:1:448j, -1:1:640j]
    radius = np.hypot(x, y)
    sea = np.where(y > 0.22 + 0.05 * np.sin(21 * x), 100 + 40 * y, 200 - 60 * y)
    sun = np.hypot(x - 0.4, y + 0.33) < 0.31
    hills = y > -0.36 * np.cos(x * 4) + 0.05
    sky = np.where(sun, 254, np.where(hills & (y < 0.24), 50 + x * 18, sea))
    face = np.where(radius < 0.85, 210 - 50 * radius, 60 + 30 * y)
    face[(abs(x) - 0.32) ** 2 + (y + 0.18) ** 2 < 0.018] = 10
    face[(abs(x) < 0.42) & (abs(y - 0.42 + x * x) < 0.035)] = 30
    for field in (sky, face):
        yield Image.fromarray(field.astype(np.uint8)).convert("RGB")


def icons():
    # Flat vector-like geometry acquires very small colour steps on reduction.
    y, x = np.mgrid[-1:1:512j, -1:1:512j]
    ring = np.abs(np.hypot(x, y) - 0.6) < 0.08
    glyph = (x**2 + (y + 0.29) ** 2 < 0.11**2) | ((np.abs(x) < 0.08) & (np.abs(y - 0.17) < 0.2))
    pill = np.hypot(np.maximum(0, np.abs(x) - 0.36), y) < 0.38
    dot = np.hypot(x - 0.36, y) < 0.25
    for i, mask in enumerate((ring | glyph, pill & ~dot)):
        icon = Image.fromarray(np.where(mask, 32, 245).astype("u1")).convert("RGB")
        scaled = icon.resize((64, 64), Image.Resampling.LANCZOS)
        for colors in (8, 16, 32):
            yield "icon", f"icon_{i}_{colors:02}", scaled.quantize(colors, dither=Image.Dither.NONE)


def controls():
    for colors in (2, 3):
        for seed in range(100):
            data = np.random.default_rng(seed).integers(0, colors, (56, 80))
            yield "noise", f"noise_{colors}_{seed:03}", Image.fromarray((100 * data).astype("u1"))

    # Separate seeds, dimensions and class imbalance from the original reproduction.
    for i in range(120):
        rng = np.random.default_rng(5080 + i)
        if i < 40:
            data = rng.integers(0, 2, (64, 64))
        elif i < 80:
            data = rng.integers(0, 3, (48, 64))
        else:
            data = rng.choice([0, 1], p=[0.75, 0.25], size=(48, 72))
        yield "extra_noise", str(i), Image.fromarray((120 * data).astype("u1"))

    yield from icons()

    photos = [Image.fromarray(load_sample_image(name)) for name in ("china.jpg", "flower.jpg")]
    y, x = np.indices((56, 80))
    for kind, originals in (("photo", photos), ("illustration", illustrations())):
        for i, original in enumerate(originals):
            scaled = original.resize((80, 56), Image.Resampling.LANCZOS)
            for colors in (2, 4, 8, 16, 32, 64):
                label = f"{kind}_{i}_{colors:02}"
                im = scaled.quantize(colors, dither=Image.Dither.NONE).convert("RGB")
                yield kind, label, im
                if kind == "photo":
                    data = np.array(im)
                    data[x < 32] = (255 * ((y[x < 32] + x[x < 32]) % 2))[:, None]
                    yield "mixed", label, Image.fromarray(data)


def report(folder, votes):
    # Evaluate technical failures independently of near matches and human overrides.
    _, pool, skipped, _ = scan(folder.resolve(), {}, votes)
    totals = Counter(row["reason"] for row in skipped)
    totals.update(row.get("structure", {}).get("verdict", "pass") for row in pool)
    review = [r for r in pool + skipped if r.get("structure", {}).get("verdict") == "review"]
    print(dict(sorted(totals.items())), "review before dedup", len(review))
    if votes:
        kept = {r["id"] for r in pool}
        overrides = {r["id"] for r in pool if r.get("structure", {}).get("retained_by_rating")}
        print("Unmatched ratings", dict(Counter(v for k, v in votes.items() if k not in kept)))
        print("Retained by rating", dict(Counter(votes[k] for k in overrides)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inbox", type=Path, help="Optional frozen inbox, without train or holdouts"
    )
    parser.add_argument("--feedback", type=Path, help="Optional ratings keyed by logical ID")
    args = parser.parse_args()
    if args.feedback and not args.inbox:
        parser.error("--feedback requires --inbox")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        groups = defaultdict(list)
        for kind, name, image in controls():
            groups[kind].append((name, image))
        for kind, images in groups.items():
            folder = root / kind
            (folder / "inbox").mkdir(parents=True)
            for name, image in images:
                image.save(folder / "inbox" / (name + ".png"))
            print(kind, len(images), end=" ")
            report(folder, {})
        if args.inbox:
            folder = root / "real"
            inbox = folder / "inbox"
            inbox.mkdir(parents=True)
            for src in args.inbox.rglob("*"):
                if src.suffix.lower() in SUFFIXES and src.is_file() and not src.is_symlink():
                    dst = inbox / src.relative_to(args.inbox)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dst)
            print("Inbox without ratings", end=" ")
            report(folder, {})
            if args.feedback:
                print("Inbox with ratings", end=" ")
                report(folder, json.loads(args.feedback.read_text(encoding="utf-8-sig")))


if __name__ == "__main__":
    main()
