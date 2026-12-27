"""Maintenance commands for an isolated Curator workspace."""

import argparse
import json
from pathlib import Path

from pixelarter.curator.build import build, review
from pixelarter.curator.feeds import FEEDS
from pixelarter.curator.harvest import collect


def parse_feed_caps(items):
    caps = {}
    for raw in items or ():
        if "=" not in raw:
            raise ValueError(f"Expected FEED=N for --feed-cap, got {raw!r}")
        feed, count = raw.split("=", 1)
        name = feed.strip().casefold()
        value = int(count.strip())
        if not name or value < 1:
            raise ValueError(f"Invalid --feed-cap {raw!r}")
        caps[name] = value
    return caps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Curator Lab folder containing curator.json")
    parser.add_argument("--import-feedback", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--commons", help="Search Wikimedia Commons for pixel-art PNGs")
    source.add_argument(
        "--collect",
        action="store_true",
        help="Discover new public PNGs in the built-in collections",
    )
    parser.add_argument(
        "--feed",
        action="append",
        choices=sorted([*FEEDS, "demozoo"]),
        help="Select a collection for --collect, repeat as needed",
    )
    source.add_argument(
        "--fetch", type=Path, help="Search a reviewed JSONL catalogue and fetch matching PNGs"
    )
    parser.add_argument("--tag", action="append", default=[])
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument(
        "--auto-strict-pass",
        action="store_true",
        help="Include unrated native 1x works with structure.verdict=='pass' in train draft",
    )
    parser.add_argument(
        "--draft-limit",
        type=int,
        default=None,
        help="Override draft export limit for this build without mutating curator.json",
    )
    parser.add_argument(
        "--feed-cap",
        action="append",
        default=[],
        help="Cap selected works from a specific feed as FEED=N (e.g. --feed-cap lpc=25)",
    )
    parser.add_argument(
        "--allow-native-dither",
        action="store_true",
        help="With --auto-strict-pass, also admit native 1x works flagged for genuine dither/hatching craft",
    )
    args = parser.parse_args()
    if (args.feed and not args.collect) or (args.collect and args.tag):
        parser.error("Use --feed with --collect and --tag with --fetch")
    try:
        feed_caps = parse_feed_caps(args.feed_cap) if args.feed_cap else None
    except ValueError as exc:
        parser.error(str(exc))
    folder = args.folder.resolve()
    folder.mkdir(exist_ok=True, parents=True)
    if args.import_feedback:
        review(folder, json.loads(args.import_feedback.read_text("utf-8-sig")))
    if args.collect:
        print(json.dumps(collect(folder, args.limit, args.feed), ensure_ascii=False))
    elif args.fetch or args.commons:
        from pixelarter.curator.sources import fetch

        print(
            json.dumps(
                fetch(folder, args.fetch, args.tag, args.limit, args.commons), ensure_ascii=False
            )
        )
    print(
        json.dumps(
            build(
                folder,
                auto_strict_pass=True if args.auto_strict_pass else None,
                allow_native_dither=True if args.allow_native_dither else None,
                limit=args.draft_limit,
                feed_caps=feed_caps,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
