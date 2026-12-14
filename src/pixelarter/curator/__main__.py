"""Maintenance commands for an isolated Curator workspace."""

import argparse
import json
from pathlib import Path

from pixelarter.curator.build import build, review
from pixelarter.curator.feeds import FEEDS
from pixelarter.curator.harvest import collect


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
    args = parser.parse_args()
    if (args.feed and not args.collect) or (args.collect and args.tag):
        parser.error("Use --feed with --collect and --tag with --fetch")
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
    print(json.dumps(build(folder), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
