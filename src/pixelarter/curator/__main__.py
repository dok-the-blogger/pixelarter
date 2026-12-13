"""Maintenance commands for an isolated Curator workspace."""

import argparse
import json
from pathlib import Path

from pixelarter.curator.build import build, review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Curator Lab folder containing curator.json")
    parser.add_argument("--import-feedback", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--commons", help="Search Wikimedia Commons for CC0 pixel-art PNGs")
    source.add_argument(
        "--fetch", type=Path, help="Search a reviewed JSONL catalogue and fetch matching PNGs"
    )
    parser.add_argument("--tag", action="append", default=[])
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    folder = args.folder.resolve()
    if args.import_feedback:
        review(folder, json.loads(args.import_feedback.read_text("utf-8-sig")))
    if args.fetch or args.commons:
        from pixelarter.curator.sources import fetch

        print(
            json.dumps(
                fetch(folder, args.fetch, args.tag, args.limit, args.commons), ensure_ascii=False
            )
        )
    print(json.dumps(build(folder), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
