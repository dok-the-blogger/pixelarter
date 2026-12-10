"""Deploy only tracked browser application files to the private preview Space."""

import argparse
import re
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

SPACE = "DOKtheblogger/Pixelarter"
ROOT = Path(__file__).resolve().parents[1] / "space"
SUPPORT_MODULES = ("pixelarter-worker.mjs", "palette-extractor.mjs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Commit the listed source files")
    args = parser.parse_args()
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    scripts = re.findall(r'<script\b[^>]*\bsrc="\./([A-Za-z0-9_.-]+\.js)"', html)
    if len(scripts) != 1:
        raise ValueError("Expected exactly one local JavaScript bundle")
    names = ["README.md", "index.html", scripts[0], *SUPPORT_MODULES]
    for name in names:
        if not (ROOT / name).is_file():
            raise FileNotFoundError(ROOT / name)
    print(f"Target: https://huggingface.co/spaces/{SPACE}")
    print("Code only:", ", ".join(names))
    if not args.apply:
        print("Dry run: no upload. Pass --apply to deploy.")
        return
    api = HfApi()
    if api.whoami()["name"].lower() != "doktheblogger":
        raise RuntimeError("Unexpected Hugging Face account")
    info = api.repo_info(repo_id=SPACE, repo_type="space")
    if info.private is not True:
        raise RuntimeError("Preview Space must be private")
    result = api.create_commit(
        repo_id=SPACE,
        repo_type="space",
        operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(ROOT / name)) for name in names],
        parent_commit=info.sha,
        commit_message="Deploy Pixelarter two-pass browser source",
    )
    print(result.commit_url)


if __name__ == "__main__":
    main()
