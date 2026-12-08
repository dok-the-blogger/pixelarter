"""Upload a verified local export to the two PRIVATE Pixelarter repositories."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from huggingface_hub import CommitOperationAdd, HfApi
from safetensors import safe_open

REPO = "DOKtheblogger/Pixelarter"
EXPORT_FILES = ("model.onnx", "model.safetensors", "config.json")


def _validate_export_dir(directory: Path) -> dict[str, Any]:
    for name in EXPORT_FILES:
        file_path = directory / name
        if not file_path.is_file() or not file_path.stat().st_size:
            raise ValueError(f"Missing export: {name}")
    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if hashlib.sha256((directory / "model.onnx").read_bytes()).hexdigest() != cfg["onnx_sha256"]:
        raise ValueError("ONNX checksum mismatch")
    if "synthetic_cpu_check_max_abs_error" not in cfg:
        raise ValueError("Export validation is missing")
    with safe_open(str(directory / "model.safetensors"), framework="pt", device="cpu") as f:
        if not list(f.keys()):
            raise ValueError("Empty weights")
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory
    cfg = _validate_export_dir(directory)

    api = HfApi()
    if api.whoami()["name"].lower() != "doktheblogger":
        raise RuntimeError("Unexpected Hugging Face account")
    for kind in ("model", "space"):
        info = api.repo_info(repo_id=REPO, repo_type=kind)
        if info.private is not True:
            raise RuntimeError(f"{kind} must remain private for this preview")

    message = f"Install private preview: {cfg['model']['name']}, epoch {cfg.get('epoch')}"
    for kind, files in (("model", EXPORT_FILES), ("space", ("model.onnx", "config.json"))):
        info = api.repo_info(repo_id=REPO, repo_type=kind)
        if info.private is not True:
            raise RuntimeError(f"{kind} is no longer private")
        result = api.create_commit(
            repo_id=REPO,
            repo_type=kind,
            operations=[CommitOperationAdd(path_in_repo=n, path_or_fileobj=str(directory / n)) for n in files],
            commit_message=message,
            parent_commit=info.sha,
        )
        print(f"{kind}: {result.commit_url}", flush=True)
    print("Private preview weights uploaded. Browser validation remains required.")


if __name__ == "__main__":
    main()
