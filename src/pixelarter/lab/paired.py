"""Compact Paired benchmark suite loader/manifest for Pixelarter Lab (calib43 / calib45)."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from pixelarter.calib43.evaluator import select_works as select_calib43_works
from pixelarter.calib45.evaluator import CASES as CALIB_CASES
from pixelarter.calib45.evaluator import load_works as load_calib45_works
from pixelarter.lab.registry import atomic_write_json, sha256_file

PAIRED_SUITE_SCHEMA_VERSION = 1

# Curated 12-work slice spanning all 5 pixel-art families in calib43.
DEFAULT_COMPACT_CALIB43_WORKS: tuple[str, ...] = (
    "cavestory-nx__font-4-0",
    "cdda-retrodays__t-grass-tall-0",
    "cdda-retrodays__t-wall-metal-season-spring-t-con",
    "gbstudio-retro__gbs-var",
    "gbstudio-retro__sample-town",
    "gbstudio-retro__stars",
    "opengfx-iso__airport-hangar-c1",
    "opengfx-iso__extra-gui-exclusive",
    "opengfx-iso__tree-wide-01-leaf-gimp",
    "opensurge-16bit__good-neighbors",
    "opensurge-16bit__salamander-boss",
    "opensurge-16bit__waterworks-zone-outdoors-c1",
)

# One representative degradation per balanced calib43 bucket (clean, resize, jpeg, blur, blur+jpeg).
DEFAULT_COMPACT_CASES: tuple[str, ...] = (
    "clean",
    "xy",
    "jpeg70_420",
    "blur08",
    "blur05_jpeg70_420",
)




def _archive_image(archive: zipfile.ZipFile, name: str, mode: str, expected_sha: str) -> np.ndarray:
    with Image.open(io.BytesIO(archive.read(name))) as img:
        raster = np.array(img.convert(mode))
    if expected_sha and hashlib.sha256(raster.tobytes()).hexdigest() != expected_sha:
        raise ValueError(f"Reference archive image SHA-256 mismatch for {name!r}")
    return raster


def load_reference_archive_works(archive_path: Path) -> list[Any]:
    """Load arbitrary-size calib45-format reference ZIP archive (e.g. strictly local calib_art)."""
    works: list[Any] = []
    with zipfile.ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read("reference.json"))
        for info in manifest["works"]:
            key = str(info["id"])
            rgba = _archive_image(
                archive, f"targets/{key}.png", "RGBA", str(info.get("target_rgba_sha256", ""))
            )
            visible = rgba[:, :, 3] != 0
            if "visible" in info and int(visible.sum()) != int(info["visible"]):
                raise ValueError(f"Reference archive visible count mismatch for {key!r}")
            input_shas = info.get("input_rgb_sha256", {})
            inputs = {
                case: _archive_image(
                    archive, f"inputs/{key}/{case}.png", "RGB", str(input_shas.get(case, ""))
                )
                for case in CALIB_CASES
                if f"inputs/{key}/{case}.png" in archive.namelist()
            }
            palette = np.array(
                [list(bytes.fromhex(color)) for color in info["palette"]], dtype=np.int32
            )
            works.append((info, rgba, visible, palette, inputs))
    if not works:
        raise ValueError(f"Reference archive contains no works: {archive_path}")
    return works


def _calib43_manifest_and_sha() -> tuple[dict[str, Any], str]:
    raw = files("pixelarter.calib43").joinpath("benchmark.json").read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _resolve_verified_archive(suite_path: Path, spec: dict[str, Any]) -> tuple[Path, str]:
    raw_archive_path = spec.get("archive_path")
    if not raw_archive_path:
        raise ValueError("paired_suite.json must define 'archive_path'")
    archive_path = Path(raw_archive_path)
    if not archive_path.is_absolute():
        archive_path = (suite_path.parent / archive_path).resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(f"Paired benchmark archive not found: {archive_path}")

    actual_sha = sha256_file(archive_path)
    expected_sha = str(spec.get("archive_sha256", "")).strip().lower()
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(
            f"Paired archive SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
        )
    return archive_path, actual_sha


def _select_requested_works(
    works: list[Any],
    requested_ids: list[str],
    benchmark: str,
) -> list[Any]:
    if not requested_ids:
        return works
    by_id = {w[0]["id"]: w for w in works}
    missing = [wid for wid in requested_ids if wid not in by_id]
    if missing:
        raise ValueError(f"Unknown paired work_ids for {benchmark}: {missing}")
    return [by_id[wid] for wid in requested_ids]


def write_paired_suite_manifest(
    archive_path: Path,
    output_manifest_path: Path,
    *,
    benchmark: str = "calib43",
    preset: str = "compact",
    work_ids: list[str] | tuple[str, ...] | None = None,
    cases: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Create a verified `paired_suite.json` pointing to a calib43/calib45 reference archive."""
    if benchmark not in ("calib43", "calib45", "calib_art"):
        raise ValueError(f"Unsupported paired benchmark: {benchmark!r}")
    if preset not in ("compact", "full"):
        raise ValueError(f"Unsupported paired preset: {preset!r}")

    resolved_archive = Path(archive_path)
    if not resolved_archive.is_file():
        raise FileNotFoundError(f"Paired benchmark archive not found: {resolved_archive}")
    archive_sha = sha256_file(resolved_archive)

    if work_ids is not None:
        selected_works = list(work_ids)
    elif preset == "compact" and benchmark == "calib43":
        selected_works = list(DEFAULT_COMPACT_CALIB43_WORKS)
    else:
        selected_works = []

    if cases is not None:
        selected_cases = list(cases)
    elif preset == "compact":
        selected_cases = list(DEFAULT_COMPACT_CASES)
    else:
        selected_cases = list(CALIB_CASES)

    for case in selected_cases:
        if case not in CALIB_CASES:
            raise ValueError(f"Unknown paired benchmark case: {case!r}")

    manifest: dict[str, Any] = {
        "schema_version": PAIRED_SUITE_SCHEMA_VERSION,
        "benchmark": benchmark,
        "preset": preset,
        "archive_path": str(resolved_archive),
        "archive_sha256": archive_sha,
        "cases": selected_cases,
        "work_ids": selected_works,
    }
    atomic_write_json(output_manifest_path, manifest)
    return manifest


def load_paired_suite(suite_path: Path) -> tuple[str, str, list[dict[str, Any]]]:
    """Load and verify a Paired benchmark suite from `paired_suite.json`.

    Returns `(benchmark_name, benchmark_sha256, paired_works)` ready for
    `LabRunner.evaluate_paired_cases`.
    """
    suite_path = Path(suite_path)
    spec = json.loads(suite_path.read_text(encoding="utf-8"))
    benchmark = str(spec.get("benchmark", "calib43"))
    if benchmark not in ("calib43", "calib45", "calib_art"):
        raise ValueError(f"Unsupported paired benchmark: {benchmark!r}")

    archive_path, actual_archive_sha = _resolve_verified_archive(suite_path, spec)
    if benchmark == "calib_art":
        works = load_reference_archive_works(archive_path)
    else:
        works = load_calib45_works(archive_path)
    if benchmark == "calib43":
        calib43_manifest, benchmark_sha = _calib43_manifest_and_sha()
        if actual_archive_sha != calib43_manifest["archive_sha256"]:
            raise ValueError("Paired archive SHA-256 does not match frozen calib43 benchmark.json")
        works = select_calib43_works(works, calib43_manifest)
    else:
        benchmark_sha = actual_archive_sha

    works = _select_requested_works(works, spec.get("work_ids") or [], benchmark)
    requested_cases = spec.get("cases") or list(CALIB_CASES)
    invalid_cases = [c for c in requested_cases if c not in CALIB_CASES]
    if invalid_cases:
        raise ValueError(f"Unknown paired cases: {invalid_cases}")

    paired_works: list[dict[str, Any]] = []
    for info, rgba, _visible, palette, inputs in works:
        work_id = str(info["id"])
        paired_works.append(
            {
                "id": work_id,
                "title": str(info.get("title") or work_id),
                "artist": str(info.get("artist") or info.get("source") or ""),
                "target_rgba": np.ascontiguousarray(rgba, dtype=np.uint8),
                "palette_rgb": np.ascontiguousarray(palette, dtype=np.uint8),
                "inputs": {
                    case: np.ascontiguousarray(inputs[case], dtype=np.uint8)
                    for case in requested_cases
                },
            }
        )

    return benchmark, benchmark_sha, paired_works
