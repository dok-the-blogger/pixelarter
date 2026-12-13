"""Compact Paired benchmark suite loader/manifest for Pixelarter Lab (calib43 / calib45 / calib_art)."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections.abc import Sequence
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from pixelarter.calib43.evaluator import select_works as select_calib43_works
from pixelarter.calib43_quasi.degradations import (
    _quasi_grid_3x_medoid,
)
from pixelarter.calib43_quasi.degradations import (
    _rng_for as _quasi_rng_for,
)
from pixelarter.calib45.evaluator import CASES as CALIB_CASES
from pixelarter.calib45.evaluator import load_works as load_calib45_works
from pixelarter.data.pseudo_pixelart import (
    apply_dither_to_gradient_mush,
    apply_systemic_contour_defects,
)
from pixelarter.formats.pixelart import load_pixelart
from pixelarter.lab.registry import atomic_write_json, sha256_file
from pixelarter.palette.registry import builtin_palette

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

# Stage 8.4 quasi-pixel-art focused benchmark cases (clean, moderate JPEG, light blur, quasi-grid, dither mush, contours).
QUASI_ART_CASES: tuple[str, ...] = (
    "clean",
    "jpeg80_420",
    "blur035",
    "quasi_grid_3x_medoid",
    "dither_mush",
    "contour_craft",
)

ALL_PAIRED_CASES: tuple[str, ...] = tuple(dict.fromkeys((*CALIB_CASES, *QUASI_ART_CASES)))
QUASI_ART_SEED_VERSION = "calib_art_quasi_v1"


def _jpeg_roundtrip(img: Image.Image, quality: int, subsampling: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, subsampling=subsampling)
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert("RGB")


_JPEG_CASES = {"jpeg70_420": (70, 2), "jpeg80_420": (80, 2), "jpeg80_444": (80, 0)}
_BLUR_RADII = {"blur035": 0.35, "blur05": 0.5, "blur08": 0.8}


def _synthesize_paired_case(rgb_img: Image.Image, case: str, *, work_id: str = "") -> np.ndarray:
    w, h = rgb_img.size
    if case == "clean":
        out = rgb_img
    elif case in ("x", "y", "xy"):
        size = (max(1, w // 2) if "x" in case else w, max(1, h // 2) if "y" in case else h)
        out = rgb_img.resize(size, resample=Image.Resampling.BILINEAR).resize(
            (w, h), resample=Image.Resampling.BILINEAR
        )
    elif case in _JPEG_CASES:
        quality, subsampling = _JPEG_CASES[case]
        out = _jpeg_roundtrip(rgb_img, quality=quality, subsampling=subsampling)
    elif case in _BLUR_RADII:
        out = rgb_img.filter(ImageFilter.GaussianBlur(radius=_BLUR_RADII[case]))
    elif case == "blur05_jpeg70_420":
        out = _jpeg_roundtrip(
            rgb_img.filter(ImageFilter.GaussianBlur(radius=0.5)), quality=70, subsampling=2
        )
    elif case in ("quasi_grid_3x_medoid", "dither_mush", "contour_craft"):
        arr = np.ascontiguousarray(np.array(rgb_img.convert("RGB"), dtype=np.uint8))
        rng = _quasi_rng_for(QUASI_ART_SEED_VERSION, work_id, case)
        if case == "quasi_grid_3x_medoid":
            return np.ascontiguousarray(_quasi_grid_3x_medoid(arr, rng), dtype=np.uint8)
        transform = (
            apply_dither_to_gradient_mush
            if case == "dither_mush"
            else apply_systemic_contour_defects
        )
        return np.ascontiguousarray(transform(arr, rng=rng), dtype=np.uint8)
    else:
        raise ValueError(f"Unknown paired benchmark case: {case!r}")
    return np.ascontiguousarray(np.array(out.convert("RGB"), dtype=np.uint8))


def load_pixelart_dir_works(
    works_dir: Path,
    cases: Sequence[str] = DEFAULT_COMPACT_CASES,
    *,
    defer_inputs: bool = False,
) -> tuple[list[Any], str]:
    """Load local `.pixelart` works from a directory and synthesize paired degradation cases."""
    works_dir = Path(works_dir)
    if not works_dir.is_dir():
        raise FileNotFoundError(f"Paired works directory not found: {works_dir}")
    pixelart_files = sorted(works_dir.glob("*.pixelart"))
    if not pixelart_files:
        raise ValueError(f"Paired works directory contains no .pixelart files: {works_dir}")

    hasher = hashlib.sha256()
    hasher.update(f"cases={','.join(cases)}\n".encode())
    works: list[Any] = []
    for path in pixelart_files:
        hasher.update(f"{path.name}:{sha256_file(path)}\n".encode())
        work_id = path.stem
        family = work_id.split("_", 1)[0]
        px = load_pixelart(path)
        colors = (
            builtin_palette(px.palette_id).colors
            if px.palette_mode == "builtin"
            else list(px.palette or ())
        )
        rgb_lut = np.array([list(bytes.fromhex(c.lstrip("#"))) for c in colors], dtype=np.uint8)
        rgba = np.zeros((px.height, px.width, 4), dtype=np.uint8)
        rgba[:, :, :3] = rgb_lut[px.indices]
        rgba[:, :, 3] = 255
        if px.transparent_index is not None:
            mask = px.indices == px.transparent_index
            rgba[mask, :3] = 0
            rgba[mask, 3] = 0

        visible = rgba[:, :, 3] != 0
        if not np.any(visible):
            raise ValueError(f"Paired work {work_id!r} ({path.name}) has no visible pixels")

        used_indices = np.unique(px.indices[visible])
        opaque_palette: list[list[int]] = []
        seen: set[str] = set()
        for idx in used_indices.tolist():
            if px.transparent_index is not None and idx == px.transparent_index:
                continue
            hex6 = colors[idx].lstrip("#").lower()
            if hex6 not in seen:
                seen.add(hex6)
                opaque_palette.append(list(bytes.fromhex(hex6)))
        if not opaque_palette:
            raise ValueError(f"Paired work {work_id!r} ({path.name}) has no visible opaque pixels")

        inputs = {} if defer_inputs else _resolve_work_inputs(rgba, {}, cases, work_id)
        palette = np.array(opaque_palette, dtype=np.int32)
        info = {
            "id": work_id,
            "title": work_id,
            "artist": family,
            "width": px.width,
            "height": px.height,
            "visible": int(visible.sum()),
        }
        works.append((info, rgba, visible, palette, inputs))

    return works, hasher.hexdigest()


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


def _manifest_cases(benchmark: str, preset: str, cases: Sequence[str] | None) -> list[str]:
    if cases is not None:
        selected_cases = list(cases)
    elif preset == "quasi_art" or benchmark == "calib_art_quasi":
        selected_cases = list(QUASI_ART_CASES)
    elif preset == "compact":
        selected_cases = list(DEFAULT_COMPACT_CASES)
    else:
        selected_cases = list(CALIB_CASES)

    for case in selected_cases:
        if case not in ALL_PAIRED_CASES:
            raise ValueError(f"Unknown paired benchmark case: {case!r}")

    return selected_cases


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
    if benchmark not in ("calib43", "calib45", "calib_art", "calib_art_quasi"):
        raise ValueError(f"Unsupported paired benchmark: {benchmark!r}")
    if preset not in ("compact", "full", "quasi_art"):
        raise ValueError(f"Unsupported paired preset: {preset!r}")

    resolved_archive = Path(archive_path).resolve()
    if not resolved_archive.is_file():
        raise FileNotFoundError(f"Paired benchmark archive not found: {resolved_archive}")
    archive_sha = sha256_file(resolved_archive)

    if work_ids is not None:
        selected_works = list(work_ids)
    elif preset == "compact" and benchmark == "calib43":
        selected_works = list(DEFAULT_COMPACT_CALIB43_WORKS)
    else:
        selected_works = []

    selected_cases = _manifest_cases(benchmark, preset, cases)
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


def _resolve_work_inputs(
    rgba: np.ndarray,
    inputs: dict[str, np.ndarray],
    requested_cases: Sequence[str],
    work_id: str,
) -> dict[str, np.ndarray]:
    rgb_img: Image.Image | None = None
    resolved: dict[str, np.ndarray] = {}
    for case in requested_cases:
        if case in inputs:
            resolved[case] = np.ascontiguousarray(inputs[case], dtype=np.uint8)
        else:
            if rgb_img is None:
                rgb_img = Image.fromarray(rgba[:, :, :3], mode="RGB")
            resolved[case] = np.ascontiguousarray(
                _synthesize_paired_case(rgb_img, case, work_id=work_id),
                dtype=np.uint8,
            )
    return resolved


def _screen_subset(
    works: list[Any], cases: list[str], benchmark: str, digest: str, count: int
) -> tuple[list[Any], list[str], str]:
    """Evenly sample the area ranks, including both extremes when possible."""
    if count < 1 or not works:
        raise ValueError("Screen requires a positive work count and a non-empty suite")
    ordered = sorted(works, key=lambda w: (w[1].shape[0] * w[1].shape[1], w[0]["id"]))
    if len({w[0]["id"] for w in works}) != len(works):
        raise ValueError("Duplicate work IDs in screen suite")
    ranks = np.linspace(0, len(ordered) - 1, min(count, len(ordered))).round().astype(int)
    selected = [ordered[i] for i in ranks] if count > 1 else [ordered[len(ordered) // 2]]
    if benchmark == "calib_art_quasi":
        priority = ("clean", "dither_mush", "contour_craft")
        cases = [case for case in cases if case in priority] or cases
    spec = ["screen-v1", benchmark, digest, [w[0]["id"] for w in selected], cases]
    return selected, cases, hashlib.sha256(json.dumps(spec).encode()).hexdigest()


def load_paired_suite(
    suite_path: Path, *, screen_works: int | None = None
) -> tuple[str, str, list[dict[str, Any]]]:
    """Load and verify a Paired benchmark suite from `paired_suite.json`.

    Returns `(benchmark_name, benchmark_sha256, paired_works)` ready for
    `LabRunner.evaluate_paired_cases`.
    """
    suite_path = Path(suite_path)
    spec = json.loads(suite_path.read_text(encoding="utf-8"))
    return _resolve_suite(suite_path, spec, screen_works)


def load_batch_suite(suite_path: Path) -> tuple[str, str, list[dict[str, Any]], bool]:
    """Resolve the same full Paired manifest and validate its optional build settings."""
    spec = json.loads(suite_path.read_text(encoding="utf-8"))
    strokes = spec.get("strokes", False)
    if not isinstance(strokes, bool):
        raise ValueError("paired_suite.json: strokes must be a boolean")
    return (*_resolve_suite(suite_path, spec, None), strokes)


def _resolve_suite(
    suite_path: Path, spec: dict[str, Any], screen_works: int | None
) -> tuple[str, str, list[dict[str, Any]]]:
    benchmark = str(spec.get("benchmark", "calib43"))
    if benchmark not in ("calib43", "calib45", "calib_art", "calib_art_quasi"):
        raise ValueError(f"Unsupported paired benchmark: {benchmark!r}")

    default_cases = QUASI_ART_CASES if benchmark == "calib_art_quasi" else CALIB_CASES
    requested_cases = spec.get("cases") or list(default_cases)
    invalid_cases = [c for c in requested_cases if c not in ALL_PAIRED_CASES]
    if invalid_cases:
        raise ValueError(f"Unknown paired cases: {invalid_cases}")

    raw_works_dir = spec.get("works_dir")
    if raw_works_dir:
        works_dir = Path(raw_works_dir)
        if not works_dir.is_absolute():
            works_dir = (suite_path.parent / works_dir).resolve()
        works, benchmark_sha = load_pixelart_dir_works(
            works_dir, requested_cases, defer_inputs=True
        )
    else:
        archive_path, actual_archive_sha = _resolve_verified_archive(suite_path, spec)
        if benchmark in ("calib_art", "calib_art_quasi"):
            works = load_reference_archive_works(archive_path)
        else:
            works = load_calib45_works(archive_path)
        if benchmark == "calib43":
            calib43_manifest, benchmark_sha = _calib43_manifest_and_sha()
            if actual_archive_sha != calib43_manifest["archive_sha256"]:
                raise ValueError(
                    "Paired archive SHA-256 does not match frozen calib43 benchmark.json"
                )
            works = select_calib43_works(works, calib43_manifest)
        else:
            benchmark_sha = actual_archive_sha

    works = _select_requested_works(works, spec.get("work_ids") or [], benchmark)

    if screen_works is not None:
        works, requested_cases, benchmark_sha = _screen_subset(
            works, requested_cases, benchmark, benchmark_sha, screen_works
        )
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
                "inputs": _resolve_work_inputs(rgba, inputs, requested_cases, work_id),
            }
        )

    return benchmark, benchmark_sha, paired_works


def write_paired_dir_suite_manifest(
    works_dir: Path,
    output_manifest_path: Path,
    *,
    benchmark: str = "calib_art_quasi",
    preset: str = "quasi_art",
    work_ids: list[str] | tuple[str, ...] | None = None,
    cases: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Create a `paired_suite.json` pointing to a local directory of `.pixelart` works."""
    if benchmark not in ("calib_art", "calib_art_quasi"):
        raise ValueError(f"Unsupported directory paired benchmark: {benchmark!r}")
    if preset not in ("compact", "full", "quasi_art"):
        raise ValueError(f"Unsupported paired preset: {preset!r}")

    resolved_dir = Path(works_dir).resolve()
    if not resolved_dir.is_dir():
        raise FileNotFoundError(f"Paired works directory not found: {resolved_dir}")

    selected_cases = _manifest_cases(benchmark, preset, cases)
    manifest: dict[str, Any] = {
        "schema_version": PAIRED_SUITE_SCHEMA_VERSION,
        "benchmark": benchmark,
        "preset": preset,
        "works_dir": str(resolved_dir),
        "cases": selected_cases,
        "work_ids": list(work_ids) if work_ids is not None else [],
    }
    atomic_write_json(output_manifest_path, manifest)
    return manifest
