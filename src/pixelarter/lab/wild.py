"""Wild (reference-free) JPEG suite import, grid sampling, and preset bookmarks."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from pixelarter.inference.grid import _medoid
from pixelarter.lab.cache import hash_palette_ordered, hash_rgb_bytes
from pixelarter.lab.registry import atomic_write_json, sha256_file

WILD_SUITE_SCHEMA_VERSION = 1

DEFAULT_WILD_BOOKMARKS: dict[str, list[dict[str, Any]]] = {
    "1": [{"label": "Земля под портретом в шляпе", "x": 26, "y": 234, "size": 32}],
    "4": [{"label": "Зубы дракона", "x": 149, "y": 171, "size": 32}],
}


@dataclass
class WildBookmark:
    """Saved zero-based grid coordinate bookmark for visual inspection."""

    label: str
    x: int
    y: int
    size: int = 32


@dataclass
class WildModeInput:
    """One gridded RGB input (e.g. `medoid` or `mean`) with verified raw RGB hash."""

    mode: str
    input_grid_path: str
    raw_input_rgb_sha256: str
    png_file_sha256: str
    width: int
    height: int


@dataclass
class WildWork:
    """One Wild JPEG work with fixed grid geometry, palette, modes, and bookmarks."""

    id: str
    title: str
    source_path: str
    source_sha256: str
    grid_width: int
    grid_height: int
    cell_size: int
    sample_side: int
    palette_rgb: list[list[int]]
    palette_sha256: str
    modes: dict[str, WildModeInput] = field(default_factory=dict)
    bookmarks: list[WildBookmark] = field(default_factory=list)


def sample_grid_from_source(
    source_rgb: np.ndarray,
    grid_width: int,
    grid_height: int,
    cell_size: int,
    sample_side: int,
    mode: str = "medoid",
) -> np.ndarray:
    """Downsample a source image onto a fixed (grid_height, grid_width) grid."""
    if mode not in ("medoid", "mean"):
        raise ValueError(f"Unsupported grid sampling mode: {mode!r}")
    arr = np.asarray(source_rgb, dtype=np.uint8)
    pad = max(0, (cell_size - sample_side) // 2)
    out = np.empty((grid_height, grid_width, 3), dtype=np.uint8)
    orders: dict[tuple[int, int], np.ndarray] = {}
    for gy in range(grid_height):
        y0 = gy * cell_size + pad
        y1 = min(arr.shape[0], y0 + sample_side)
        for gx in range(grid_width):
            x0 = gx * cell_size + pad
            x1 = min(arr.shape[1], x0 + sample_side)
            block = arr[y0:y1, x0:x1]
            h, w = block.shape[:2]
            pixels = block.reshape(-1, 3)
            if mode == "mean":
                out[gy, gx] = np.floor(pixels.mean(axis=0) + 0.5).clip(0, 255).astype(np.uint8)
            else:
                if (h, w) not in orders:
                    yy, xx = np.indices((h, w))
                    distance = (2 * yy - h + 1) ** 2 + (2 * xx - w + 1) ** 2
                    orders[(h, w)] = np.argsort(distance.ravel(), kind="stable")
                ordered = pixels[orders[(h, w)]]
                weights = np.ones(len(ordered), dtype=np.float64)
                out[gy, gx] = _medoid(ordered, weights).astype(np.uint8)
    return out


def _load_rgb_array(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.ascontiguousarray(img.convert("RGB"), dtype=np.uint8)


def _resolve_work_bookmarks(work_id: str, raw_bookmarks: list[dict[str, Any]] | None) -> list[WildBookmark]:
    source = raw_bookmarks if raw_bookmarks is not None else DEFAULT_WILD_BOOKMARKS.get(work_id, [])
    return [
        WildBookmark(
            label=str(item["label"]),
            x=int(item["x"]),
            y=int(item["y"]),
            size=int(item.get("size", 32)),
        )
        for item in source
    ]


def _import_mode(
    base_dir: Path,
    work_id: str,
    mode: str,
    source_path: Path,
    grid_w: int,
    grid_h: int,
    cell_size: int,
    sample_side: int,
) -> WildModeInput:
    grid_png = base_dir / work_id / mode / "input-grid.png"
    if grid_png.is_file():
        rgb = _load_rgb_array(grid_png)
        png_sha = sha256_file(grid_png)
        rel_path = str(grid_png)
    else:
        src_rgb = _load_rgb_array(source_path)
        rgb = sample_grid_from_source(src_rgb, grid_w, grid_h, cell_size, sample_side, mode=mode)
        grid_png.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb, mode="RGB").save(grid_png, format="PNG")
        png_sha = sha256_file(grid_png)
        rel_path = str(grid_png)
    if rgb.shape[:2] != (grid_h, grid_w):
        raise ValueError(
            f"Wild work {work_id}/{mode} grid shape {rgb.shape[:2]} != expected {(grid_h, grid_w)}"
        )
    return WildModeInput(
        mode=mode,
        input_grid_path=rel_path,
        raw_input_rgb_sha256=hash_rgb_bytes(rgb),
        png_file_sha256=png_sha,
        width=grid_w,
        height=grid_h,
    )


def import_wild_manifest(
    manifest_path: Path,
    output_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Import a field comparison manifest, recomputing uncompressed raw RGB hashes."""
    manifest_path = Path(manifest_path)
    base_dir = manifest_path.parent
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    works: list[WildWork] = []

    for item in raw.get("works", []):
        work_id = str(item["id"])
        grid_w, grid_h = int(item["grid"][0]), int(item["grid"][1])
        cell_size = int(item["cell_size"])
        sample_side = int(item.get("sample_side", cell_size))
        source_path = base_dir / work_id / "source.jpg"
        if not source_path.is_file():
            source_path = base_dir / str(item["source"])
        source_sha = sha256_file(source_path) if source_path.is_file() else str(item.get("source_sha256", ""))
        palette = [[int(c[0]), int(c[1]), int(c[2])] for c in item["palette_rgb"]]
        pal_sha = hash_palette_ordered(np.asarray(palette, dtype=np.uint8))

        modes: dict[str, WildModeInput] = {}
        for mode_name in item.get("modes", {"medoid": {}, "mean": {}}):
            modes[mode_name] = _import_mode(
                base_dir=base_dir,
                work_id=work_id,
                mode=mode_name,
                source_path=source_path,
                grid_w=grid_w,
                grid_h=grid_h,
                cell_size=cell_size,
                sample_side=sample_side,
            )

        works.append(
            WildWork(
                id=work_id,
                title=str(item.get("title", f"Work {work_id}")),
                source_path=str(source_path),
                source_sha256=source_sha,
                grid_width=grid_w,
                grid_height=grid_h,
                cell_size=cell_size,
                sample_side=sample_side,
                palette_rgb=palette,
                palette_sha256=pal_sha,
                modes=modes,
                bookmarks=_resolve_work_bookmarks(work_id, item.get("bookmarks")),
            )
        )

    suite = {
        "schema_version": WILD_SUITE_SCHEMA_VERSION,
        "suite_id": base_dir.name,
        "default_mode": str(raw.get("mode_at_open", "medoid")),
        "source_manifest": str(manifest_path),
        "works": [asdict(w) for w in works],
    }
    if output_manifest_path is not None:
        atomic_write_json(Path(output_manifest_path), suite)
    return suite
