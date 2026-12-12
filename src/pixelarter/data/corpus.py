"""Corpus merging, holdout-safe deduplication, and manifest loading for .pixelart datasets."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from pixelarter.data.grid_audit import audit_native_1x_grid
from pixelarter.formats.pixelart import load_pixelart
from pixelarter.formats.png import hex_to_rgb
from pixelarter.palette.registry import get_builtin_palette

DEFAULT_DHASH_THRESHOLD = 8


@dataclass(frozen=True, slots=True)
class CorpusMergeReport:
    """Deterministic summary produced by `merge_corpora`."""

    output_manifest: str
    dataset_sha256: str
    included_works: int
    scanned_candidates: int
    excluded_works_indexed: int
    dropped_excluded_exact: int
    dropped_excluded_near: int
    dropped_duplicate_exact: int
    dropped_duplicate_near: int
    dhash_threshold: int
    include_sources: list[str]
    exclude_sources: list[str]
    dropped_non_1x: int = 0
    filter_non_1x: bool = False
    dropped_non_1x_works: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _iter_pixelart_files(root: Path) -> list[Path]:
    if root.is_file():
        if root.suffix.lower() == ".jsonl":
            return load_manifest_paths(root)
        if root.suffix.lower() == ".pixelart":
            return [root]
        raise ValueError(f"Unsupported corpus input file: {root}")
    if not root.exists():
        raise FileNotFoundError(f"Corpus path does not exist: {root}")
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pixelart"
    )


def _parse_manifest_record(
    record: dict, manifest: Path, line_no: int, base_dir: Path
) -> tuple[Path, str | None]:
    rel_or_abs = record.get("path")
    if not isinstance(rel_or_abs, str) or not rel_or_abs.strip():
        raise ValueError(f"{manifest}:{line_no}: missing non-empty 'path' field")
    raw_pool = record.get("pool")
    pool: str | None = None
    if raw_pool is not None:
        if not isinstance(raw_pool, str) or not raw_pool.strip():
            raise ValueError(f"{manifest}:{line_no}: 'pool' must be a non-empty string")
        pool = raw_pool.strip()
    candidate = Path(rel_or_abs)
    if not candidate.is_absolute():
        candidate = (base_dir / candidate).resolve()
    if not candidate.is_file():
        raise FileNotFoundError(f"{manifest}:{line_no}: referenced work not found: {candidate}")
    return candidate, pool


def load_manifest_entries(manifest_path: str | Path) -> list[tuple[Path, str | None]]:
    """Load and resolve `(path, optional_pool)` entries from a JSONL corpus manifest."""
    manifest = Path(manifest_path)
    if not manifest.is_file():
        raise FileNotFoundError(f"Corpus manifest not found: {manifest}")
    base_dir = manifest.parent
    entries: list[tuple[Path, str | None]] = []
    with manifest.open(encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{manifest}:{line_no}: invalid JSON: {exc}") from exc
            entries.append(_parse_manifest_record(record, manifest, line_no, base_dir))
    if not entries:
        raise ValueError(f"Corpus manifest contains no works: {manifest}")
    return entries


def load_manifest_paths(manifest_path: str | Path) -> list[Path]:
    """Load and resolve .pixelart work paths from a JSONL corpus manifest."""
    return [path for path, _ in load_manifest_entries(manifest_path)]


def resolve_pixelart_sources_with_pools(
    data_dir: str | Path,
    manifest_path: str | Path | None = None,
) -> tuple[list[Path], list[str | None]]:
    """Resolve training .pixelart files and optional per-work pool labels."""
    if manifest_path is not None and str(manifest_path).strip():
        entries = load_manifest_entries(manifest_path)
        return [p for p, _ in entries], [pool for _, pool in entries]
    target = Path(data_dir)
    if target.is_file() and target.suffix.lower() == ".jsonl":
        entries = load_manifest_entries(target)
        return [p for p, _ in entries], [pool for _, pool in entries]
    paths = sorted(
        path
        for path in target.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pixelart"
    )
    return paths, [None] * len(paths)


def resolve_pixelart_sources(
    data_dir: str | Path,
    manifest_path: str | Path | None = None,
) -> list[Path]:
    """Resolve training .pixelart files from an explicit manifest, a .jsonl path, or a directory."""
    paths, _ = resolve_pixelart_sources_with_pools(data_dir, manifest_path=manifest_path)
    return paths


def _decode_work_bundle(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int | None]:
    work = load_pixelart(str(path))
    colors = get_builtin_palette(work.palette_id) if work.palette_mode == "builtin" else work.palette
    palette = np.array([hex_to_rgb(color) for color in colors], dtype=np.uint8)
    rgb = palette[work.indices]
    if work.transparent_index is None:
        visible = np.ones(work.indices.shape, dtype=bool)
    else:
        visible = work.indices != work.transparent_index
    return work.indices, rgb, visible, len(palette), work.transparent_index


def pixel_content_sha256(rgb: np.ndarray, visible_mask: np.ndarray) -> str:
    """Compute a palette-order-independent SHA-256 over logical dimensions, RGB, and visibility."""
    h, w, _ = rgb.shape
    hasher = hashlib.sha256()
    hasher.update(f"{w}x{h}:".encode("ascii"))
    masked_rgb = np.where(visible_mask[:, :, None], rgb, np.uint8(0))
    hasher.update(np.ascontiguousarray(masked_rgb, dtype=np.uint8).tobytes())
    hasher.update(np.ascontiguousarray(visible_mask, dtype=np.uint8).tobytes())
    return hasher.hexdigest()


def dhash64(rgb: np.ndarray) -> int:
    """Compute a 64-bit grayscale difference hash for near-duplicate detection."""
    im = Image.fromarray(rgb, mode="RGB").convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bit)
    return val


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _index_exclusions(exclude_paths: Iterable[str | Path]) -> tuple[set[str], list[int]]:
    exact_hashes: set[str] = set()
    dhashes: list[int] = []
    for raw in exclude_paths:
        for fp in _iter_pixelart_files(Path(raw)):
            _, rgb, vis, _, _ = _decode_work_bundle(fp)
            exact_hashes.add(pixel_content_sha256(rgb, vis))
            dhashes.append(dhash64(rgb))
    return exact_hashes, dhashes


def _classify_candidate(
    p_sha: str,
    dh: int,
    excl_exact: set[str],
    excl_dhashes: list[int],
    seen_exact: set[str],
    seen_dhashes: list[int],
    dhash_threshold: int,
) -> str | None:
    if p_sha in excl_exact:
        return "excluded_exact"
    if dhash_threshold > 0 and any(hamming_distance(dh, ex) <= dhash_threshold for ex in excl_dhashes):
        return "excluded_near"
    if p_sha in seen_exact:
        return "duplicate_exact"
    if dhash_threshold > 0 and any(hamming_distance(dh, prev) <= dhash_threshold for prev in seen_dhashes):
        return "duplicate_near"
    return None


def _format_manifest_path(work_path: Path, manifest_dir: Path, relative_paths: bool) -> str:
    resolved = work_path.resolve()
    if not relative_paths:
        return resolved.as_posix()
    try:
        return Path(os.path.relpath(resolved, manifest_dir.resolve())).as_posix()
    except ValueError:
        return resolved.as_posix()


def _non_1x_audit_record(
    fp: Path,
    indices: np.ndarray,
    pal_size: int,
    transparent_idx: int | None,
    filter_non_1x: bool,
) -> dict | None:
    if not filter_non_1x:
        return None
    audit = audit_native_1x_grid(
        indices,
        pal_size,
        transparent_index=transparent_idx,
        path=fp.as_posix(),
        work_id=fp.stem,
    )
    return None if audit.is_native_1x else audit.to_dict()


def _write_manifest_and_digest(manifest_out: Path, rows: list[dict]) -> str:
    if not rows:
        raise ValueError("Corpus merge produced 0 works after filtering and deduplication")
    with manifest_out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    ds_hasher = hashlib.sha256()
    for p_sha, rel_path in sorted((r["pixel_sha256"], r["path"]) for r in rows):
        ds_hasher.update(f"{p_sha}:{rel_path}\n".encode())
    return ds_hasher.hexdigest()


def merge_corpora(
    include_paths: Sequence[str | Path],
    *,
    exclude_paths: Sequence[str | Path] = (),
    output_manifest: str | Path,
    summary_path: str | Path | None = None,
    dhash_threshold: int = DEFAULT_DHASH_THRESHOLD,
    relative_paths: bool = True,
    filter_non_1x: bool = False,
) -> CorpusMergeReport:
    """Merge .pixelart corpora into a deduplicated, holdout-clean JSONL manifest."""
    if not include_paths:
        raise ValueError("At least one include path is required")
    if dhash_threshold < 0:
        raise ValueError(f"dhash_threshold must be >= 0, got {dhash_threshold}")

    manifest_out = Path(output_manifest)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)

    excl_exact, excl_dhashes = _index_exclusions(exclude_paths)
    seen_exact: set[str] = set()
    seen_dhashes: list[int] = []

    rows: list[dict] = []
    scanned = 0
    drops = {
        "excluded_exact": 0,
        "excluded_near": 0,
        "duplicate_exact": 0,
        "duplicate_near": 0,
        "non_1x": 0,
    }
    dropped_non_1x_works: list[dict] = []

    for src_raw in include_paths:
        src_path = Path(src_raw)
        for fp in _iter_pixelart_files(src_path):
            scanned += 1
            indices, rgb, vis, pal_size, transparent_idx = _decode_work_bundle(fp)
            non_1x_record = _non_1x_audit_record(fp, indices, pal_size, transparent_idx, filter_non_1x)
            if non_1x_record is not None:
                drops["non_1x"] += 1
                dropped_non_1x_works.append(non_1x_record)
                continue

            p_sha = pixel_content_sha256(rgb, vis)
            dh = dhash64(rgb)

            drop_reason = _classify_candidate(
                p_sha, dh, excl_exact, excl_dhashes, seen_exact, seen_dhashes, dhash_threshold
            )
            if drop_reason is not None:
                drops[drop_reason] += 1
                continue

            seen_exact.add(p_sha)
            seen_dhashes.append(dh)
            file_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
            rel_path = _format_manifest_path(fp, manifest_out.parent, relative_paths)
            rows.append(
                {
                    "work_id": fp.stem,
                    "path": rel_path,
                    "source": src_path.as_posix(),
                    "width": int(rgb.shape[1]),
                    "height": int(rgb.shape[0]),
                    "palette_size": int(pal_size),
                    "pixel_sha256": p_sha,
                    "file_sha256": file_sha,
                    "dhash": f"{dh:016x}",
                }
            )

    dataset_sha256 = _write_manifest_and_digest(manifest_out, rows)

    report = CorpusMergeReport(
        output_manifest=manifest_out.as_posix(),
        dataset_sha256=dataset_sha256,
        included_works=len(rows),
        scanned_candidates=scanned,
        excluded_works_indexed=len(excl_dhashes),
        dropped_excluded_exact=drops["excluded_exact"],
        dropped_excluded_near=drops["excluded_near"],
        dropped_duplicate_exact=drops["duplicate_exact"],
        dropped_duplicate_near=drops["duplicate_near"],
        dhash_threshold=dhash_threshold,
        include_sources=[Path(p).as_posix() for p in include_paths],
        exclude_sources=[Path(p).as_posix() for p in exclude_paths],
        dropped_non_1x=drops["non_1x"],
        filter_non_1x=filter_non_1x,
        dropped_non_1x_works=dropped_non_1x_works,
    )

    if summary_path is not None:
        summary_out = Path(summary_path)
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return report
