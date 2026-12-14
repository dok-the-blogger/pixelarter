"""Batch ingestion and strict validation of inbox_v4 sprite folders into 1x .pixelart works."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from pixelarter.data.corpus import dhash64, pixel_content_sha256
from pixelarter.data.grid_audit import audit_native_1x_grid
from pixelarter.formats.pixelart import save_pixelart
from pixelarter.formats.png import _build_palette_from_image, rgb_to_hex
from pixelarter.inference.grid import sample_grid
from pixelarter.inference.restoration import _source_palette
from pixelarter.ingest.models import PngInspectionResult, Verdict
from pixelarter.ingest.normalizer import collapse_integer_upscale
from pixelarter.ingest.pipeline import inspect_image, load_image_rgba
from pixelarter.models.pixelart import PixelArtImage
from pixelarter.palette.projection import nearest_indices

LOSSLESS_EXTENSIONS = frozenset({".png", ".bmp", ".gif"})
JPEG_EXTENSIONS = frozenset({".jpg", ".jpeg"})
SUPPORTED_EXTENSIONS = LOSSLESS_EXTENSIONS | JPEG_EXTENSIONS
JPEG_MODES = ("off", "classic_medoid")
DEFAULT_MAX_SCALE = 16
LOSSLESS_AUTO_MAX_SCALE = 32
DEFAULT_JPEG_COLORS = 16
DEFAULT_MAX_JPEG_MAE = 6.0
DEFAULT_MAX_JPEG_OUTLIER_PCT = 2.0
DEFAULT_MAX_AA_MAE_LOW_PALETTE = 4.5
DEFAULT_MAX_AA_MAE_HIGH_PALETTE = 2.5
DEFAULT_MAX_AA_OUTLIER_PCT = 0.1
MAX_DITHERING_ORPHAN_RATIO = 0.15
MAX_DITHERING_PALETTE_SIZE = 64
_ORPHAN_REASON_PREFIX = "High ratio of isolated 1px orphan pixels"
_AA_REASON_PREFIX = "Opaque-background RGB anti-aliasing"
_UPSCALE_WARNING_PREFIX = "Strict integer upscale detected"
_RARE_COLORS_WARNING_PREFIX = "High ratio of rare colors"
_TRANSPARENT_BORDER_WARNING = "Transparent border detected."
_STRICT_WARNING_REASON = (
    "Strict pixel-art perfect check failed due to warnings or required normalizations."
)
_ADAPTIVE_K_LADDER = (16, 20, 24, 32, 48, 64, 96, 128, 256)
_AUTO_JPEG_SCALES = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
_MAX_AUTO_SCALE_CANDIDATES = 3


@dataclass
class InboxFileRecord:
    """Validation and conversion record for a single inbox image."""

    source_file: str
    source_format: str
    source_sha256: str
    orig_width: int
    orig_height: int
    accepted: bool
    work_id: str | None = None
    output_path: str | None = None
    cell_size: int | None = None
    phase_offset: tuple[int, int] | None = None
    width: int | None = None
    height: int | None = None
    palette_size: int | None = None
    inspect_verdict: str | None = None
    inspect_score: int | None = None
    pixel_perfect: bool = False
    dithering_relaxed: bool = False
    aa_relaxed: bool = False
    aa_only_candidate: bool = False
    aa_pixel_count: int | None = None
    aa_edge_ratio: float | None = None
    warnings: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    is_native_1x: bool | None = None
    grid_audit_reasons: list[str] = field(default_factory=list)
    jpeg_noise: float | None = None
    mae: float | None = None
    outlier_count: int | None = None
    outlier_pct: float | None = None
    iso_1px_count: int | None = None
    iso_1px_ratio: float | None = None
    dhash: str | None = None
    pixelart_sha256: str | None = None
    content_sha256: str | None = None
    pixelart_size: int | None = None


@dataclass
class InboxIngestReport:
    """Summary report for a completed inbox folder ingestion run."""

    source_dir: str
    output_dir: str
    work_prefix: str
    jpeg_mode: str
    jpeg_colors: int
    jpeg_cell_size: int | None
    max_scale: int
    max_jpeg_mae: float
    max_jpeg_outlier_pct: float
    total_files: int
    accepted_count: int
    rejected_count: int
    manifest_path: str
    manifest_sha256: str
    dataset_sha256: str
    accepted: list[InboxFileRecord] = field(default_factory=list)
    rejected: list[InboxFileRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for bucket in ("accepted", "rejected"):
            for item in data.get(bucket, []):
                item["source_rel"] = item["source_file"]
        return data


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sanitize_work_id(
    prefix: str, stem: str, used: set[str], *, ext_suffix: str | None = None
) -> str:
    clean_prefix = re.sub(r"[^a-zA-Z0-9_-]+", "_", prefix).strip("_") or "work"
    clean_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_") or "item"
    clean_ext = re.sub(r"[^a-zA-Z0-9]+", "", ext_suffix or "").lower()
    base = f"{clean_prefix}_{clean_stem}_{clean_ext}" if clean_ext else f"{clean_prefix}_{clean_stem}"
    candidate = base
    suffix = 2
    while candidate.casefold() in used:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used.add(candidate.casefold())
    return candidate


def _detect_axis_scale(img_rgba: np.ndarray, max_scale: int) -> tuple[int, int]:
    """Detect largest exact uniform block repetition independently along X and Y."""
    h, w = img_rgba.shape[:2]

    def _largest_1d(length: int, axis: int) -> int:
        for s in range(min(max_scale, length), 1, -1):
            if length % s != 0:
                continue
            if axis == 0:
                blocks = img_rgba.reshape(length // s, s, w, -1)
                if np.all(blocks == blocks[:, :1, :, :]):
                    return s
            else:
                blocks = img_rgba.reshape(h, length // s, s, -1)
                if np.all(blocks == blocks[:, :, :1, :]):
                    return s
        return 1

    return _largest_1d(w, axis=1), _largest_1d(h, axis=0)


def _pixelart_to_rgba(art: PixelArtImage) -> np.ndarray:
    """Render an embedded-palette PixelArtImage to an exact RGBA uint8 array."""
    if art.palette is None:
        raise ValueError("Expected embedded palette PixelArtImage")
    lut = np.zeros((len(art.palette), 4), dtype=np.uint8)
    for idx, hex_color in enumerate(art.palette):
        raw = hex_color.lstrip("#")
        lut[idx, 0] = int(raw[0:2], 16)
        lut[idx, 1] = int(raw[2:4], 16)
        lut[idx, 2] = int(raw[4:6], 16)
        lut[idx, 3] = 0 if art.transparent_index == idx else 255
    indices = np.asarray(art.indices, dtype=np.int32)
    return lut[indices]


def _isolated_1px_stats(indices: np.ndarray, transparent_index: int | None) -> tuple[int, float]:
    """Count opaque pixels whose 4-connected neighbors all have a different palette index."""
    h, w = indices.shape
    if h == 0 or w == 0:
        return 0, 0.0
    visible = np.ones((h, w), dtype=bool)
    if transparent_index is not None:
        visible = indices != transparent_index
    vis_count = int(np.sum(visible))
    if vis_count == 0:
        return 0, 0.0
    same = np.zeros((h, w), dtype=bool)
    if h > 1:
        eq_v = (indices[:-1, :] == indices[1:, :]) & visible[:-1, :] & visible[1:, :]
        same[:-1, :] |= eq_v
        same[1:, :] |= eq_v
    if w > 1:
        eq_h = (indices[:, :-1] == indices[:, 1:]) & visible[:, :-1] & visible[:, 1:]
        same[:, :-1] |= eq_h
        same[:, 1:] |= eq_h
    iso = int(np.sum(visible & ~same))
    return iso, float(iso / vis_count)


def _intra_cell_mad(rgb: np.ndarray, cell_size: int) -> float:
    """Measure average within-cell MAD (0..255) relative to each cell's median RGB."""
    h, w, _ = rgb.shape
    gh = h // cell_size
    gw = w // cell_size
    if gh == 0 or gw == 0:
        return 255.0
    cropped = rgb[: gh * cell_size, : gw * cell_size].astype(np.float32)
    blocks = cropped.reshape(gh, cell_size, gw, cell_size, 3).transpose(0, 2, 1, 3, 4)
    flat = blocks.reshape(gh, gw, cell_size * cell_size, 3)
    med = np.median(flat, axis=2, keepdims=True)
    return float(np.mean(np.abs(flat - med)))


def _best_phase_and_contrast(
    rgb: np.ndarray, cell_size: int
) -> tuple[tuple[int, int], float, float]:
    """Find (ox, oy) phase minimizing intra-cell gradient and maximizing boundary contrast."""
    h, w = rgb.shape[:2]
    # Center-crop large rasters to <= 512px per axis for millisecond phase/scale scoring.
    max_dim = 512
    y0 = max(0, (h - max_dim) // 2)
    x0 = max(0, (w - max_dim) // 2)
    # Align crop origin to a multiple of cell_size so offsets stay relative to (0, 0).
    y0 -= y0 % cell_size
    x0 -= x0 % cell_size
    patch = rgb[y0 : min(h, y0 + max_dim), x0 : min(w, x0 + max_dim)].astype(np.float32)
    ph, pw = patch.shape[:2]

    best_phase = (0, 0)
    best_contrast = -1.0
    best_intra = 255.0
    for oy in range(cell_size):
        gh = (ph - oy) // cell_size
        if gh < 4:
            continue
        for ox in range(cell_size):
            gw = (pw - ox) // cell_size
            if gw < 4:
                continue
            sub = patch[oy : oy + gh * cell_size, ox : ox + gw * cell_size]
            blocks = sub.reshape(gh, cell_size, gw, cell_size, 3)
            intra_v = np.mean(np.abs(blocks[:, 1:, :, :, :] - blocks[:, :-1, :, :, :]))
            intra_h = np.mean(np.abs(blocks[:, :, :, 1:, :] - blocks[:, :, :, :-1, :]))
            intra = float(0.5 * (intra_v + intra_h))
            inter_v = np.mean(np.abs(blocks[1:, 0, :, :, :] - blocks[:-1, cell_size - 1, :, :, :]))
            inter_h = np.mean(np.abs(blocks[:, :, 1:, 0, :] - blocks[:, :, :-1, cell_size - 1, :]))
            inter = float(0.5 * (inter_v + inter_h))
            contrast = inter / (intra + 1.0)
            if contrast > best_contrast + 1e-6 or (
                abs(contrast - best_contrast) <= 1e-6 and intra < best_intra - 1e-6
            ):
                best_contrast = contrast
                best_intra = intra
                best_phase = (ox, oy)
    return best_phase, best_contrast, best_intra


def _jpeg_color_candidates(max_colors: int) -> list[int]:
    """Return sorted adaptive palette sizes up to max_colors (exact when <= 16)."""
    if max_colors <= 16:
        return [max_colors]
    ladder = [k for k in _ADAPTIVE_K_LADDER if k <= max_colors]
    if not ladder or ladder[-1] != max_colors:
        ladder.append(max_colors)
    return ladder


def _blocking_warnings(
    res: PngInspectionResult,
    *,
    allow_upscale: bool = False,
    allow_clean_warnings: bool = True,
) -> list[str]:
    """Return warnings that should block acceptance (ignoring benign rev 5 warnings on clean grids)."""
    has_orphan_defect = any(
        r.startswith(("Stray single-occurrence", _ORPHAN_REASON_PREFIX)) for r in res.reasons
    )
    clean_grid = (
        res.grid_phase_offset is None
        and not res.has_mixels
        and not has_orphan_defect
        and res.palette_compliant is not False
        and res.output_suitability_flags.get("clean_alpha", True)
    )
    blocking: list[str] = []
    for w in res.warnings:
        if allow_upscale and w.startswith(_UPSCALE_WARNING_PREFIX):
            continue
        if (
            allow_clean_warnings
            and clean_grid
            and (w.startswith(_RARE_COLORS_WARNING_PREFIX) or w == _TRANSPARENT_BORDER_WARNING)
        ):
            continue
        blocking.append(w)
    return blocking


def _is_clean_with_benign_warnings(
    res: PngInspectionResult,
    *,
    allow_upscale: bool = False,
    allow_clean_warnings: bool = True,
) -> bool:
    """True when inspect_image has no defects and only benign rev 5 warnings on a clean grid."""
    if (
        res.has_rgb_antialiasing
        or res.has_mixels
        or res.grid_phase_offset is not None
        or res.palette_compliant is False
        or not res.output_suitability_flags.get("clean_alpha", True)
    ):
        return False
    if _blocking_warnings(
        res, allow_upscale=allow_upscale, allow_clean_warnings=allow_clean_warnings
    ):
        return False
    real_reasons = [r for r in res.reasons if r != _STRICT_WARNING_REASON]
    if real_reasons:
        return False
    min_score = (
        75
        if any(w.startswith(_RARE_COLORS_WARNING_PREFIX) for w in res.warnings)
        else 100
    )
    return res.score >= min_score


def _is_clean_manual_dithering(
    res: PngInspectionResult,
    *,
    palette_size: int,
    blocking_warnings: list[str] | None = None,
) -> bool:
    """True when inspect_image rejected solely for dense 1x1 manual dithering (zero noise)."""
    warns = (
        blocking_warnings
        if blocking_warnings is not None
        else _blocking_warnings(res, allow_upscale=False)
    )
    if res.has_rgb_antialiasing or warns or not res.reasons:
        return False
    if palette_size > MAX_DITHERING_PALETTE_SIZE:
        return False
    if not all(r.startswith(_ORPHAN_REASON_PREFIX) for r in res.reasons):
        return False
    structure = res.metadata.get("structure", {})
    noise_orphans = int(structure.get("noise_orphan_count", 1))
    orphan_ratio = float(structure.get("orphan_ratio", 1.0))
    min_score = (
        55
        if any(w.startswith(_RARE_COLORS_WARNING_PREFIX) for w in res.warnings)
        else 80
    )
    return (
        noise_orphans == 0
        and orphan_ratio <= MAX_DITHERING_ORPHAN_RATIO
        and res.score >= min_score
    )


def _pattern_review(
    res: PngInspectionResult, rgba: np.ndarray, blocking_warnings: list[str]
) -> bool:
    """Curator-only recovery of dense checker fills and repeating one-pixel hatching."""
    if (
        blocking_warnings
        or len(res.reasons) != 1
        or not res.reasons[0].startswith(("Very low discreteness (", _ORPHAN_REASON_PREFIX))
        or res.metadata["structure"]["noise_orphan_count"]
        or not res.unique_colors
        or res.unique_colors > MAX_DITHERING_PALETTE_SIZE
    ):
        return False
    scale = res.suspected_integer_scale or 1
    grid = rgba[::scale, ::scale]
    if min(grid.shape[:2]) < 2 or not np.all(grid[:, :, 3] == 255):
        return False
    # Compare the four bytes as one key. No channel order or palette assumptions.
    keys = np.ascontiguousarray(grid).view(np.uint32)[:, :, 0]
    if res.reasons[0].startswith(_ORPHAN_REASON_PREFIX):
        # A steep or shallow dotted line can have no equal 8-neighbours.
        # Require exact repetition across the grid, including reflected slopes.
        if min(keys.shape) < 8:
            return False
        return any(
            np.array_equal(view[:-1, :-2], view[1:, 2:])
            for view in (keys, keys.T, keys[:, ::-1], keys.T[:, ::-1])
        )
    a, b = keys[:-1, :-1], keys[:-1, 1:]
    c, d = keys[1:, :-1], keys[1:, 1:]
    return bool(((a == d) & (b == c) & (a != b)).mean() >= 0.60)


def _is_clean_lossless_manual_aa(
    res: PngInspectionResult,
    *,
    palette_size: int,
    non_upscale_warnings: list[str],
) -> bool:
    """True when a lossless PNG/GIF has clean manual 1px AA (+optional 1x1 dither) on a sharp grid."""
    if not (
        res.has_rgb_antialiasing
        and not non_upscale_warnings
        and res.reasons
        and palette_size <= MAX_DITHERING_PALETTE_SIZE
    ):
        return False
    structure = res.metadata.get("structure", {})
    noise_orphans = int(structure.get("noise_orphan_count", 1))
    orphan_ratio = float(structure.get("orphan_ratio", 1.0))
    if noise_orphans != 0:
        return False
    for reason in res.reasons:
        if reason.startswith(_AA_REASON_PREFIX):
            continue
        if (
            reason.startswith(_ORPHAN_REASON_PREFIX)
            and orphan_ratio <= MAX_DITHERING_ORPHAN_RATIO
        ):
            continue
        return False
    return True


def _resolve_max_aa_mae(
    *,
    jpeg_colors: int,
    max_jpeg_mae: float,
    max_aa_mae: float | None,
) -> float:
    """Resolve the strict MAE ceiling for accepting clean manual 1px AA."""
    if max_aa_mae is not None:
        return min(max_jpeg_mae, max_aa_mae)
    default_cap = (
        DEFAULT_MAX_AA_MAE_LOW_PALETTE
        if jpeg_colors <= 24
        else DEFAULT_MAX_AA_MAE_HIGH_PALETTE
    )
    return min(max_jpeg_mae, default_cap)


def _is_clean_manual_aa(
    res: PngInspectionResult,
    *,
    palette_size: int,
    mae: float,
    max_aa_mae: float,
    outlier_pct: float,
    max_aa_outlier_pct: float,
    is_native_1x: bool,
) -> bool:
    """True when a JPEG candidate has clean manual 1px AA (+optional 1x1 dither) under strict gates."""
    if not (
        res.has_rgb_antialiasing
        and is_native_1x
        and mae <= max_aa_mae
        and outlier_pct <= max_aa_outlier_pct
        and not _blocking_warnings(res, allow_upscale=False)
        and res.reasons
    ):
        return False
    structure = res.metadata.get("structure", {})
    noise_orphans = int(structure.get("noise_orphan_count", 1))
    orphan_ratio = float(structure.get("orphan_ratio", 1.0))
    if noise_orphans != 0:
        return False
    for reason in res.reasons:
        if reason.startswith(_AA_REASON_PREFIX):
            continue
        if (
            reason.startswith(_ORPHAN_REASON_PREFIX)
            and palette_size <= MAX_DITHERING_PALETTE_SIZE
            and orphan_ratio <= MAX_DITHERING_ORPHAN_RATIO
        ):
            continue
        return False
    return True


def _is_aa_only_candidate(
    res: PngInspectionResult,
    *,
    palette_size: int,
    mae: float,
    max_jpeg_mae: float,
    outlier_pct: float,
    max_jpeg_outlier_pct: float,
    is_native_1x: bool,
) -> bool:
    """True when a JPEG candidate passed MAE/outliers/1x-grid and failed only RGB AA (+dither)."""
    return _is_clean_manual_aa(
        res,
        palette_size=palette_size,
        mae=mae,
        max_aa_mae=max_jpeg_mae,
        outlier_pct=outlier_pct,
        max_aa_outlier_pct=max_jpeg_outlier_pct,
        is_native_1x=is_native_1x,
    )


def _quantize_sampled_grid(
    source_img: Image.Image,
    sampled: Image.Image,
    means: Image.Image,
    *,
    cell_size: int,
    colors: int,
) -> PixelArtImage:
    """Index a pre-sampled medoid grid to `colors` entries (bit-exact with restore_image)."""
    rgba = np.asarray(means)
    visible = rgba[:, :, 3] > 0
    indices = np.zeros(visible.shape, dtype=np.uint8)
    palette: list[str] = []
    transparent_index: int | None = None
    if visible.any():
        limit = colors - int(not visible.all())
        if not limit:
            raise ValueError("Visible and transparent cells need at least two palette entries.")
        rgb_palette = _source_palette(source_img, rgba[visible, :3], limit)
        palette = [rgb_to_hex(*color) for color in rgb_palette]
        prediction = sampled.convert("RGB")
        pixels = np.asarray(prediction).reshape(-1, 3)
        flat = indices.ravel()
        for region, slots in nearest_indices(pixels, rgb_palette):
            flat[region] = slots
    if not visible.all():
        transparent_index = len(palette)
        palette.append("#000000")
        indices[~visible] = transparent_index
    return PixelArtImage(
        width=sampled.width,
        height=sampled.height,
        palette_mode="embedded",
        palette_id=None,
        palette=palette,
        indices=indices,
        transparent_index=transparent_index,
        metadata={"cell_size": cell_size, "cell_method": "medoid"},
    )


def _evaluate_lossless(
    path: Path,
    source_sha256: str,
    work_id: str,
    max_scale: int,
    *,
    allow_manual_aa: bool = True,
    review_patterns: bool = False,
) -> tuple[PixelArtImage | None, InboxFileRecord]:
    img_rgba = load_image_rgba(str(path))
    orig_h, orig_w = img_rgba.shape[:2]
    rec = InboxFileRecord(
        source_file=path.name,
        source_format=path.suffix.lower().lstrip("."),
        source_sha256=source_sha256,
        orig_width=orig_w,
        orig_height=orig_h,
        accepted=False,
    )

    effective_max_scale = (
        max(max_scale, LOSSLESS_AUTO_MAX_SCALE) if max_scale >= DEFAULT_MAX_SCALE else max_scale
    )
    scale_x, scale_y = _detect_axis_scale(img_rgba, effective_max_scale)
    if scale_x != scale_y:
        rec.reasons.append(
            f"Non-square integer pixel grid detected (scale_x={scale_x}, scale_y={scale_y})."
        )
        return None, rec

    res = inspect_image(
        img_rgba,
        max_scale=effective_max_scale,
        strict=True,
        allow_strict_upscale=True,
    )
    aa_info = res.metadata.get("rgb_antialiasing", {})
    rec.aa_pixel_count = int(aa_info.get("aa_pixel_count", 0))
    rec.aa_edge_ratio = round(float(aa_info.get("aa_edge_ratio", 0.0)), 4)
    rec.inspect_verdict = res.verdict.value
    rec.inspect_score = res.score
    rec.pixel_perfect = res.pixel_perfect
    rec.warnings = list(res.warnings)
    rec.reasons = list(res.reasons)

    if res.grid_phase_offset is not None:
        rec.reasons.append(f"Shifted pixel grid phase offset detected ({res.grid_phase_offset}).")
        return None, rec

    blocking_warnings = _blocking_warnings(res, allow_upscale=True)
    unique_colors = int(res.unique_colors or len(np.unique(img_rgba.reshape(-1, 4), axis=0)))
    dither_ok = _is_clean_manual_dithering(
        res, palette_size=unique_colors, blocking_warnings=blocking_warnings
    )
    pattern = review_patterns and _pattern_review(res, img_rgba, blocking_warnings)
    dither_ok = dither_ok or pattern
    aa_ok = allow_manual_aa and _is_clean_lossless_manual_aa(
        res, palette_size=unique_colors, non_upscale_warnings=blocking_warnings
    )
    strict_ok = (
        res.verdict in (Verdict.ACCEPTED, Verdict.ACCEPTED_WITH_NORMALIZATION)
        and res.pixel_perfect
        and res.score == 100
        and not blocking_warnings
        and not res.reasons
    ) or _is_clean_with_benign_warnings(res, allow_upscale=True)
    if not (strict_ok or dither_ok or aa_ok):
        return None, rec

    cell_size = int(res.suspected_integer_scale or 1)
    working_img = img_rgba
    aa_relaxed = aa_ok and not strict_ok and not dither_ok
    dithering_relaxed = (dither_ok and not strict_ok) or (
        aa_relaxed and any(r.startswith(_ORPHAN_REASON_PREFIX) for r in res.reasons)
    )
    if cell_size > 1:
        working_img, collapsed = collapse_integer_upscale(img_rgba, cell_size)
        if not collapsed:
            rec.reasons.append(f"Failed to collapse integer upscale {cell_size}x.")
            return None, rec
        check_1x = inspect_image(working_img, max_scale=effective_max_scale, strict=True)
        c1_aa_info = check_1x.metadata.get("rgb_antialiasing", {})
        c1_unique = int(
            check_1x.unique_colors or len(np.unique(working_img.reshape(-1, 4), axis=0))
        )
        rec.aa_pixel_count = int(c1_aa_info.get("aa_pixel_count", 0))
        rec.aa_edge_ratio = round(float(c1_aa_info.get("aa_edge_ratio", 0.0)), 4)
        rec.inspect_verdict = check_1x.verdict.value
        rec.inspect_score = check_1x.score
        rec.pixel_perfect = check_1x.pixel_perfect
        rec.warnings = list(check_1x.warnings)
        rec.reasons = list(check_1x.reasons)
        c1_blocking = _blocking_warnings(check_1x, allow_upscale=False)
        c1_strict = (
            check_1x.verdict == Verdict.ACCEPTED
            and check_1x.pixel_perfect
            and check_1x.score == 100
            and not c1_blocking
            and not check_1x.reasons
        ) or _is_clean_with_benign_warnings(check_1x, allow_upscale=False)
        c1_dither = _is_clean_manual_dithering(
            check_1x, palette_size=c1_unique, blocking_warnings=c1_blocking
        )
        pattern = review_patterns and _pattern_review(check_1x, working_img, c1_blocking)
        c1_dither = c1_dither or pattern
        c1_aa = allow_manual_aa and _is_clean_lossless_manual_aa(
            check_1x, palette_size=c1_unique, non_upscale_warnings=c1_blocking
        )
        if not (c1_strict or c1_dither or c1_aa):
            return None, rec
        aa_relaxed = c1_aa and not c1_strict and not c1_dither
        dithering_relaxed = (c1_dither and not c1_strict) or (
            aa_relaxed and any(r.startswith(_ORPHAN_REASON_PREFIX) for r in check_1x.reasons)
        )

    pil_img = Image.fromarray(working_img, mode="RGBA")
    palette, indices_list, trans_idx = _build_palette_from_image(pil_img)
    logical_h, logical_w = working_img.shape[:2]
    art = PixelArtImage(
        width=logical_w,
        height=logical_h,
        palette_mode="embedded",
        palette_id=None,
        palette=palette,
        transparent_index=trans_idx,
        indices=indices_list,
        metadata={
            "source_file": path.name,
            "source_sha256": source_sha256,
            "cell_size": cell_size,
            "ingest_mode": "lossless",
            "dithering_relaxed": dithering_relaxed,
            "aa_relaxed": aa_relaxed,
        },
    )

    if pattern:
        art.metadata["review_pattern"] = True
    indices = np.asarray(indices_list, dtype=np.int32)
    audit = audit_native_1x_grid(
        indices,
        palette_size=len(palette),
        transparent_index=trans_idx,
        path=f"works/{work_id}.pixelart",
        work_id=work_id,
    )
    rec.cell_size = cell_size
    rec.width = logical_w
    rec.height = logical_h
    rec.palette_size = len(palette)
    rec.is_native_1x = audit.is_native_1x
    rec.grid_audit_reasons = list(audit.reasons)
    iso_count, iso_ratio = _isolated_1px_stats(indices, trans_idx)
    rec.iso_1px_count = iso_count
    rec.iso_1px_ratio = round(iso_ratio, 6)
    if not audit.is_native_1x:
        rec.reasons.append("Failed native 1x grid audit: " + "; ".join(audit.reasons))
        return None, rec

    rgb = working_img[:, :, :3]
    visible = working_img[:, :, 3] > 0
    rec.dithering_relaxed = dithering_relaxed
    rec.aa_relaxed = aa_relaxed
    rec.reasons = []
    rec.dhash = f"{dhash64(rgb):016x}"
    rec.content_sha256 = pixel_content_sha256(rgb, visible)
    rec.work_id = work_id
    rec.output_path = f"works/{work_id}.pixelart"
    rec.accepted = True
    return art, rec


def _evaluate_jpeg_quantized(
    source_img: Image.Image,
    sampled: Image.Image,
    means: Image.Image,
    medoid_rgb: np.ndarray,
    noise: float,
    path: Path,
    source_sha256: str,
    work_id: str,
    cs: int,
    phase: tuple[int, int],
    orig_size: tuple[int, int],
    *,
    k: int,
    max_scale: int,
    max_jpeg_mae: float,
    max_jpeg_outlier_pct: float,
    allow_manual_aa: bool = True,
    max_aa_mae: float = DEFAULT_MAX_AA_MAE_HIGH_PALETTE,
    max_aa_outlier_pct: float = DEFAULT_MAX_AA_OUTLIER_PCT,
) -> tuple[PixelArtImage | None, InboxFileRecord]:
    orig_w, orig_h = orig_size
    art = _quantize_sampled_grid(source_img, sampled, means, cell_size=cs, colors=k)
    art_rgba = _pixelart_to_rgba(art)
    quant_rgb = art_rgba[:, :, :3].astype(np.float32)

    abs_diff = np.abs(quant_rgb - medoid_rgb)
    mae = float(np.mean(abs_diff))
    pixel_diff = np.mean(abs_diff, axis=2)
    outlier_count = int(np.sum(pixel_diff > 25.0))
    outlier_pct = float(outlier_count * 100.0 / pixel_diff.size)

    palette_len = len(art.palette or [])
    if mae > max_jpeg_mae or outlier_pct > max_jpeg_outlier_pct:
        fast_reasons: list[str] = []
        if mae > max_jpeg_mae:
            fast_reasons.append(f"JPEG restoration MAE {mae:.2f} > limit {max_jpeg_mae:.2f}.")
        if outlier_pct > max_jpeg_outlier_pct:
            fast_reasons.append(
                f"JPEG outlier rate {outlier_pct:.2f}% ({outlier_count} px > 25/255) "
                f"> limit {max_jpeg_outlier_pct:.2f}%."
            )
        return None, InboxFileRecord(
            source_file=path.name,
            source_format=path.suffix.lower().lstrip("."),
            source_sha256=source_sha256,
            orig_width=orig_w,
            orig_height=orig_h,
            accepted=False,
            cell_size=cs,
            phase_offset=phase if phase != (0, 0) else None,
            width=art.width,
            height=art.height,
            palette_size=palette_len,
            reasons=fast_reasons,
            jpeg_noise=round(noise, 4),
            mae=round(mae, 4),
            outlier_count=outlier_count,
            outlier_pct=round(outlier_pct, 4),
        )

    res = inspect_image(art_rgba, max_scale=max_scale, strict=True)
    indices = np.asarray(art.indices, dtype=np.int32)
    palette_len = len(art.palette or [])
    audit = audit_native_1x_grid(
        indices,
        palette_size=palette_len,
        transparent_index=art.transparent_index,
        path=f"works/{work_id}.pixelart",
        work_id=work_id,
    )
    iso_count, iso_ratio = _isolated_1px_stats(indices, art.transparent_index)
    color_info = res.metadata.get("color", {})
    aa_pixel_count = int(color_info.get("aa_pixel_count", 0))
    aa_edge_ratio = round(float(color_info.get("aa_edge_ratio", 0.0)), 4)

    jpeg_blocking = _blocking_warnings(res, allow_upscale=False)
    dither_ok = _is_clean_manual_dithering(
        res, palette_size=palette_len, blocking_warnings=jpeg_blocking
    )
    strict_ok = (
        res.verdict == Verdict.ACCEPTED
        and res.score == 100
        and res.pixel_perfect
        and not jpeg_blocking
        and not res.reasons
    ) or _is_clean_with_benign_warnings(res, allow_upscale=False)
    aa_ok = allow_manual_aa and _is_clean_manual_aa(
        res,
        palette_size=palette_len,
        mae=mae,
        max_aa_mae=max_aa_mae,
        outlier_pct=outlier_pct,
        max_aa_outlier_pct=max_aa_outlier_pct,
        is_native_1x=audit.is_native_1x,
    )
    aa_relaxed = aa_ok and not strict_ok and not dither_ok
    dither_in_reasons = any(r.startswith(_ORPHAN_REASON_PREFIX) for r in res.reasons)
    dithering_relaxed = (dither_ok and not strict_ok) or (aa_relaxed and dither_in_reasons)

    reasons = [] if (strict_ok or dithering_relaxed or aa_relaxed) else list(res.reasons)
    if not audit.is_native_1x:
        reasons.append("Failed native 1x grid audit: " + "; ".join(audit.reasons))
    if mae > max_jpeg_mae:
        reasons.append(f"JPEG restoration MAE {mae:.2f} > limit {max_jpeg_mae:.2f}.")
    if outlier_pct > max_jpeg_outlier_pct:
        reasons.append(
            f"JPEG outlier rate {outlier_pct:.2f}% ({outlier_count} px > 25/255) "
            f"> limit {max_jpeg_outlier_pct:.2f}%."
        )

    aa_only = (not aa_relaxed) and _is_aa_only_candidate(
        res,
        palette_size=palette_len,
        mae=mae,
        max_jpeg_mae=max_jpeg_mae,
        outlier_pct=outlier_pct,
        max_jpeg_outlier_pct=max_jpeg_outlier_pct,
        is_native_1x=audit.is_native_1x,
    )

    cand_rec = InboxFileRecord(
        source_file=path.name,
        source_format=path.suffix.lower().lstrip("."),
        source_sha256=source_sha256,
        orig_width=orig_w,
        orig_height=orig_h,
        accepted=False,
        cell_size=cs,
        phase_offset=phase if phase != (0, 0) else None,
        width=art.width,
        height=art.height,
        palette_size=palette_len,
        inspect_verdict=res.verdict.value,
        inspect_score=res.score,
        pixel_perfect=res.pixel_perfect,
        dithering_relaxed=dithering_relaxed,
        aa_relaxed=aa_relaxed,
        aa_only_candidate=aa_only,
        aa_pixel_count=aa_pixel_count,
        aa_edge_ratio=aa_edge_ratio,
        warnings=list(res.warnings),
        reasons=reasons,
        is_native_1x=audit.is_native_1x,
        grid_audit_reasons=list(audit.reasons),
        jpeg_noise=round(noise, 4),
        mae=round(mae, 4),
        outlier_count=outlier_count,
        outlier_pct=round(outlier_pct, 4),
        iso_1px_count=iso_count,
        iso_1px_ratio=round(iso_ratio, 6),
    )

    if (strict_ok or dither_ok or aa_ok) and not reasons and audit.is_native_1x:
        rgb_u8 = art_rgba[:, :, :3]
        visible = art_rgba[:, :, 3] > 0
        cand_rec.dhash = f"{dhash64(rgb_u8):016x}"
        cand_rec.content_sha256 = pixel_content_sha256(rgb_u8, visible)
        cand_rec.work_id = work_id
        cand_rec.output_path = f"works/{work_id}.pixelart"
        cand_rec.accepted = True
        art.metadata = {
            **(art.metadata or {}),
            "source_file": path.name,
            "source_sha256": source_sha256,
            "cell_size": cs,
            "phase_offset": list(phase),
            "jpeg_colors": k,
            "ingest_mode": "classic_medoid",
            "dithering_relaxed": dithering_relaxed,
            "aa_relaxed": aa_relaxed,
            "mae": cand_rec.mae,
            "jpeg_noise": cand_rec.jpeg_noise,
            "outlier_pct": cand_rec.outlier_pct,
        }
        return art, cand_rec
    return None, cand_rec


def _select_jpeg_scale_candidates(
    rgb_raw: np.ndarray,
    *,
    jpeg_cell_size: int | None,
    max_scale: int,
) -> list[tuple[int, tuple[int, int]]]:
    """Return top (cell_size, (ox, oy)) candidates ranked by grid boundary contrast."""
    if jpeg_cell_size is not None:
        phase, _, _ = _best_phase_and_contrast(rgb_raw, jpeg_cell_size)
        return [(jpeg_cell_size, phase)]
    orig_h, orig_w = rgb_raw.shape[:2]
    raw_scales = [
        cs for cs in _AUTO_JPEG_SCALES if cs <= max_scale and orig_w >= cs * 8 and orig_h >= cs * 8
    ]
    scored = []
    for cs in raw_scales:
        phase, contrast, intra = _best_phase_and_contrast(rgb_raw, cs)
        scored.append((contrast, -intra, cs, phase))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    if not scored:
        return []
    best_contrast = scored[0][0]
    cap = 2 if best_contrast >= 2.0 else _MAX_AUTO_SCALE_CANDIDATES
    kept = [
        (cs, phase) for contrast, _, cs, phase in scored[:cap] if contrast >= best_contrast * 0.65
    ]
    return kept or [(scored[0][2], scored[0][3])]


def _evaluate_jpeg(
    path: Path,
    source_sha256: str,
    work_id: str,
    *,
    jpeg_mode: str,
    jpeg_cell_size: int | None,
    jpeg_colors: int,
    max_scale: int,
    max_jpeg_mae: float,
    max_jpeg_outlier_pct: float,
    allow_manual_aa: bool = True,
    max_aa_mae: float | None = None,
    max_aa_outlier_pct: float = DEFAULT_MAX_AA_OUTLIER_PCT,
) -> tuple[PixelArtImage | None, InboxFileRecord]:
    img = Image.open(path).convert("RGB")
    orig_w, orig_h = img.size
    rec = InboxFileRecord(
        source_file=path.name,
        source_format=path.suffix.lower().lstrip("."),
        source_sha256=source_sha256,
        orig_width=orig_w,
        orig_height=orig_h,
        accepted=False,
    )
    if jpeg_mode == "off":
        rec.reasons.append("JPEG inputs disabled (jpeg_mode=off).")
        return None, rec

    rgb_raw = np.asarray(img, dtype=np.uint8)
    scale_candidates = _select_jpeg_scale_candidates(
        rgb_raw, jpeg_cell_size=jpeg_cell_size, max_scale=max_scale
    )
    if not scale_candidates:
        rec.reasons.append("Image too small for integer JPEG cell sampling.")
        return None, rec

    k_candidates = _jpeg_color_candidates(jpeg_colors)
    resolved_aa_mae = _resolve_max_aa_mae(
        jpeg_colors=jpeg_colors,
        max_jpeg_mae=max_jpeg_mae,
        max_aa_mae=max_aa_mae,
    )
    resolved_aa_outlier_pct = min(max_jpeg_outlier_pct, max_aa_outlier_pct)
    best_failed: InboxFileRecord | None = None
    best_rank: tuple[int, float] = (0, float("inf"))

    for cs, phase in scale_candidates:
        ox, oy = phase
        if orig_w - ox < cs * 4 or orig_h - oy < cs * 4:
            continue
        aligned_img = img if (ox == 0 and oy == 0) else img.crop((ox, oy, orig_w, orig_h))
        aligned_rgb = rgb_raw if (ox == 0 and oy == 0) else rgb_raw[oy:, ox:]
        noise = _intra_cell_mad(aligned_rgb, cs)
        sampled, means = sample_grid(aligned_img, cs, method="medoid")
        medoid_rgb = np.asarray(sampled.convert("RGB"), dtype=np.float32)

        for k in k_candidates:
            art, cand_rec = _evaluate_jpeg_quantized(
                aligned_img,
                sampled,
                means,
                medoid_rgb,
                noise,
                path,
                source_sha256,
                work_id,
                cs,
                phase,
                (orig_w, orig_h),
                k=k,
                max_scale=max_scale,
                max_jpeg_mae=max_jpeg_mae,
                max_jpeg_outlier_pct=max_jpeg_outlier_pct,
                allow_manual_aa=allow_manual_aa,
                max_aa_mae=resolved_aa_mae,
                max_aa_outlier_pct=resolved_aa_outlier_pct,
            )
            if art is not None and cand_rec.accepted:
                return art, cand_rec
            # Prefer reporting an AA-only candidate over a higher-MAE failure, else lowest MAE.
            rank = (1 if cand_rec.aa_only_candidate else 0, -(cand_rec.mae or 999.0))
            if best_failed is None or rank > best_rank:
                best_rank = rank
                best_failed = cand_rec

    if best_failed is not None:
        return None, best_failed
    rec.reasons.append("No valid cell_size candidate could be evaluated.")
    return None, rec


def _render_summary_markdown(report: InboxIngestReport) -> str:
    aa_candidates = [r for r in report.rejected if r.aa_only_candidate]
    lines = [
        f"# Inbox Ingest Summary: {report.work_prefix}",
        "",
        f"- Total images: **{report.total_files}**",
        f"- Accepted (`1x .pixelart`): **{report.accepted_count}**",
        f"- Rejected: **{report.rejected_count}** (including **{len(aa_candidates)}** AA-review candidates with clean MAE)",
        f"- JPEG mode: `{report.jpeg_mode}` (k_max={report.jpeg_colors}, "
        f"cell_size={report.jpeg_cell_size or 'auto'}, "
        f"max_mae={report.max_jpeg_mae}, max_outlier_pct={report.max_jpeg_outlier_pct}%)",
        f"- `manifest_sha256`: `{report.manifest_sha256}`",
        f"- `dataset_sha256`: `{report.dataset_sha256}`",
        "",
    ]
    if report.accepted:
        lines.extend(
            [
                "## Accepted Works",
                "",
                "| File | Work ID | Orig | 1x | Scale | Phase | Colors | MAE | Outliers (>25) | Iso 1px | Note |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for rec in report.accepted:
            mae_s = f"{rec.mae:.2f}" if rec.mae is not None else "lossless"
            out_s = (
                f"{rec.outlier_pct:.2f}% ({rec.outlier_count})"
                if rec.outlier_pct is not None
                else "0%"
            )
            phase_s = f"{rec.phase_offset[0]},{rec.phase_offset[1]}" if rec.phase_offset else "0,0"
            iso_s = f"{rec.iso_1px_ratio * 100:.1f}%" if rec.iso_1px_ratio is not None else "-"
            if rec.aa_relaxed and rec.dithering_relaxed:
                note_s = "aa+dither-ok"
            elif rec.aa_relaxed:
                note_s = "aa-ok"
            elif rec.dithering_relaxed:
                note_s = "dither-ok"
            else:
                note_s = "100/100"
            lines.append(
                f"| {rec.source_file} | `{rec.work_id}` | {rec.orig_width}x{rec.orig_height} | "
                f"{rec.width}x{rec.height} | {rec.cell_size}x | {phase_s} | {rec.palette_size} | "
                f"{mae_s} | {out_s} | {iso_s} | {note_s} |"
            )
        lines.append("")
    if aa_candidates:
        lines.extend(
            [
                "## AA Review Candidates (MAE OK, AA Warning Only)",
                "",
                "| File | Orig | Scale | Phase | Colors | MAE | Outliers | AA px | AA ratio | Iso 1px |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for rec in aa_candidates:
            scale_s = f"{rec.cell_size}x" if rec.cell_size is not None else "-"
            phase_s = f"{rec.phase_offset[0]},{rec.phase_offset[1]}" if rec.phase_offset else "0,0"
            mae_s = f"{rec.mae:.2f}" if rec.mae is not None else "-"
            out_s = f"{rec.outlier_pct:.2f}%" if rec.outlier_pct is not None else "-"
            aa_px = str(rec.aa_pixel_count) if rec.aa_pixel_count is not None else "-"
            aa_r = f"{rec.aa_edge_ratio:.2f}" if rec.aa_edge_ratio is not None else "-"
            iso_s = f"{rec.iso_1px_ratio * 100:.1f}%" if rec.iso_1px_ratio is not None else "-"
            lines.append(
                f"| {rec.source_file} | {rec.orig_width}x{rec.orig_height} | {scale_s} | {phase_s} | "
                f"{rec.palette_size or '-'} | {mae_s} | {out_s} | {aa_px} | {aa_r} | {iso_s} |"
            )
        lines.append("")
    if report.rejected:
        lines.extend(
            [
                "## Rejected Files",
                "",
                "| File | Format | Orig | Scale | Colors | MAE | Outliers | AA ratio | Reasons |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for rec in report.rejected:
            scale_s = f"{rec.cell_size}x" if rec.cell_size is not None else "-"
            mae_s = f"{rec.mae:.2f}" if rec.mae is not None else "-"
            out_s = f"{rec.outlier_pct:.2f}%" if rec.outlier_pct is not None else "-"
            aa_r = f"{rec.aa_edge_ratio:.2f}" if rec.aa_edge_ratio is not None else "-"
            reason_s = "; ".join(rec.reasons or rec.warnings or ["Rejected"]).replace("|", "/")
            lines.append(
                f"| {rec.source_file} | {rec.source_format} | {rec.orig_width}x{rec.orig_height} | "
                f"{scale_s} | {rec.palette_size or '-'} | {mae_s} | {out_s} | {aa_r} | {reason_s} |"
            )
        lines.append("")
    return "\n".join(lines)


def _collect_source_images(src: Path) -> tuple[list[Path], dict[str, int]]:
    image_paths = sorted(
        (p for p in src.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS),
        key=lambda p: (p.suffix.lower() not in LOSSLESS_EXTENSIONS, p.name.casefold(), p.name),
    )
    stem_counts: dict[str, int] = {}
    for p_item in image_paths:
        key = p_item.stem.casefold()
        stem_counts[key] = stem_counts.get(key, 0) + 1
    return image_paths, stem_counts


def _register_accepted_dedup(
    rec: InboxFileRecord,
    *,
    is_lossless: bool,
    seen_content_sha256: dict[str, tuple[str, str]],
    accepted_lossless_hashes: list[tuple[int, int, int, str, str]],
) -> None:
    if rec.content_sha256 is not None and rec.work_id is not None:
        seen_content_sha256[rec.content_sha256] = (rec.work_id, rec.source_file)
    if is_lossless and rec.dhash and rec.width and rec.height and rec.work_id:
        accepted_lossless_hashes.append(
            (int(rec.dhash, 16), rec.width, rec.height, rec.work_id, rec.source_file)
        )


def _find_duplicate_reason(
    rec: InboxFileRecord,
    *,
    is_lossless: bool,
    seen_content_sha256: dict[str, tuple[str, str]],
    accepted_lossless_hashes: list[tuple[int, int, int, str, str]],
) -> str | None:
    if rec.content_sha256 is not None and rec.content_sha256 in seen_content_sha256:
        prev_work_id, prev_file = seen_content_sha256[rec.content_sha256]
        return f"Duplicate pixel content of {prev_work_id} ({prev_file})."
    if (
        not is_lossless
        and rec.dhash is not None
        and rec.width is not None
        and rec.height is not None
    ):
        cur_dhash = int(rec.dhash, 16)
        for prev_dhash, prev_w, prev_h, prev_work_id, prev_file in accepted_lossless_hashes:
            if (
                prev_w == rec.width
                and prev_h == rec.height
                and (cur_dhash ^ prev_dhash).bit_count() <= 2
            ):
                return f"Near-duplicate JPEG of lossless {prev_work_id} ({prev_file})."
    return None


def ingest_inbox_folder(
    source_dir: str | Path,
    output_dir: str | Path,
    *,
    work_prefix: str | None = None,
    jpeg_mode: str = "classic_medoid",
    jpeg_cell_size: int | None = None,
    jpeg_colors: int = DEFAULT_JPEG_COLORS,
    max_scale: int = DEFAULT_MAX_SCALE,
    max_jpeg_mae: float = DEFAULT_MAX_JPEG_MAE,
    max_jpeg_outlier_pct: float = DEFAULT_MAX_JPEG_OUTLIER_PCT,
    allow_manual_aa: bool = True,
    max_aa_mae: float | None = None,
    max_aa_outlier_pct: float = DEFAULT_MAX_AA_OUTLIER_PCT,
) -> InboxIngestReport:
    """Validate and convert all supported images in source_dir into 1x .pixelart works."""
    if jpeg_mode not in JPEG_MODES:
        raise ValueError(f"Unsupported jpeg_mode {jpeg_mode!r}; expected one of {JPEG_MODES}.")
    if jpeg_cell_size is not None and (
        type(jpeg_cell_size) is not int or not 2 <= jpeg_cell_size <= max_scale
    ):
        raise ValueError("jpeg_cell_size must be an integer between 2 and max_scale.")
    if type(jpeg_colors) is not int or not 2 <= jpeg_colors <= 256:
        raise ValueError("jpeg_colors must be an integer between 2 and 256.")
    if type(max_scale) is not int or not 1 <= max_scale <= 32:
        raise ValueError("max_scale must be an integer between 1 and 32.")

    src = Path(source_dir)
    out = Path(output_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src}")

    prefix = work_prefix or src.name or "inbox"
    works_dir = out / "works"
    works_dir.mkdir(parents=True, exist_ok=True)

    # Process lossless formats before JPEG so exact duplicates automatically keep lossless copies.
    image_paths, stem_counts = _collect_source_images(src)

    accepted: list[InboxFileRecord] = []
    rejected: list[InboxFileRecord] = []
    manifest_rows: list[str] = []
    used_ids: set[str] = set()
    seen_content_sha256: dict[str, tuple[str, str]] = {}
    accepted_lossless_hashes: list[tuple[int, int, int, str, str]] = []
    dataset_hasher = hashlib.sha256()

    for path in image_paths:
        raw_bytes = path.read_bytes()
        source_sha256 = _sha256_bytes(raw_bytes)
        ext = path.suffix.lower()
        ext_suffix = ext.lstrip(".") if stem_counts.get(path.stem.casefold(), 0) > 1 else None
        work_id = _sanitize_work_id(prefix, path.stem, used_ids, ext_suffix=ext_suffix)

        if ext in LOSSLESS_EXTENSIONS:
            art, rec = _evaluate_lossless(
                path, source_sha256, work_id, max_scale, allow_manual_aa=allow_manual_aa
            )
        else:
            art, rec = _evaluate_jpeg(
                path,
                source_sha256,
                work_id,
                jpeg_mode=jpeg_mode,
                jpeg_cell_size=jpeg_cell_size,
                jpeg_colors=jpeg_colors,
                max_scale=max_scale,
                max_jpeg_mae=max_jpeg_mae,
                max_jpeg_outlier_pct=max_jpeg_outlier_pct,
                allow_manual_aa=allow_manual_aa,
                max_aa_mae=max_aa_mae,
                max_aa_outlier_pct=max_aa_outlier_pct,
            )

        dup_reason = (
            _find_duplicate_reason(
                rec,
                is_lossless=ext in LOSSLESS_EXTENSIONS,
                seen_content_sha256=seen_content_sha256,
                accepted_lossless_hashes=accepted_lossless_hashes,
            )
            if art is not None and rec.accepted
            else None
        )
        if dup_reason is not None:
            rec.accepted = False
            rec.work_id = None
            rec.output_path = None
            rec.reasons.append(dup_reason)
            art = None

        if art is not None and rec.accepted and rec.output_path is not None:
            _register_accepted_dedup(
                rec,
                is_lossless=ext in LOSSLESS_EXTENSIONS,
                seen_content_sha256=seen_content_sha256,
                accepted_lossless_hashes=accepted_lossless_hashes,
            )
            dest = out / rec.output_path
            save_pixelart(art, str(dest))
            saved_bytes = dest.read_bytes()
            rec.pixelart_sha256 = _sha256_bytes(saved_bytes)
            rec.pixelart_size = len(saved_bytes)
            dataset_hasher.update(
                rec.output_path.encode("utf-8") + b"\0" + bytes.fromhex(rec.pixelart_sha256)
            )
            manifest_rows.append(
                json.dumps(
                    {
                        "work_id": rec.work_id,
                        "path": rec.output_path,
                        "pool": prefix,
                        "source_file": rec.source_file,
                        "source_format": rec.source_format,
                        "cell_size": rec.cell_size,
                        "width": rec.width,
                        "height": rec.height,
                        "palette_size": rec.palette_size,
                        "iso_1px_count": rec.iso_1px_count,
                        "iso_1px_ratio": rec.iso_1px_ratio,
                        "dithering_relaxed": rec.dithering_relaxed,
                        "aa_relaxed": rec.aa_relaxed,
                        "source_sha256": rec.source_sha256,
                        "dhash": rec.dhash,
                        "pixelart_sha256": rec.pixelart_sha256,
                        "content_sha256": rec.content_sha256,
                    },
                    ensure_ascii=False,
                )
            )
            accepted.append(rec)
        else:
            rejected.append(rec)

    manifest_bytes = ("\n".join(manifest_rows) + ("\n" if manifest_rows else "")).encode("utf-8")
    manifest_file = out / "manifest.jsonl"
    manifest_file.write_bytes(manifest_bytes)
    manifest_sha256 = _sha256_bytes(manifest_bytes)

    report = InboxIngestReport(
        source_dir=str(src),
        output_dir=str(out),
        work_prefix=prefix,
        jpeg_mode=jpeg_mode,
        jpeg_colors=jpeg_colors,
        jpeg_cell_size=jpeg_cell_size,
        max_scale=max_scale,
        max_jpeg_mae=max_jpeg_mae,
        max_jpeg_outlier_pct=max_jpeg_outlier_pct,
        total_files=len(image_paths),
        accepted_count=len(accepted),
        rejected_count=len(rejected),
        manifest_path="manifest.jsonl",
        manifest_sha256=manifest_sha256,
        dataset_sha256=dataset_hasher.hexdigest(),
        accepted=accepted,
        rejected=rejected,
    )

    (out / "report.json").write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out / "summary.md").write_text(_render_summary_markdown(report), encoding="utf-8")
    return report
