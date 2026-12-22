import numpy as np
from PIL import Image

from pixelarter.formats.png import _build_palette_from_image, _remap_to_builtin_palette
from pixelarter.models.pixelart import PixelArtImage
from pixelarter.palette.monochrome import from_raster

from .analyzer import (
    analyze_alpha,
    analyze_colors,
    analyze_discreteness,
    analyze_doubles,
    analyze_orphans,
    analyze_palette_compliance,
    analyze_rgb_antialiasing,
    detect_integer_scale,
    detect_mixels,
    detect_shifted_grid,
)
from .models import PngInspectionResult, Verdict
from .normalizer import (
    apply_near_color_merge,
    binarize_alpha,
    collapse_integer_upscale,
    crop_transparent_border,
)


def load_image_rgba(filepath: str) -> np.ndarray:
    """Load image and ensure it's RGBA numpy array."""
    img = Image.open(filepath).convert("RGBA")
    return np.array(img)


def _evaluate_color_and_alpha(
    res: PngInspectionResult,
    num_unique: int,
    rare_ratio: float,
    has_dirty_alpha: bool,
    flat_ratio: float,
    allow_near_color_merge: bool,
    binarize_alpha_flag: bool,
    strict: bool,
) -> int:
    penalty = 0
    if num_unique > 256:
        if allow_near_color_merge and not strict:
            res.warnings.append(f"High color count ({num_unique}). Near-color merge may help.")
            penalty += 20
        else:
            res.reasons.append(
                f"Too many unique colors ({num_unique} > 256) without near-color merge allowed."
            )
            penalty += 50

    if num_unique > 10 and rare_ratio > 0.1:
        res.warnings.append(
            f"High ratio of rare colors ({rare_ratio:.2f}). Possible noise/resampling."
        )
        penalty += 15 if allow_near_color_merge else 25

    if has_dirty_alpha:
        if binarize_alpha_flag and not strict:
            res.warnings.append("Dirty alpha detected. Will attempt to binarize.")
            res.suggested_normalizations.append("binarize_alpha")
            penalty += 10
        else:
            res.reasons.append(
                "Dirty semi-transparent alpha detected. Use --binarize-alpha to attempt fix."
            )
            penalty += 30

    if flat_ratio < 0.2:
        res.reasons.append(
            f"Very low discreteness (flat_ratio={flat_ratio:.2f}). Likely not pixel art."
        )
        penalty += 40

    return penalty


def _evaluate_grid_and_artifacts(
    res: PngInspectionResult,
    is_strict_scale: bool,
    mixel_info: tuple[bool, int | None, float],
    aa_info: tuple[bool, int, float],
    allow_near_color_merge: bool,
    strict: bool,
    *,
    suppress_rgb_aa: bool = False,
) -> int:
    penalty = 0
    scale = res.suspected_integer_scale
    if res.grid_phase_offset is not None:
        ox, oy = res.grid_phase_offset
        res.reasons.append(
            f"Shifted or cropped integer grid detected (x{scale}, phase offset x={ox}, y={oy})."
        )
        penalty += 35
    elif scale is not None:
        if is_strict_scale:
            res.warnings.append(f"Strict integer upscale detected (x{scale}).")
            res.suggested_normalizations.append("collapse_integer_upscale")
        elif allow_near_color_merge and not strict:
            res.warnings.append(
                f"Near-integer upscale detected (x{scale}). Will attempt collapse because near-color-merge is active."
            )
            res.suggested_normalizations.append("collapse_integer_upscale")
            penalty += 10
        else:
            res.reasons.append(
                f"Non-strict upscale detected (x{scale}) without near-color-merge allowed. Rejecting hidden magic."
            )
            penalty += 40

    has_mixels, mixel_scale, mixel_off_grid_ratio = mixel_info
    if has_mixels:
        res.reasons.append(
            f"Mixed pixel sizes (mixels) detected on a x{mixel_scale} grid "
            f"(off-grid transitions={mixel_off_grid_ratio:.2f})."
        )
        penalty += 40

    has_rgb_aa, aa_pixel_count, aa_edge_ratio = aa_info
    if has_rgb_aa and not suppress_rgb_aa:
        res.reasons.append(
            f"Opaque-background RGB anti-aliasing / soft edges detected "
            f"({aa_pixel_count} px, edge_ratio={aa_edge_ratio:.2f})."
        )
        penalty += 35

    return penalty


COMPACT_SPRITE_MAX_COLORS = 64
REPEATED_PALETTE_MAX_ORPHAN_RATIO = 0.35


def _evaluate_structure_and_palette(
    res: PngInspectionResult,
    orphan_info: tuple[int, int, float],
    palette_id: str | None,
    palette_info: tuple[bool | None, int, float],
    strict: bool,
    *,
    allow_repeated_palette_orphans: bool = False,
) -> int:
    penalty = 0
    orphan_count, noise_orphan_count, orphan_ratio = orphan_info
    if orphan_count >= 5 and orphan_ratio > 0.05:
        if (
            strict
            and allow_repeated_palette_orphans
            and noise_orphan_count == 0
            and orphan_ratio <= REPEATED_PALETTE_MAX_ORPHAN_RATIO
        ):
            pass
        else:
            msg = (
                f"High ratio of isolated 1px orphan pixels ({orphan_count} px, "
                f"ratio={orphan_ratio:.2f}, single-occurrence={noise_orphan_count})."
            )
            if strict:
                res.reasons.append(msg)
                penalty += 20
            else:
                res.warnings.append(msg)
                penalty += 10
    elif strict and noise_orphan_count >= 3 and orphan_ratio > 0.02:
        res.reasons.append(
            f"Stray single-occurrence orphan noise pixels detected "
            f"({noise_orphan_count} px, ratio={orphan_ratio:.2f})."
        )
        penalty += 15

    palette_compliant, off_palette_colors, off_palette_ratio = palette_info
    if palette_id is not None and palette_compliant is False:
        res.reasons.append(
            f"Image contains {off_palette_colors} color(s) outside palette '{palette_id}' "
            f"({off_palette_ratio:.1%} of opaque pixels)."
        )
        penalty += 40

    return penalty


def _assign_verdict(
    res: PngInspectionResult,
    strict: bool,
    only_strict_upscale_norm: bool,
) -> None:
    if strict:
        if res.pixel_perfect:
            res.verdict = (
                Verdict.ACCEPTED_WITH_NORMALIZATION
                if only_strict_upscale_norm
                else Verdict.ACCEPTED
            )
            return
        if not res.reasons:
            res.reasons.append(
                "Strict pixel-art perfect check failed due to warnings or required normalizations."
            )
        res.verdict = Verdict.REJECTED
        return

    if res.score >= 85:
        res.verdict = (
            Verdict.ACCEPTED_WITH_NORMALIZATION
            if res.suggested_normalizations
            else Verdict.ACCEPTED
        )
    elif res.score >= 60:
        res.verdict = Verdict.ACCEPTED_WITH_NORMALIZATION
    else:
        res.verdict = Verdict.REJECTED


def inspect_image(
    img_rgba: np.ndarray,
    max_scale: int = 16,
    allow_near_color_merge: bool = False,
    binarize_alpha_flag: bool = False,
    strict: bool = False,
    palette_id: str | None = None,
    allow_strict_upscale: bool = False,
) -> PngInspectionResult:
    """
    Analyze the image and return an inspection result with verdict, pixel_perfect flag,
    diagnostics, and suggested normalizations.
    """
    h, w, _ = img_rgba.shape
    res = PngInspectionResult(
        verdict=Verdict.REJECTED,
        score=100,
        pixel_perfect=False,
        source_width=w,
        source_height=h,
        logical_width=w,
        logical_height=h,
        target_palette_id=palette_id,
    )

    scale, is_strict_scale = detect_integer_scale(img_rgba, max_scale)
    # A cropped 4x grid can still consist of perfectly aligned 2x blocks.
    shifted_scale, phase_offset = detect_shifted_grid(
        img_rgba, max_scale, min_scale=(scale or 1) + 1
    )
    if shifted_scale is not None:
        scale, is_strict_scale = shifted_scale, False
    res.suspected_integer_scale = scale
    res.grid_phase_offset = phase_offset

    logical_img = img_rgba
    if is_strict_scale and scale is not None:
        logical_img, _ = collapse_integer_upscale(img_rgba, scale)
        res.logical_height, res.logical_width = logical_img.shape[:2]

    num_unique, _, unique_ratio, rare_ratio = analyze_colors(logical_img)
    res.unique_colors = num_unique

    alpha_mode, has_dirty_alpha = analyze_alpha(logical_img)
    res.alpha_mode_summary = alpha_mode

    mixel_info = (
        (False, None, 0.0)
        if shifted_scale is not None
        else detect_mixels(logical_img, max_scale)
    )
    res.has_mixels = mixel_info[0]

    clean_binary_transparent_sprite = (
        alpha_mode == "binary"
        and not has_dirty_alpha
        and num_unique <= COMPACT_SPRITE_MAX_COLORS
    )
    aa_info = analyze_rgb_antialiasing(logical_img)
    res.has_rgb_antialiasing = bool(aa_info[0] and not clean_binary_transparent_sprite)

    flat_ratio = analyze_discreteness(logical_img)
    orphan_info = analyze_orphans(logical_img)
    double_corner_count = analyze_doubles(logical_img)

    palette_info: tuple[bool | None, int, float] = (None, 0, 0.0)
    if palette_id is not None:
        palette_info = analyze_palette_compliance(logical_img, palette_id)
        res.palette_compliant = palette_info[0]

    penalty = _evaluate_color_and_alpha(
        res,
        num_unique,
        rare_ratio,
        has_dirty_alpha,
        flat_ratio,
        allow_near_color_merge,
        binarize_alpha_flag,
        strict,
    )
    penalty += _evaluate_grid_and_artifacts(
        res,
        is_strict_scale,
        mixel_info,
        aa_info,
        allow_near_color_merge,
        strict,
        suppress_rgb_aa=clean_binary_transparent_sprite,
    )
    penalty += _evaluate_structure_and_palette(
        res,
        orphan_info,
        palette_id,
        palette_info,
        strict,
        allow_repeated_palette_orphans=clean_binary_transparent_sprite,
    )

    _, was_cropped = crop_transparent_border(img_rgba)
    if was_cropped:
        res.warnings.append("Transparent border detected.")
        res.suggested_normalizations.append("crop_transparent_border")

    if allow_near_color_merge:
        res.suggested_normalizations.append("apply_near_color_merge")

    res.score = max(0, min(100, int(100 - penalty)))

    only_strict_upscale_norm = (
        allow_strict_upscale
        and scale is not None
        and is_strict_scale
        and res.suggested_normalizations == ["collapse_integer_upscale"]
        and len(res.warnings) == 1
    )
    res.pixel_perfect = (
        len(res.reasons) == 0
        and not has_dirty_alpha
        and not res.has_mixels
        and not res.has_rgb_antialiasing
        and res.grid_phase_offset is None
        and res.palette_compliant is not False
        and (
            (len(res.warnings) == 0 and len(res.suggested_normalizations) == 0)
            or only_strict_upscale_norm
        )
    )

    _assign_verdict(res, strict, only_strict_upscale_norm)

    res.output_suitability_flags = {
        "pixel_perfect": res.pixel_perfect,
        "clean_alpha": not has_dirty_alpha,
        "no_mixels": not res.has_mixels,
        "no_rgb_antialiasing": not res.has_rgb_antialiasing,
        "aligned_grid": res.grid_phase_offset is None,
    }
    if palette_info[0] is not None:
        res.output_suitability_flags["palette_compliant"] = palette_info[0]

    res.metadata = {
        "unique_ratio": float(unique_ratio),
        "rare_ratio": float(rare_ratio),
        "flat_ratio": float(flat_ratio),
        "is_strict_scale": is_strict_scale,
        "strict_mode": bool(strict),
        "allow_strict_upscale": bool(allow_strict_upscale),
        "mixels": {
            "detected": bool(mixel_info[0]),
            "dominant_scale": mixel_info[1],
            "off_grid_ratio": float(mixel_info[2]),
        },
        "rgb_antialiasing": {
            "detected": bool(aa_info[0]),
            "aa_pixel_count": int(aa_info[1]),
            "aa_edge_ratio": float(aa_info[2]),
        },
        "structure": {
            "orphan_count": int(orphan_info[0]),
            "noise_orphan_count": int(orphan_info[1]),
            "orphan_ratio": float(orphan_info[2]),
            "double_corner_count": int(double_corner_count),
        },
    }
    if palette_id is not None:
        res.metadata["palette"] = {
            "palette_id": palette_id,
            "compliant": bool(palette_info[0]),
            "off_palette_colors": int(palette_info[1]),
            "off_palette_pixel_ratio": float(palette_info[2]),
        }

    return res


def _apply_safe_normalizations(
    img_rgba: np.ndarray,
    res: PngInspectionResult,
    binarize_alpha_flag: bool,
    allow_near_color_merge: bool,
) -> np.ndarray:
    working_img = img_rgba.copy()

    if "crop_transparent_border" in res.suggested_normalizations:
        working_img, was_cropped = crop_transparent_border(working_img)
        if was_cropped:
            res.applied_normalizations.append("crop_transparent_border")

    if binarize_alpha_flag and "binarize_alpha" in res.suggested_normalizations:
        working_img, was_binarized = binarize_alpha(working_img)
        if was_binarized:
            res.applied_normalizations.append("binarize_alpha")

    if allow_near_color_merge and "apply_near_color_merge" in res.suggested_normalizations:
        working_img, was_merged = apply_near_color_merge(working_img)
        if was_merged:
            res.applied_normalizations.append("apply_near_color_merge")

    if "collapse_integer_upscale" in res.suggested_normalizations and res.suspected_integer_scale:
        working_img, was_collapsed = collapse_integer_upscale(
            working_img, res.suspected_integer_scale
        )
        if was_collapsed:
            res.applied_normalizations.append("collapse_integer_upscale")

    return working_img


def _build_pixelart_from_array(
    working_img: np.ndarray,
    res: PngInspectionResult,
    palette_id: str | None,
) -> PixelArtImage:
    img_pil = Image.fromarray(working_img, mode="RGBA")
    if palette_id:
        indices, trans_idx = _remap_to_builtin_palette(img_pil, palette_id)
        return PixelArtImage(
            width=res.logical_width,
            height=res.logical_height,
            palette_mode="builtin",
            palette_id=palette_id,
            palette=None,
            transparent_index=trans_idx,
            indices=indices,
            metadata={"ingest_report": res.to_dict()},
        )

    palette, indices, trans_idx = _build_palette_from_image(img_pil)
    return PixelArtImage(
        width=res.logical_width,
        height=res.logical_height,
        palette_mode="embedded",
        palette_id=None,
        palette=palette,
        transparent_index=trans_idx,
        indices=indices,
        metadata={"ingest_report": res.to_dict()},
    )


def process_ingest(
    filepath: str,
    max_scale: int = 16,
    allow_near_color_merge: bool = False,
    binarize_alpha_flag: bool = False,
    force: bool = False,
    palette_id: str | None = None,
    *,
    monochrome: bool = False,
) -> tuple[PixelArtImage | None, PngInspectionResult]:
    """
    Main ingest pipeline.
    Reads image, inspects, applies normalizations, and converts to PixelArtImage.
    """
    try:
        img_rgba = load_image_rgba(filepath)
    except Exception as e:
        raise ValueError(f"Failed to load PNG: {e}") from e

    res = inspect_image(img_rgba, max_scale, allow_near_color_merge, binarize_alpha_flag)
    if res.verdict == Verdict.REJECTED and not force:
        return None, res

    working_img = _apply_safe_normalizations(
        img_rgba, res, binarize_alpha_flag, allow_near_color_merge
    )
    res.logical_height, res.logical_width, _ = working_img.shape
    final_unique, _, _, _ = analyze_colors(working_img)
    res.effective_colors = final_unique

    if final_unique > 256 and not force:
        res.reasons.append(f"Even after normalizations, too many colors ({final_unique}). Rejecting.")
        res.verdict = Verdict.REJECTED
        return None, res

    try:
        if monochrome:
            pixelart = from_raster(Image.fromarray(working_img), palette_id)
            pixelart.metadata["ingest_report"] = res.to_dict()
        else:
            pixelart = _build_pixelart_from_array(working_img, res, palette_id)
    except Exception as e:
        res.reasons.append(f"Failed to build pixelart: {e}")
        res.verdict = Verdict.REJECTED
        if not force:
            return None, res
        raise ValueError(f"Forced ingest failed during format conversion: {e}") from e

    return pixelart, res
