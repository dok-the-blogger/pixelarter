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
from pixelarter.formats.png import _build_palette_from_image
from pixelarter.inference.grid import sample_grid
from pixelarter.inference.restoration import restore_image
from pixelarter.ingest.models import Verdict
from pixelarter.ingest.normalizer import collapse_integer_upscale
from pixelarter.ingest.pipeline import inspect_image, load_image_rgba
from pixelarter.models.pixelart import PixelArtImage

LOSSLESS_EXTENSIONS = frozenset({".png", ".bmp", ".gif"})
JPEG_EXTENSIONS = frozenset({".jpg", ".jpeg"})
SUPPORTED_EXTENSIONS = LOSSLESS_EXTENSIONS | JPEG_EXTENSIONS
JPEG_MODES = ("off", "classic_medoid")
DEFAULT_MAX_SCALE = 16
DEFAULT_JPEG_COLORS = 16
DEFAULT_MAX_JPEG_MAE = 6.0
DEFAULT_MAX_JPEG_OUTLIER_PCT = 2.0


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
    width: int | None = None
    height: int | None = None
    palette_size: int | None = None
    inspect_verdict: str | None = None
    inspect_score: int | None = None
    pixel_perfect: bool = False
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


def _sanitize_work_id(prefix: str, stem: str, used: set[str]) -> str:
    clean_prefix = re.sub(r"[^a-zA-Z0-9_-]+", "_", prefix).strip("_") or "work"
    clean_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_") or "item"
    base = f"{clean_prefix}_{clean_stem}"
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


def _evaluate_lossless(
    path: Path,
    source_sha256: str,
    work_id: str,
    max_scale: int,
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

    scale_x, scale_y = _detect_axis_scale(img_rgba, max_scale)
    if scale_x != scale_y:
        rec.reasons.append(
            f"Non-square integer pixel grid detected (scale_x={scale_x}, scale_y={scale_y})."
        )
        return None, rec

    res = inspect_image(
        img_rgba,
        max_scale=max_scale,
        strict=True,
        allow_strict_upscale=True,
    )
    rec.inspect_verdict = res.verdict.value
    rec.inspect_score = res.score
    rec.pixel_perfect = res.pixel_perfect
    rec.warnings = list(res.warnings)
    rec.reasons = list(res.reasons)

    if res.grid_phase_offset is not None:
        rec.reasons.append(f"Shifted pixel grid phase offset detected ({res.grid_phase_offset}).")
        return None, rec

    non_upscale_warnings = [
        w for w in res.warnings if not w.startswith("Strict integer upscale detected")
    ]
    if not (
        res.verdict in (Verdict.ACCEPTED, Verdict.ACCEPTED_WITH_NORMALIZATION)
        and res.pixel_perfect
        and res.score == 100
        and not non_upscale_warnings
        and not res.reasons
    ):
        return None, rec

    cell_size = int(res.suspected_integer_scale or 1)
    working_img = img_rgba
    if cell_size > 1:
        working_img, collapsed = collapse_integer_upscale(img_rgba, cell_size)
        if not collapsed:
            rec.reasons.append(f"Failed to collapse integer upscale {cell_size}x.")
            return None, rec
        check_1x = inspect_image(working_img, max_scale=max_scale, strict=True)
        rec.inspect_verdict = check_1x.verdict.value
        rec.inspect_score = check_1x.score
        rec.pixel_perfect = check_1x.pixel_perfect
        rec.warnings = list(check_1x.warnings)
        rec.reasons = list(check_1x.reasons)
        if not (
            check_1x.verdict == Verdict.ACCEPTED
            and check_1x.pixel_perfect
            and check_1x.score == 100
            and not check_1x.warnings
            and not check_1x.reasons
        ):
            return None, rec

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
        },
    )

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
    if not audit.is_native_1x:
        rec.reasons.append("Failed native 1x grid audit: " + "; ".join(audit.reasons))
        return None, rec

    iso_count, iso_ratio = _isolated_1px_stats(indices, trans_idx)
    rgb = working_img[:, :, :3]
    visible = working_img[:, :, 3] > 0
    rec.iso_1px_count = iso_count
    rec.iso_1px_ratio = round(iso_ratio, 6)
    rec.dhash = f"{dhash64(rgb):016x}"
    rec.content_sha256 = pixel_content_sha256(rgb, visible)
    rec.work_id = work_id
    rec.output_path = f"works/{work_id}.pixelart"
    rec.accepted = True
    return art, rec


def _evaluate_jpeg_candidate(
    img: Image.Image,
    rgb_raw: np.ndarray,
    path: Path,
    source_sha256: str,
    work_id: str,
    cs: int,
    *,
    jpeg_colors: int,
    max_scale: int,
    max_jpeg_mae: float,
    max_jpeg_outlier_pct: float,
) -> tuple[PixelArtImage | None, InboxFileRecord]:
    orig_w, orig_h = img.size
    noise = _intra_cell_mad(rgb_raw, cs)
    captured: list[Image.Image] = []

    def _identity_capture(sampled_rgb: Image.Image) -> Image.Image:
        captured.append(sampled_rgb)
        return sampled_rgb

    art = restore_image(
        img,
        _identity_capture,
        cell_size=cs,
        cell_method="medoid",
        colors=jpeg_colors,
    )
    medoid_img = captured[0] if captured else sample_grid(img, cs, method="medoid")[0]
    art_rgba = _pixelart_to_rgba(art)
    medoid_rgb = np.asarray(medoid_img.convert("RGB"), dtype=np.float32)
    quant_rgb = art_rgba[:, :, :3].astype(np.float32)

    abs_diff = np.abs(quant_rgb - medoid_rgb)
    mae = float(np.mean(abs_diff))
    pixel_diff = np.mean(abs_diff, axis=2)
    outlier_count = int(np.sum(pixel_diff > 25.0))
    outlier_pct = float(outlier_count * 100.0 / pixel_diff.size)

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

    reasons = list(res.reasons)
    if not audit.is_native_1x:
        reasons.append("Failed native 1x grid audit: " + "; ".join(audit.reasons))
    if mae > max_jpeg_mae:
        reasons.append(f"JPEG restoration MAE {mae:.2f} > limit {max_jpeg_mae:.2f}.")
    if outlier_pct > max_jpeg_outlier_pct:
        reasons.append(
            f"JPEG outlier rate {outlier_pct:.2f}% ({outlier_count} px > 25/255) "
            f"> limit {max_jpeg_outlier_pct:.2f}%."
        )

    cand_rec = InboxFileRecord(
        source_file=path.name,
        source_format=path.suffix.lower().lstrip("."),
        source_sha256=source_sha256,
        orig_width=orig_w,
        orig_height=orig_h,
        accepted=False,
        cell_size=cs,
        width=art.width,
        height=art.height,
        palette_size=palette_len,
        inspect_verdict=res.verdict.value,
        inspect_score=res.score,
        pixel_perfect=res.pixel_perfect,
        warnings=list(res.warnings),
        reasons=reasons,
        is_native_1x=audit.is_native_1x,
        grid_audit_reasons=list(audit.reasons),
        jpeg_noise=round(noise, 4),
        mae=round(mae, 4),
        outlier_count=outlier_count,
        outlier_pct=round(outlier_pct, 4),
    )

    if (
        res.verdict == Verdict.ACCEPTED
        and res.score == 100
        and res.pixel_perfect
        and not res.warnings
        and not reasons
        and audit.is_native_1x
    ):
        iso_count, iso_ratio = _isolated_1px_stats(indices, art.transparent_index)
        rgb_u8 = art_rgba[:, :, :3]
        visible = art_rgba[:, :, 3] > 0
        cand_rec.iso_1px_count = iso_count
        cand_rec.iso_1px_ratio = round(iso_ratio, 6)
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
            "jpeg_colors": jpeg_colors,
            "ingest_mode": "classic_medoid",
            "mae": cand_rec.mae,
            "jpeg_noise": cand_rec.jpeg_noise,
            "outlier_pct": cand_rec.outlier_pct,
        }
        return art, cand_rec
    return None, cand_rec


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
    if jpeg_cell_size is not None:
        candidates = [jpeg_cell_size]
    else:
        raw_candidates = [cs for cs in (2, 3, 4) if orig_w >= cs * 8 and orig_h >= cs * 8]
        if not raw_candidates:
            rec.reasons.append("Image too small for integer JPEG cell sampling.")
            return None, rec
        scored = sorted((_intra_cell_mad(rgb_raw, cs), cs) for cs in raw_candidates)
        candidates = [cs for _, cs in scored]

    best_failed: InboxFileRecord | None = None
    best_mae = float("inf")
    for cs in candidates:
        if orig_w < cs * 4 or orig_h < cs * 4:
            continue
        art, cand_rec = _evaluate_jpeg_candidate(
            img,
            rgb_raw,
            path,
            source_sha256,
            work_id,
            cs,
            jpeg_colors=jpeg_colors,
            max_scale=max_scale,
            max_jpeg_mae=max_jpeg_mae,
            max_jpeg_outlier_pct=max_jpeg_outlier_pct,
        )
        if art is not None and cand_rec.accepted:
            return art, cand_rec
        if cand_rec.mae is not None and cand_rec.mae < best_mae:
            best_mae = cand_rec.mae
            best_failed = cand_rec

    if best_failed is not None:
        return None, best_failed
    rec.reasons.append("No valid cell_size candidate could be evaluated.")
    return None, rec


def _render_summary_markdown(report: InboxIngestReport) -> str:
    lines = [
        f"# Inbox Ingest Summary: {report.work_prefix}",
        "",
        f"- Total images: **{report.total_files}**",
        f"- Accepted (`1x .pixelart`): **{report.accepted_count}**",
        f"- Rejected: **{report.rejected_count}**",
        f"- JPEG mode: `{report.jpeg_mode}` (k={report.jpeg_colors}, "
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
                "| File | Work ID | Orig | 1x | Scale | Colors | MAE | Outliers (>25) | Score |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for rec in report.accepted:
            mae_s = f"{rec.mae:.2f}" if rec.mae is not None else "lossless"
            out_s = (
                f"{rec.outlier_pct:.2f}% ({rec.outlier_count})"
                if rec.outlier_pct is not None
                else "0%"
            )
            lines.append(
                f"| {rec.source_file} | `{rec.work_id}` | {rec.orig_width}x{rec.orig_height} | "
                f"{rec.width}x{rec.height} | {rec.cell_size}x | {rec.palette_size} | "
                f"{mae_s} | {out_s} | {rec.inspect_score}/100 |"
            )
        lines.append("")
    if report.rejected:
        lines.extend(
            [
                "## Rejected Files",
                "",
                "| File | Format | Orig | Scale | MAE | Outliers | Reasons |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for rec in report.rejected:
            scale_s = f"{rec.cell_size}x" if rec.cell_size is not None else "-"
            mae_s = f"{rec.mae:.2f}" if rec.mae is not None else "-"
            out_s = f"{rec.outlier_pct:.2f}%" if rec.outlier_pct is not None else "-"
            reason_s = "; ".join(rec.reasons or rec.warnings or ["Rejected"]).replace("|", "/")
            lines.append(
                f"| {rec.source_file} | {rec.source_format} | {rec.orig_width}x{rec.orig_height} | "
                f"{scale_s} | {mae_s} | {out_s} | {reason_s} |"
            )
        lines.append("")
    return "\n".join(lines)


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
    if type(max_scale) is not int or not 1 <= max_scale <= 16:
        raise ValueError("max_scale must be an integer between 1 and 16.")

    src = Path(source_dir)
    out = Path(output_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src}")

    prefix = work_prefix or src.name or "inbox"
    works_dir = out / "works"
    works_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        (p for p in src.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS),
        key=lambda p: (p.name.casefold(), p.name),
    )

    accepted: list[InboxFileRecord] = []
    rejected: list[InboxFileRecord] = []
    manifest_rows: list[str] = []
    used_ids: set[str] = set()
    dataset_hasher = hashlib.sha256()

    for path in image_paths:
        raw_bytes = path.read_bytes()
        source_sha256 = _sha256_bytes(raw_bytes)
        work_id = _sanitize_work_id(prefix, path.stem, used_ids)
        ext = path.suffix.lower()

        if ext in LOSSLESS_EXTENSIONS:
            art, rec = _evaluate_lossless(path, source_sha256, work_id, max_scale)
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
            )

        if art is not None and rec.accepted and rec.output_path is not None:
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
