"""Measure craft on the native grid. Keep appearance descriptors separate from technique."""

from __future__ import annotations

import io
import json
import math
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from pixelarter.curator.structure import assess
from pixelarter.data.corpus import dhash64, pixel_content_sha256
from pixelarter.data.grid_audit import audit_native_1x_grid
from pixelarter.data.inbox_ingest import _evaluate_lossless, _isolated_1px_stats
from pixelarter.data.pseudo_pixelart import _pack_rgb
from pixelarter.data.strokes import candidates
from pixelarter.formats.binary import encode
from pixelarter.formats.pixelart import load_pixelart
from pixelarter.formats.png import hex_to_rgb
from pixelarter.lab.registry import atomic_write_json, sha256_file
from pixelarter.palette.registry import get_builtin_palette

CACHE_VERSION = "profile-v6"
REFERENCE_CACHE_VERSION = "profile-v3"
MAX_PIXELS = 4096 * 4096


def _write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        tmp.write_bytes(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _widths(keys):
    """Count short same-colour runs bracketed by two other visible colours."""
    counts = np.zeros(4, dtype=int)
    for axis in [keys, keys.T]:
        for n in range(1, 5):
            if axis.shape[1] < n + 2:
                continue
            left, right = axis[:, : -n - 1], axis[:, n + 1 :]
            center = axis[:, 1:-n]
            ok = (left >= 0) & (right >= 0) & (center >= 0) & (left != center) & (right != center)
            for k in range(1, n):
                ok &= axis[:, 1 + k : k - n] == center
            counts[n - 1] += ok.sum()
    return counts


def _transitions(keys):
    pairs = []
    total = 0
    for a in (keys, keys.T):
        left, right = a[:, :-1], a[:, 1:]
        valid = (left >= 0) & (right >= 0)
        total += valid.sum()
        edge = valid & (left != right)
        x, y = left[edge], right[edge]
        pairs.append((np.minimum(x, y).astype(np.int64) << 24) | np.maximum(x, y))
    values = np.concatenate(pairs)
    distinct, counts = np.unique(values, return_counts=True)
    return float(values.size / max(1, total)), distinct, counts


@lru_cache(maxsize=32768)
def _trace(ink: int, background: int) -> bool:
    """Equivalent to _fade(..., .75) on packed RGB. Round ties to even."""
    for shift in (0, 8, 16):
        a, b = (ink >> shift) & 255, (background >> shift) & 255
        if round((a + 3 * b) / 4) != b:
            return True
    return False


def _crossbars(keys):
    """One-cell channels supported on opposite sides, including T crossbars."""
    if min(keys.shape) < 5:
        return 0
    center = keys[2:-2, 2:-2]
    hits = np.zeros_like(center, dtype=bool)
    for a, mask in ((keys, hits), (keys.T, hits.T)):
        x = a[2:-2, 2:-2]
        ink = a[1:-3, 2:-2]
        pair = (x >= 0) & (ink >= 0) & (ink != x) & (ink == a[3:-1, 2:-2])
        pair &= (a[:-4, 2:-2] == ink) & (a[4:, 2:-2] == ink)
        pair &= (a[2:-2, 1:-3] == x) | (a[2:-2, 3:-1] == x)
        mask |= pair
    return int(hits.sum())


def _strokes(rgb, visible, keys, count):
    totals = [0] * 5
    interiors = [0] * 5
    reserved = np.zeros_like(visible)
    separated = trace = 0
    for event in candidates(rgb, visible, bridge=False):
        totals[event.length - 1] += 1
        if event.kind != "interior":
            continue
        interiors[event.length - 1] += 1
        if event.length < 3:
            continue
        ink = int(keys[event.y, event.x])
        if not all(_trace(ink, int(keys[event.sides(k)[0]])) for k in range(1, event.length + 1)):
            continue
        trace += 1
        # Same 3x3 exclusion around the entire line (including anchors) as the trainer.
        # Use stable native candidate order for comparable full-work counts.
        line = event.path()
        if any(reserved[point] for point in line):
            continue
        for y, x in line:
            reserved[y - 1 : y + 2, x - 1 : x + 2] = True
        separated += 1
    natural = Counter(e.kind for e in candidates(rgb, visible, bridge=True))
    bars = _crossbars(keys)
    return {
        "gaps": totals,
        "interior_by_length": interiors,
        "gap_interior": sum(interiors),
        "gap_total": sum(totals),
        "gap_density": sum(totals) / count,
        "long_density": sum(totals[2:]) / count,
        "short_density": sum(totals[:2]) / count,
        "long_interior": sum(interiors[2:]),
        "trace75": trace,
        "separated": separated,
        "trace_density": separated / count,
        "dashed": natural["dashed"],
        "parallel": natural["parallel"],
        "dotted": natural["dotted"],
        "crossbars": bars,
        "openings": sum(natural.values()),
        "protection_density": (sum(natural.values()) + bars) / count,
    }


def measure(rgb: np.ndarray, visible: np.ndarray, *, check_structure: bool = False) -> dict:
    h, w = visible.shape
    keys = np.where(visible, _pack_rgb(rgb), -1)
    count = int(visible.sum())
    if not count:
        raise ValueError("no_visible_pixels")
    iso, iso_ratio = _isolated_1px_stats(keys, -1)
    a, b, c, d = keys[:-1, :-1], keys[:-1, 1:], keys[1:, :-1], keys[1:, 1:]
    valid = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
    checks = valid & (a == d) & (b == c) & (a != b)
    # Separate a single X pattern from a patch containing adjacent checkerboards.
    sustained = np.zeros_like(checks)
    for mat, mask in ((checks, sustained), (checks.T, sustained.T)):
        adjacent = mat[:, 1:] & mat[:, :-1]
        mask[:, 1:] |= adjacent
        mask[:, :-1] |= adjacent
    diag = valid & ~checks & (((a == d) & (a != b) & (a != c)) | ((b == c) & (b != a) & (b != d)))
    widths = _widths(keys)
    density, pairs, counts = _transitions(keys)
    frequencies = counts / max(1, counts.sum())
    entropy = float(-frequencies @ np.log2(frequencies)) if counts.size else 0.0
    colors, populations = np.unique(keys[visible], return_counts=True)
    n = max(1, int(valid.sum()))
    metrics = {
        "width": w,
        "height": h,
        "colors": len(colors),
        "visible": count,
        "transparent": h * w - count,
        "palette": [
            f"#{int(x) & 255:02x}{(int(x) >> 8) & 255:02x}{int(x) >> 16:02x}"
            for x in colors[(-populations).argsort()[:12]]
        ],
        "isolated": iso,
        "isolated_ratio": iso_ratio,
        "edge_density": density,
        "checkerboards": int(checks.sum()),
        "dither_ratio": float(checks.sum() / n),
        "sustained_dither": int(sustained.sum()),
        "diagonal_ratio": float(diag.sum() / n),
        "width_counts": widths.tolist(),
        "thin_ratio": float(widths[0] / max(1, widths.sum())),
        "mean_width": float(widths @ np.arange(1, 5) / widths.sum()) if widths.sum() else None,
        "color_pairs": len(pairs),
        "transition_bits": entropy,
        **_strokes(rgb, visible, keys, count),
    }
    if check_structure:
        metrics["structure"] = assess(keys, populations, metrics, pairs, counts)
    return {k: round(v, 7) if isinstance(v, float) else v for k, v in metrics.items()}


def technique(m):
    """Comparable, bounded scales. Do not confuse a busy subject with a drawing technique."""
    return [
        math.log2(m["colors"]) / 8,
        m["edge_density"],
        m["isolated_ratio"] ** 0.5,
        m["dither_ratio"] ** 0.5,
        m["thin_ratio"],
        m["diagonal_ratio"] ** 0.5,
        min(1, m["transition_bits"] / 10),
        min(1, m["gap_density"] ** 0.5),
        min(1, m["long_density"] ** 0.5),
        m["transparent"] / (m["width"] * m["height"]),
    ]


def describe(path: Path, folder: Path, *, candidate: bool, protected: bool = False) -> dict:
    """Cache by input bytes, never by mutable file names or the curator's decision."""
    sha = sha256_file(path)
    cache = (
        folder
        / "cache"
        / (CACHE_VERSION if candidate else REFERENCE_CACHE_VERSION)
        / ("pool" if candidate else "holdout" if protected else "train")
        / (sha + ".json")
    )
    if cache.is_file():
        rec = json.loads(cache.read_text("utf-8"))
        if (
            "id" not in rec
            or protected
            or (
                (folder / "images" / (rec["id"] + ".png")).is_file()
                and (not candidate or (folder / "normalized" / (rec["id"] + ".pixelart")).is_file())
            )
        ):
            return rec
    return _extract(path, folder, sha, cache, candidate, protected)


SPARSE_VISIBLE_RATIO = 0.25


def _visual_for_dedup(rgb: np.ndarray, visible: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Prepare neutral-background visual and silhouette for Curator near-dedup.

    For sparse transparent canvases (e.g. spritesheets with >75% empty alpha), crop
    locally to the active bounding box of visible pixels so 8x8 dHash and silhouette
    keep contrast without altering global corpus.dhash64.
    """
    if visible.all():
        return rgb, None
    visual = rgb.copy()
    visual[~visible] = 128
    mask_src = visible
    if visible.any() and float(visible.mean()) < SPARSE_VISIBLE_RATIO:
        ys, xs = np.nonzero(visible)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        visual = visual[y0:y1, x0:x1]
        mask_src = visible[y0:y1, x0:x1]
    return visual, mask_src


def _profile(info, rgb, visible, candidate, pattern):
    metrics = measure(rgb, visible, check_structure=candidate)
    if candidate:
        result = metrics.pop("structure")
        if pattern:
            reason = "dense_dither" if metrics["dither_ratio"] >= 0.60 else "hatching"
            result.update(verdict="review", reason=reason)
        info["structure"] = result
    info["metrics"] = metrics


def _extract(path, folder, sha, cache, candidate, protected):
    info = {"sha256": sha, "scale": 1, "semi_alpha": False}
    pattern = False
    if path.suffix.lower() == ".pixelart":
        art = load_pixelart(path)
        info["scale"] = art.metadata.get("cell_size") or 1
    else:
        with Image.open(path) as src:
            if src.width * src.height > MAX_PIXELS or getattr(src, "n_frames", 1) != 1:
                return dict(info, reason="oversize_or_animated")
            if src.format not in ("PNG", "GIF", "BMP"):
                return dict(info, reason="not_lossless")
            alpha = src.convert("RGBA").getchannel("A").histogram()
            if sum(alpha[1:255]):
                return dict(info, semi_alpha=True, reason="semi_alpha")
        art, audit = _evaluate_lossless(path, sha, sha, 16, review_patterns=candidate)
        info.update(scale=audit.cell_size or 1, score=audit.inspect_score, warnings=audit.warnings)
        if art is None:
            info.update(reason="grid_or_noise", details=audit.reasons + audit.grid_audit_reasons)
            atomic_write_json(cache, info)
            return info
        pattern = art.metadata.pop("review_pattern", False)
    colors = get_builtin_palette(art.palette_id) if art.palette_mode == "builtin" else art.palette
    palette = np.array([hex_to_rgb(x) for x in colors], dtype=np.uint8)
    rgb = palette[art.indices]
    visible = (
        np.ones(art.indices.shape, bool)
        if art.transparent_index is None
        else art.indices != art.transparent_index
    )
    rgb[~visible] = 0
    key = pixel_content_sha256(rgb, visible)
    # Black ink on a transparent canvas has no contrast against RGB zero.
    # Keep the exact logical hash unchanged. Use a neutral background for dHash
    # and retain a compact silhouette to verify near matches of sparse sheets.
    visual, mask_src = _visual_for_dedup(rgb, visible)
    if mask_src is not None:
        size = (min(256, mask_src.shape[1]), min(256, mask_src.shape[0]))
        mask = np.asarray(Image.fromarray(mask_src).resize(size, Image.Resampling.NEAREST))
        info["silhouette"] = np.packbits(mask).tobytes().hex()
        info["shape"] = [mask_src.shape[0], mask_src.shape[1]]
    info.update(id=key, dhash=f"{dhash64(visual):016x}", mirror=f"{dhash64(visual[:, ::-1]):016x}")
    if protected:
        atomic_write_json(cache, info)
        return info
    audit = audit_native_1x_grid(art.indices, len(colors), transparent_index=art.transparent_index)
    info.update(native=audit.is_native_1x, grid_reasons=list(audit.reasons))
    if candidate and not audit.is_native_1x:
        return dict(info, reason="non_native_grid")
    _profile(info, rgb, visible, candidate, pattern)
    img = Image.fromarray(np.dstack([rgb, visible.astype(np.uint8) * 255]))
    # A tiny colour layout descriptor supports a fully offline, no-weights first run.
    composite = Image.new("RGB", img.size, (112, 112, 112))
    composite.paste(img, mask=img.getchannel("A"))
    info["layout"] = np.asarray(composite.resize((6, 6), Image.Resampling.BOX)).ravel().tolist()
    out = io.BytesIO()
    img.save(out, format="PNG")
    _write(folder / "images" / (key + ".png"), out.getvalue())
    if candidate:
        _write(folder / "normalized" / (key + ".pixelart"), encode(art, "auto"))
    atomic_write_json(cache, info)
    return info
