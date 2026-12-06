"""Authorial single-pixel isolation detection, sparse replacement synthesis, and split 1px metrics."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

ReplacementMode = Literal["palette", "random_rgb"]


@dataclass(frozen=True, slots=True)
class PixelReplacement:
    """Exact record of one synthetic single-pixel color replacement on a clean work."""

    y: int
    x: int
    original_rgb: tuple[int, int, int]
    replaced_rgb: tuple[int, int, int]
    mode: ReplacementMode


def _validate_rgb(rgb: np.ndarray, name: str = "rgb") -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"{name} must have shape (H, W, 3), got {arr.shape}")
    return arr


def _resolve_visible_mask(shape: tuple[int, int], visible_mask: np.ndarray | None) -> np.ndarray:
    if visible_mask is None:
        return np.ones(shape, dtype=bool)
    mask = np.asarray(visible_mask, dtype=bool)
    if mask.shape != shape:
        raise ValueError(f"visible_mask must have shape {shape}, got {mask.shape}")
    return mask


def isolated_single_pixel_mask(
    rgb: np.ndarray, visible_mask: np.ndarray | None = None
) -> np.ndarray:
    """Return a boolean (H, W) mask of visible cells differing from all visible 8-neighbors."""
    arr = _validate_rgb(rgb)
    h, w, _ = arr.shape
    vis = _resolve_visible_mask((h, w), visible_mask)
    if h == 0 or w == 0:
        return np.zeros((h, w), dtype=bool)

    packed = (
        arr[:, :, 0].astype(np.int32)
        | (arr[:, :, 1].astype(np.int32) << 8)
        | (arr[:, :, 2].astype(np.int32) << 16)
    )
    padded_col = np.pad(packed, 1, mode="constant", constant_values=-1)
    padded_vis = np.pad(vis, 1, mode="constant", constant_values=False)

    has_visible_neighbor = np.zeros((h, w), dtype=bool)
    matches_any_neighbor = np.zeros((h, w), dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            n_vis = padded_vis[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            n_col = padded_col[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            has_visible_neighbor |= n_vis
            matches_any_neighbor |= n_vis & (n_col == packed)

    return vis & has_visible_neighbor & (~matches_any_neighbor)


def sample_replacement_count(visible_area: int, rng: random.Random | None = None) -> int:
    """Sample sparse replacement count (2..20) scaled by visible work area."""
    if visible_area < 4:
        return 0
    gen = rng if rng is not None else random
    # ~1.95% max density on 32x32 (20 cells), capped at 20 cells (~0.12% on 128x128).
    max_count = min(20, max(2, int(round(visible_area * 0.02))))
    max_count = min(max_count, visible_area)
    min_count = min(max_count, 2 if visible_area < 512 else 3)
    return gen.randint(min_count, max_count)


def _unique_visible_colors(
    rgb: np.ndarray, visible_mask: np.ndarray | None, palette: np.ndarray | None
) -> list[tuple[int, int, int]]:
    if palette is not None:
        pal_arr = np.asarray(palette, dtype=np.uint8)
        if pal_arr.ndim == 2 and pal_arr.shape[1] == 3 and len(pal_arr) > 0:
            unique = np.unique(pal_arr, axis=0)
            return [(int(c[0]), int(c[1]), int(c[2])) for c in unique]
    visible_pixels = rgb.reshape(-1, 3) if visible_mask is None else rgb[visible_mask]
    if visible_pixels.size == 0:
        return []
    unique = np.unique(visible_pixels, axis=0)
    return [(int(c[0]), int(c[1]), int(c[2])) for c in unique]


def choose_replacement_color(
    orig: tuple[int, int, int],
    palette_colors: Sequence[tuple[int, int, int]],
    mode: Literal["mixed", "palette", "random_rgb"] = "mixed",
    rng: random.Random | None = None,
) -> tuple[tuple[int, int, int], ReplacementMode]:
    """Select one distinct replacement RGB color from the work palette or full 24-bit RGB."""
    gen = rng if rng is not None else random
    other_palette = [c for c in palette_colors if c != orig]
    if mode == "palette":
        chosen_mode: ReplacementMode = "palette" if other_palette else "random_rgb"
    elif mode == "random_rgb":
        chosen_mode = "random_rgb"
    else:
        chosen_mode = "palette" if (other_palette and gen.random() < 0.5) else "random_rgb"

    if chosen_mode == "palette":
        return gen.choice(other_palette), chosen_mode
    while True:
        candidate = (gen.randint(0, 255), gen.randint(0, 255), gen.randint(0, 255))
        if candidate != orig:
            return candidate, chosen_mode


def apply_sparse_pixel_replacements(
    rgb: np.ndarray,
    visible_mask: np.ndarray | None = None,
    *,
    count: int | None = None,
    mode: Literal["mixed", "palette", "random_rgb"] = "mixed",
    palette: np.ndarray | None = None,
    rng: random.Random | None = None,
) -> tuple[np.ndarray, list[PixelReplacement]]:
    """Replace a sparse set of visible pixels on a copy of a clean work, recording coordinates."""
    if mode not in ("mixed", "palette", "random_rgb"):
        raise ValueError(f"Unknown replacement mode: {mode!r}")
    arr = _validate_rgb(rgb)
    h, w, _ = arr.shape
    coords = None
    if visible_mask is None:
        visible_area = h * w
    else:
        vis = _resolve_visible_mask((h, w), visible_mask)
        coords = np.argwhere(vis)
        visible_area = int(len(coords))
    if visible_area == 0:
        return arr.copy(), []

    gen = rng if rng is not None else random
    target_count = sample_replacement_count(visible_area, gen) if count is None else int(count)
    if target_count <= 0:
        return arr.copy(), []
    target_count = min(target_count, visible_area)

    out = arr.copy()
    palette_colors = _unique_visible_colors(
        arr, None if coords is None else _resolve_visible_mask((h, w), visible_mask), palette
    )
    selected_indices = gen.sample(range(visible_area), k=target_count)
    replacements: list[PixelReplacement] = []

    for flat_idx in selected_indices:
        if coords is None:
            y, x = divmod(flat_idx, w)
        else:
            y, x = int(coords[flat_idx, 0]), int(coords[flat_idx, 1])
        orig = (int(arr[y, x, 0]), int(arr[y, x, 1]), int(arr[y, x, 2]))
        new_rgb, chosen_mode = choose_replacement_color(orig, palette_colors, mode, gen)
        out[y, x] = new_rgb
        replacements.append(
            PixelReplacement(
                y=y,
                x=x,
                original_rgb=orig,
                replaced_rgb=new_rgb,
                mode=chosen_mode,
            )
        )

    return out, replacements


def _score_replacement_list(
    pred: np.ndarray,
    exact_match: np.ndarray,
    vis: np.ndarray,
    tgt_iso: np.ndarray,
    replacements: Sequence[PixelReplacement],
) -> dict[str, int | float | None]:
    rep_mask = np.zeros(vis.shape, dtype=bool)
    rep_restored = pal_total = pal_restored = rnd_total = rnd_restored = 0
    for rep in replacements:
        rep_mask[rep.y, rep.x] = True
        restored = tuple(int(v) for v in pred[rep.y, rep.x]) == rep.original_rgb
        rep_restored += int(restored)
        if rep.mode == "palette":
            pal_total += 1
            pal_restored += int(restored)
        else:
            rnd_total += 1
            rnd_restored += int(restored)

    rep_total = len(replacements)
    clean_vis_mask = vis & (~rep_mask)
    clean_vis_total = int(clean_vis_mask.sum())
    clean_damaged = int((clean_vis_mask & (~exact_match)).sum())
    clean_auth_mask = tgt_iso & (~rep_mask)
    clean_auth_total = int(clean_auth_mask.sum())
    clean_auth_damaged = int((clean_auth_mask & (~exact_match)).sum())
    return {
        "replaced_total": rep_total,
        "replaced_exact_restored": rep_restored,
        "replaced_exact_recall": rep_restored / rep_total,
        "replaced_palette_total": pal_total,
        "replaced_palette_restored": pal_restored,
        "replaced_palette_recall": (pal_restored / pal_total) if pal_total > 0 else None,
        "replaced_random_total": rnd_total,
        "replaced_random_restored": rnd_restored,
        "replaced_random_recall": (rnd_restored / rnd_total) if rnd_total > 0 else None,
        "clean_visible_total": clean_vis_total,
        "clean_false_damage_count": clean_damaged,
        "clean_false_damage_rate": (clean_damaged / clean_vis_total) if clean_vis_total > 0 else None,
        "clean_authorial_1px_total": clean_auth_total,
        "clean_authorial_1px_damaged": clean_auth_damaged,
        "clean_authorial_1px_damage_rate": (
            (clean_auth_damaged / clean_auth_total) if clean_auth_total > 0 else None
        ),
    }


def evaluate_single_pixel_metrics(
    pred_rgb: np.ndarray,
    target_rgb: np.ndarray,
    *,
    visible_mask: np.ndarray | None = None,
    replacements: Sequence[PixelReplacement] = (),
) -> dict[str, int | float | None]:
    """Compute split authorial 1px preservation, spurious dot, and replacement-repair metrics."""
    pred = _validate_rgb(pred_rgb, "pred_rgb")
    tgt = _validate_rgb(target_rgb, "target_rgb")
    if pred.shape != tgt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs target {tgt.shape}")
    vis = _resolve_visible_mask(tgt.shape[:2], visible_mask)
    visible_total = int(vis.sum())

    exact_match = np.all(pred == tgt, axis=-1)
    tgt_iso = isolated_single_pixel_mask(tgt, vis)
    pred_iso = isolated_single_pixel_mask(pred, vis)

    auth_total = int(tgt_iso.sum())
    auth_color_matched = int((tgt_iso & exact_match).sum())
    auth_iso_preserved = int((tgt_iso & exact_match & pred_iso).sum())
    spurious_mask = pred_iso & (~tgt_iso) & (~exact_match)
    spurious_count = int(spurious_mask.sum())

    metrics: dict[str, int | float | None] = {
        "visible_pixels": visible_total,
        "authorial_1px_total": auth_total,
        "authorial_1px_color_matched": auth_color_matched,
        "authorial_1px_color_recall": (auth_color_matched / auth_total) if auth_total > 0 else None,
        "authorial_1px_isolation_preserved": auth_iso_preserved,
        "authorial_1px_isolation_recall": (
            (auth_iso_preserved / auth_total) if auth_total > 0 else None
        ),
        "spurious_1px_count": spurious_count,
        "spurious_1px_rate": (spurious_count / visible_total) if visible_total > 0 else None,
    }
    if replacements:
        metrics.update(_score_replacement_list(pred, exact_match, vis, tgt_iso, replacements))
    return metrics
