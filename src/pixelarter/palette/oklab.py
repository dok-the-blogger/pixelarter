"""Perceptual OKLab color transforms and chromatic-coverage palette fitting."""

from __future__ import annotations

import numpy as np


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Convert `(..., 3)` sRGB values in `[0, 255]` to perceptual OKLab `(L, a, b)`."""
    x = np.asarray(rgb, dtype=np.float64) / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((np.maximum(x, 0.0) + 0.055) / 1.055) ** 2.4)
    l_ = 0.4122214708 * lin[..., 0] + 0.5363325363 * lin[..., 1] + 0.0514459929 * lin[..., 2]
    m_ = 0.2119034982 * lin[..., 0] + 0.6806995451 * lin[..., 1] + 0.1073969566 * lin[..., 2]
    s_ = 0.0883024619 * lin[..., 0] + 0.2817188376 * lin[..., 1] + 0.6299787005 * lin[..., 2]
    l_c = np.cbrt(np.maximum(l_, 0.0))
    m_c = np.cbrt(np.maximum(m_, 0.0))
    s_c = np.cbrt(np.maximum(s_, 0.0))
    lightness = 0.2104542553 * l_c + 0.7936177850 * m_c - 0.0040720468 * s_c
    a = 1.9779984951 * l_c - 2.4285922050 * m_c + 0.4505937099 * s_c
    b = 0.0259040371 * l_c + 0.7827717662 * m_c - 0.8086757660 * s_c
    return np.stack((lightness, a, b), axis=-1)


def oklab_to_srgb_u8(lab: np.ndarray) -> np.ndarray:
    """Convert `(..., 3)` OKLab `(L, a, b)` to clamped uint8 sRGB in `[0, 255]`."""
    arr = np.asarray(lab, dtype=np.float64)
    lightness, a, b = arr[..., 0], arr[..., 1], arr[..., 2]
    l_c = lightness + 0.3963377774 * a + 0.2158037573 * b
    m_c = lightness - 0.1055613458 * a - 0.0638541728 * b
    s_c = lightness - 0.0894841775 * a - 1.2914855480 * b
    l_ = l_c * l_c * l_c
    m_ = m_c * m_c * m_c
    s_ = s_c * s_c * s_c
    r = +4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_
    g = -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_
    b_ = -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_
    lin = np.clip(np.stack((r, g, b_), axis=-1), 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)
    return np.rint(np.clip(srgb * 255.0, 0.0, 255.0)).astype(np.uint8)


def fit_chromatic_palette(
    pixels_u8: np.ndarray,
    limit: int,
    *,
    power: float = 0.40,
    chroma_weight: float = 1.75,
) -> np.ndarray:
    """Fit up to `limit` RGB colors using sublinearly weighted OKLab clustering.

    Uses 32^3 RGB histogram binning followed by chroma-weighted OKLab K-Means with
    sublinear frequency weights (`count ** power`), preventing large sky/fire/background
    areas from starving small neutral-gray or minority-hue clusters.
    """
    cells = np.asarray(pixels_u8, dtype=np.uint8).reshape(-1, 3)
    colors = np.unique(cells, axis=0)
    if len(colors) <= limit:
        return colors

    u32 = cells.astype(np.uint32)
    bins = (u32[:, 0] // 8) * 1024 + (u32[:, 1] // 8) * 32 + (u32[:, 2] // 8)
    counts = np.bincount(bins, minlength=32768)
    used = counts > 0
    bin_counts = counts[used].astype(np.float64)
    centers_rgb = np.column_stack(
        [
            np.bincount(bins, weights=channel, minlength=32768)[used] / bin_counts
            for channel in u32.T
        ]
    )
    if len(centers_rgb) <= limit:
        return np.unique(np.rint(centers_rgb).clip(0, 255).astype(np.uint8), axis=0)

    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits

    feats = srgb_to_oklab(centers_rgb)
    feats[:, 1:] *= float(chroma_weight)
    weights = bin_counts ** float(power)
    with threadpool_limits(limits=1):
        fit = KMeans(
            n_clusters=limit,
            random_state=997,
            n_init=6,
            max_iter=200,
            algorithm="lloyd",
        )
        c_feats = fit.fit(feats, sample_weight=weights).cluster_centers_
    c_lab = c_feats.copy()
    c_lab[:, 1:] /= float(chroma_weight)
    return np.unique(oklab_to_srgb_u8(c_lab), axis=0)


def rescue_oklab_accents(
    cells_u8: np.ndarray,
    palette_u8: np.ndarray,
    limit: int,
    *,
    chroma_weight: float = 1.35,
    min_dist: float = 0.055,
) -> np.ndarray:
    """Rescue under-covered hues, neutral grays, and rare high-contrast accents in OKLab."""
    if len(palette_u8) == 0:
        return np.array([[0, 0, 0]], dtype=np.uint8)
    cells = np.asarray(cells_u8, dtype=np.uint8).reshape(-1, 3)
    uniq, uniq_counts = np.unique(cells, axis=0, return_counts=True)
    if len(uniq) <= len(palette_u8):
        return np.asarray(palette_u8, dtype=np.uint8)

    out = np.asarray(palette_u8, dtype=np.uint8).copy()
    cand_lab = srgb_to_oklab(uniq)
    cand_w = np.minimum(1.25, 0.85 + 0.15 * np.log1p(uniq_counts.astype(np.float64)))
    max_rescues = max(1, min(8, limit // 6))

    for _ in range(max_rescues):
        out_lab = srgb_to_oklab(out)
        diffs = cand_lab[:, None, :] - out_lab[None, :, :]
        diffs[..., 1:] *= float(chroma_weight)
        min_d = np.sqrt(np.sum(diffs * diffs, axis=-1)).min(axis=1)
        worst_idx = int(np.argmax(min_d * cand_w))
        if float(min_d[worst_idx]) <= float(min_dist):
            break
        accent = uniq[worst_idx]
        if len(out) < limit:
            out = np.vstack((out, accent[None, :]))
        else:
            p_diffs = out_lab[:, None, :] - out_lab[None, :, :]
            p_diffs[..., 1:] *= float(chroma_weight)
            p_dists = np.sqrt(np.sum(p_diffs * p_diffs, axis=-1))
            np.fill_diagonal(p_dists, np.inf)
            replace_slot = int(np.argmin(p_dists.min(axis=1)))
            out[replace_slot] = accent
    return np.unique(out, axis=0)
