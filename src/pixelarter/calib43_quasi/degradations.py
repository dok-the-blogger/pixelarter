"""
Deterministic, independent quasi-pixelart degradations for calib43_quasi.

Every degradation is seeded strictly from SHA-256(seed_version:work_id:case_name) using NumPy PCG64
and Pillow so the benchmark is 100% reproducible and completely independent of training code.
"""

import hashlib
import io

import numpy as np
from PIL import Image, ImageFilter

CASES = (
    "clean",
    "subpixel_bicubic",
    "aa_halo_edge",
    "palette_drift_dust",
    "quasi_grid_3x_medoid",
    "quasi_grid_4x_mean",
    "craft_l_double_jaggy",
    "craft_encroach_band",
    "compound_quasi_hard",
)


def _rng_for(seed_version: str, work_id: str, case: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed_version}:{work_id}:{case}".encode()).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(digest[:16], "big")))


def isolated_1px_mask(rgb: np.ndarray) -> np.ndarray:
    """Pixels whose RGB differs from all 4 cardinal neighbors."""
    h, w, _ = rgb.shape
    if h < 3 or w < 3:
        return np.zeros((h, w), dtype=bool)
    p = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
    return (
        np.any(rgb != p[:-2, 1:-1], axis=2)
        & np.any(rgb != p[2:, 1:-1], axis=2)
        & np.any(rgb != p[1:-1, :-2], axis=2)
        & np.any(rgb != p[1:-1, 2:], axis=2)
    )


def _flat_mask(rgb: np.ndarray) -> np.ndarray:
    p = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
    return (
        np.all(rgb == p[:-2, 1:-1], axis=2)
        & np.all(rgb == p[2:, 1:-1], axis=2)
        & np.all(rgb == p[1:-1, :-2], axis=2)
        & np.all(rgb == p[1:-1, 2:], axis=2)
    )


def _jpeg_roundtrip(img: Image.Image, quality: int, subsampling: int = 2) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, subsampling=subsampling)
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert("RGB")


def _subpixel_bicubic(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w, _ = rgb.shape
    dx = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.28, 0.42))
    dy = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.28, 0.42))
    img = Image.fromarray(rgb, mode="RGB")
    shifted = img.transform(
        (w, h),
        Image.Transform.AFFINE,
        (1.0, 0.0, dx, 0.0, 1.0, dy),
        resample=Image.Resampling.BICUBIC,
    )
    return np.asarray(shifted, dtype=np.uint8)


def _aa_halo_edge(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = rgb.astype(np.float32)
    p = np.pad(out, ((1, 1), (1, 1), (0, 0)), mode="edge")
    nbr = 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
    edge = ~_flat_mask(rgb)
    alpha = 0.32
    mask = edge & (rng.random(rgb.shape[:2]) < 0.80)
    out[mask] = (1.0 - alpha) * out[mask] + alpha * nbr[mask]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _palette_drift_dust(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = rgb.astype(np.float32)
    lock = isolated_1px_mask(rgb)
    flat = _flat_mask(rgb)
    drift = rng.normal(0.0, 4.0, size=out.shape).astype(np.float32)
    drift = 0.5 * (drift + np.roll(drift, shift=1, axis=1))
    out[~lock] = out[~lock] + drift[~lock]
    out_u8 = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    dust = flat & (~lock) & (rng.random(rgb.shape[:2]) < 0.015)
    if np.any(dust):
        delta = rng.integers(-22, 23, size=(int(dust.sum()), 3))
        out_u8[dust] = np.clip(out_u8[dust].astype(np.int16) + delta, 0, 255).astype(np.uint8)
    out_u8[lock] = rgb[lock]
    return out_u8


def _quasi_grid_3x_medoid(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w, _ = rgb.shape
    hi = Image.fromarray(rgb, mode="RGB").resize((w * 3, h * 3), resample=Image.Resampling.NEAREST)
    dx = float(rng.uniform(-0.45, 0.45))
    dy = float(rng.uniform(-0.45, 0.45))
    hi = hi.transform(
        (w * 3, h * 3),
        Image.Transform.AFFINE,
        (1.0, 0.0, dx, 0.0, 1.0, dy),
        resample=Image.Resampling.BILINEAR,
    ).filter(ImageFilter.GaussianBlur(radius=0.55))
    arr = np.asarray(hi, dtype=np.uint8).reshape(h, 3, w, 3, 3).transpose(0, 2, 1, 3, 4)
    blocks = arr.reshape(h, w, 9, 3)
    # Deterministic per-channel median approximation of cell medoid (fast, exact on flat cells)
    return np.median(blocks, axis=2).astype(np.uint8)


def _quasi_grid_4x_mean(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w, _ = rgb.shape
    hi = Image.fromarray(rgb, mode="RGB").resize((w * 4, h * 4), resample=Image.Resampling.NEAREST)
    hi = hi.filter(ImageFilter.GaussianBlur(radius=0.75))
    hi = _jpeg_roundtrip(hi, quality=int(rng.integers(74, 86)), subsampling=2)
    arr = np.asarray(hi, dtype=np.float32).reshape(h, 4, w, 4, 3).transpose(0, 2, 1, 3, 4)
    return np.clip(np.rint(arr.mean(axis=(2, 3))), 0, 255).astype(np.uint8)


def _craft_l_double_jaggy(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w, _ = rgb.shape
    if h < 3 or w < 3:
        return rgb.copy()
    out = rgb.copy()
    lock = isolated_1px_mask(rgb)
    p = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
    up, dn, lt, rt = p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]
    for a, b in ((up, lt), (up, rt), (dn, lt), (dn, rt)):
        cand = (
            np.all(a == b, axis=2)
            & np.any(rgb != a, axis=2)
            & (~lock)
            & (rng.random((h, w)) < 0.35)
        )
        out[cand] = a[cand]
    out[lock] = rgb[lock]
    return out


def _craft_encroach_band(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w, _ = rgb.shape
    if h < 3 or w < 3:
        return rgb.copy()
    out = rgb.astype(np.float32)
    lock = isolated_1px_mask(rgb)
    shifted = np.roll(rgb, shift=1, axis=int(rng.integers(0, 2)))
    boundary = np.any(rgb != shifted, axis=2) & (~lock) & (rng.random((h, w)) < 0.20)
    out[boundary] = 0.25 * out[boundary] + 0.75 * shifted[boundary].astype(np.float32)
    out_u8 = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    out_u8[lock] = rgb[lock]
    return out_u8


def _compound_quasi_hard(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    step1 = _quasi_grid_4x_mean(rgb, rng)
    step2 = _aa_halo_edge(step1, rng)
    return _palette_drift_dust(step2, rng)


def generate_quasi_inputs(
    rgb: np.ndarray, work_id: str, seed_version: str = "calib43_quasi_v1"
) -> dict[str, np.ndarray]:
    """Deterministically generate all 9 calib43_quasi RGB inputs for one native-1x work."""
    return {
        "clean": rgb.copy(),
        "subpixel_bicubic": _subpixel_bicubic(
            rgb, _rng_for(seed_version, work_id, "subpixel_bicubic")
        ),
        "aa_halo_edge": _aa_halo_edge(rgb, _rng_for(seed_version, work_id, "aa_halo_edge")),
        "palette_drift_dust": _palette_drift_dust(
            rgb, _rng_for(seed_version, work_id, "palette_drift_dust")
        ),
        "quasi_grid_3x_medoid": _quasi_grid_3x_medoid(
            rgb, _rng_for(seed_version, work_id, "quasi_grid_3x_medoid")
        ),
        "quasi_grid_4x_mean": _quasi_grid_4x_mean(
            rgb, _rng_for(seed_version, work_id, "quasi_grid_4x_mean")
        ),
        "craft_l_double_jaggy": _craft_l_double_jaggy(
            rgb, _rng_for(seed_version, work_id, "craft_l_double_jaggy")
        ),
        "craft_encroach_band": _craft_encroach_band(
            rgb, _rng_for(seed_version, work_id, "craft_encroach_band")
        ),
        "compound_quasi_hard": _compound_quasi_hard(
            rgb, _rng_for(seed_version, work_id, "compound_quasi_hard")
        ),
    }
