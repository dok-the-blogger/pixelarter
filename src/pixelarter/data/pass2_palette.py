"""
Stage 8 Pass-2 palette-refinement degradation generator (pass2_palette_v1).

Synthesizes realistic Pass-1 residual artifacts (palette drift, 1px edge halos, sparse 1px dust,
diagonal L-jaggy thickening, micro-encroachment) alongside quasi-pixelart round-trips and a 20%
untouched clean identity lock, while protecting genuine isolated 1px target details.
"""

import numpy as np
from PIL import Image


def _isolated_1px_mask(arr: np.ndarray) -> np.ndarray:
    """Boolean mask of pixels whose RGB differs from all 4 cardinal neighbors."""
    h, w, _ = arr.shape
    if h < 3 or w < 3:
        return np.zeros((h, w), dtype=bool)
    p = np.pad(arr, ((1, 1), (1, 1), (0, 0)), mode="edge")
    diff_u = np.any(arr != p[:-2, 1:-1], axis=2)
    diff_d = np.any(arr != p[2:, 1:-1], axis=2)
    diff_l = np.any(arr != p[1:-1, :-2], axis=2)
    diff_r = np.any(arr != p[1:-1, 2:], axis=2)
    return diff_u & diff_d & diff_l & diff_r


def _flat_interior_mask(arr: np.ndarray) -> np.ndarray:
    """Boolean mask of pixels identical to all 4 cardinal neighbors."""
    p = np.pad(arr, ((1, 1), (1, 1), (0, 0)), mode="edge")
    same_u = np.all(arr == p[:-2, 1:-1], axis=2)
    same_d = np.all(arr == p[2:, 1:-1], axis=2)
    same_l = np.all(arr == p[1:-1, :-2], axis=2)
    same_r = np.all(arr == p[1:-1, 2:], axis=2)
    return same_u & same_d & same_l & same_r


def apply_palette_drift_and_halo(image: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Apply subtle palette drift and 1px anti-aliased edge halos while locking 1px details."""
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    out = arr.astype(np.float32)
    lock = _isolated_1px_mask(arr)

    # 1. 1px edge halo along color boundaries
    if rng.random() < 0.85:
        p = np.pad(out, ((1, 1), (1, 1), (0, 0)), mode="edge")
        nbr_mean = 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
        is_edge = ~_flat_interior_mask(arr)
        alpha = float(rng.uniform(0.12, 0.42))
        halo_mask = is_edge & (~lock) & (rng.random(arr.shape[:2]) < float(rng.uniform(0.45, 0.90)))
        out[halo_mask] = (1.0 - alpha) * out[halo_mask] + alpha * nbr_mean[halo_mask]

    # 2. Subtle palette drift on flat interiors (simulating Pass-1 continuous RGB overshoot)
    if rng.random() < 0.80:
        sigma = float(rng.uniform(1.5, 5.5))
        noise = rng.normal(0.0, sigma, size=out.shape).astype(np.float32)
        # Smooth spatially slightly by averaging with 1-shifted copy for coherent blotches
        if rng.random() < 0.5:
            noise = 0.5 * (noise + np.roll(noise, shift=1, axis=int(rng.integers(0, 2))))
        apply_mask = ~lock
        out[apply_mask] = out[apply_mask] + noise[apply_mask]

    out = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    out[lock] = arr[lock]
    return Image.fromarray(out, mode="RGB")


def apply_pass1_craft_and_dust(image: Image.Image, rng: np.random.Generator) -> Image.Image:
    """
    Simulate residual Stage 7 Pass-1 flaws:
    - Sparse 1px dust speckles on flat interiors (borrowed from nearby edge colors or drifted)
    - 1px diagonal L-corner thickening (jaggy doubles)
    - Micro-encroachment along high-contrast edges
    Strictly preserves true isolated 1px target details.
    """
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    out = arr.copy()
    h, w, _ = arr.shape
    lock = _isolated_1px_mask(arr)
    flat = _flat_interior_mask(arr)

    # 1. L-corner thickening along 1px diagonal steps
    if rng.random() < 0.70 and h >= 3 and w >= 3:
        p = np.pad(arr, ((1, 1), (1, 1), (0, 0)), mode="edge")
        up = p[:-2, 1:-1]
        dn = p[2:, 1:-1]
        lt = p[1:-1, :-2]
        rt = p[1:-1, 2:]
        prob = float(rng.uniform(0.15, 0.45))
        for a, b in ((up, lt), (up, rt), (dn, lt), (dn, rt)):
            same_ab = np.all(a == b, axis=2)
            diff_self = np.any(arr != a, axis=2)
            cand = same_ab & diff_self & (~lock) & (rng.random((h, w)) < prob)
            if np.any(cand):
                # Either full color snap or 65% blend to mimic partial thickening
                if rng.random() < 0.6:
                    out[cand] = a[cand]
                else:
                    blended = np.rint(
                        0.35 * out[cand].astype(np.float32) + 0.65 * a[cand].astype(np.float32)
                    )
                    out[cand] = np.clip(blended, 0, 255).astype(np.uint8)

    # 2. Sparse 1px dust speckles on flat interiors
    if rng.random() < 0.75:
        dust_prob = float(rng.uniform(0.004, 0.025))
        dust_mask = flat & (~lock) & (rng.random((h, w)) < dust_prob)
        if np.any(dust_mask):
            delta = rng.integers(-28, 29, size=(int(dust_mask.sum()), 3))
            # Ensure non-zero visible dust
            zero_rows = np.all(np.abs(delta) < 6, axis=1)
            if np.any(zero_rows):
                delta[zero_rows, 0] = rng.choice([-14, 14], size=int(zero_rows.sum()))
            dusted = np.clip(out[dust_mask].astype(np.int16) + delta, 0, 255).astype(np.uint8)
            out[dust_mask] = dusted

    # 3. 1px edge encroachment (a neighbor color bleeding 1px into a contrasting region)
    if rng.random() < 0.55 and h >= 3 and w >= 3:
        shift_axis = int(rng.integers(0, 2))
        shift_dir = int(rng.choice([-1, 1]))
        shifted = np.roll(arr, shift=shift_dir, axis=shift_axis)
        is_boundary = np.any(arr != shifted, axis=2)
        encroach = is_boundary & (~lock) & (rng.random((h, w)) < float(rng.uniform(0.08, 0.22)))
        if np.any(encroach):
            blend = float(rng.uniform(0.45, 0.85))
            mixed = np.rint(
                (1.0 - blend) * out[encroach].astype(np.float32)
                + blend * shifted[encroach].astype(np.float32)
            )
            out[encroach] = np.clip(mixed, 0, 255).astype(np.uint8)

    out[lock] = arr[lock]
    return Image.fromarray(out, mode="RGB")
