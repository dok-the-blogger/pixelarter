"""
Stage 8 / 8.1 / 8.2 Pass-2 palette-refinement degradation generators
(pass2_palette_v1, pass2_palette_v2, pass2_palette_v3).

- pass2_palette_v1: initial Stage 8.0 Pass-2 mixture preserved verbatim for reproducibility.
- pass2_palette_v2: Stage 8.1 idempotency-hardened mixture.
- pass2_palette_v3: Stage 8.2 ramp-preserving + global-canvas-aware Pass-2 mixture:
  * detects dense 8-bit multi-step ramps (1 <= dRGB <= 8 between cardinal neighbors) so synthetic
    float wobble never teaches the refiner to collapse narrow dRGB=3..4 isometric gradients into a
    single shade, while keeping full +/-1..4 RGB wobble on flat fills and edge halos on >8 RGB steps;
  * pairs with 35-40% real full-canvas `stage7-attractor-gated128x16` restorations in `Pass1TeacherCache`.
"""

import io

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


def _thin_stroke_1px_mask(arr: np.ndarray) -> np.ndarray:
    """Boolean mask of 1px-thin lines/strokes (differing on opposite cardinal sides)."""
    h, w, _ = arr.shape
    if h < 3 or w < 3:
        return np.zeros((h, w), dtype=bool)
    p = np.pad(arr, ((1, 1), (1, 1), (0, 0)), mode="edge")
    diff_u = np.any(arr != p[:-2, 1:-1], axis=2)
    diff_d = np.any(arr != p[2:, 1:-1], axis=2)
    diff_l = np.any(arr != p[1:-1, :-2], axis=2)
    diff_r = np.any(arr != p[1:-1, 2:], axis=2)
    return (diff_u & diff_d) | (diff_l & diff_r)


def _flat_interior_mask(arr: np.ndarray) -> np.ndarray:
    """Boolean mask of pixels identical to all 4 cardinal neighbors."""
    p = np.pad(arr, ((1, 1), (1, 1), (0, 0)), mode="edge")
    same_u = np.all(arr == p[:-2, 1:-1], axis=2)
    same_d = np.all(arr == p[2:, 1:-1], axis=2)
    same_l = np.all(arr == p[1:-1, :-2], axis=2)
    same_r = np.all(arr == p[1:-1, 2:], axis=2)
    return same_u & same_d & same_l & same_r


def _subtle_ramp_mask(arr: np.ndarray, max_step: int = 8) -> np.ndarray:
    """Boolean mask of pixels participating in subtle dense 8-bit gradients (1 <= dRGB <= max_step)."""
    i16 = arr.astype(np.int16)
    p = np.pad(i16, ((1, 1), (1, 1), (0, 0)), mode="edge")
    du = np.max(np.abs(i16 - p[:-2, 1:-1]), axis=2)
    dd = np.max(np.abs(i16 - p[2:, 1:-1]), axis=2)
    dl = np.max(np.abs(i16 - p[1:-1, :-2]), axis=2)
    dr = np.max(np.abs(i16 - p[1:-1, 2:]), axis=2)
    subtle = (
        ((du >= 1) & (du <= max_step))
        | ((dd >= 1) & (dd <= max_step))
        | ((dl >= 1) & (dl <= max_step))
        | ((dr >= 1) & (dr <= max_step))
    )
    # Dilate by 1px so plateau pixels directly bordering a subtle ramp step also avoid +/-5 wobble.
    sp = np.pad(subtle, ((1, 1), (1, 1)), mode="edge")
    return subtle | sp[:-2, 1:-1] | sp[2:, 1:-1] | sp[1:-1, :-2] | sp[1:-1, 2:]


def apply_palette_drift_and_halo(image: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Apply subtle palette drift and 1px anti-aliased edge halos while locking 1px details."""
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    out = arr.astype(np.float32)
    lock = _isolated_1px_mask(arr)

    if rng.random() < 0.85:
        p = np.pad(out, ((1, 1), (1, 1), (0, 0)), mode="edge")
        nbr_mean = 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
        is_edge = ~_flat_interior_mask(arr)
        alpha = float(rng.uniform(0.12, 0.42))
        halo_mask = is_edge & (~lock) & (rng.random(arr.shape[:2]) < float(rng.uniform(0.45, 0.90)))
        out[halo_mask] = (1.0 - alpha) * out[halo_mask] + alpha * nbr_mean[halo_mask]

    if rng.random() < 0.80:
        sigma = float(rng.uniform(1.5, 5.5))
        noise = rng.normal(0.0, sigma, size=out.shape).astype(np.float32)
        if rng.random() < 0.5:
            noise = 0.5 * (noise + np.roll(noise, shift=1, axis=int(rng.integers(0, 2))))
        apply_mask = ~lock
        out[apply_mask] = out[apply_mask] + noise[apply_mask]

    out = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    out[lock] = arr[lock]
    return Image.fromarray(out, mode="RGB")


def apply_pass1_craft_and_dust(image: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Legacy Stage 8.0 craft + flat-interior speckle generator (pass2_palette_v1)."""
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    out = arr.copy()
    h, w, _ = arr.shape
    lock = _isolated_1px_mask(arr)
    flat = _flat_interior_mask(arr)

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
                if rng.random() < 0.6:
                    out[cand] = a[cand]
                else:
                    blended = np.rint(
                        0.35 * out[cand].astype(np.float32) + 0.65 * a[cand].astype(np.float32)
                    )
                    out[cand] = np.clip(blended, 0, 255).astype(np.uint8)

    if rng.random() < 0.75:
        dust_prob = float(rng.uniform(0.004, 0.025))
        dust_mask = flat & (~lock) & (rng.random((h, w)) < dust_prob)
        if np.any(dust_mask):
            delta = rng.integers(-28, 29, size=(int(dust_mask.sum()), 3))
            zero_rows = np.all(np.abs(delta) < 6, axis=1)
            if np.any(zero_rows):
                delta[zero_rows, 0] = rng.choice([-14, 14], size=int(zero_rows.sum()))
            dusted = np.clip(out[dust_mask].astype(np.int16) + delta, 0, 255).astype(np.uint8)
            out[dust_mask] = dusted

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


def apply_pass2_v2_drift_and_halo(image: Image.Image, rng: np.random.Generator) -> Image.Image:
    """
    Stage 8.1 realistic Pass-1 float wobble + 1px edge halo contamination.

    Interior drift is strictly bounded to sub-threshold Pass-1 RGB float chatter (±1..5 RGB units)
    so the network cleans raw palette bloat without ever erasing real >=10 RGB authorial 1px dots.
    """
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    out = arr.astype(np.float32)
    lock = _isolated_1px_mask(arr)
    thin = _thin_stroke_1px_mask(arr)
    flat = _flat_interior_mask(arr)

    if rng.random() < 0.85:
        p = np.pad(out, ((1, 1), (1, 1), (0, 0)), mode="edge")
        nbr_mean = 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
        is_edge = (~flat) & (~lock) & (~thin)
        alpha = float(rng.uniform(0.10, 0.40))
        halo_mask = is_edge & (rng.random(arr.shape[:2]) < float(rng.uniform(0.40, 0.88)))
        out[halo_mask] = (1.0 - alpha) * out[halo_mask] + alpha * nbr_mean[halo_mask]

    if rng.random() < 0.88:
        sigma = float(rng.uniform(0.9, 2.6))
        noise = np.clip(rng.normal(0.0, sigma, size=out.shape), -5.0, 5.0).astype(np.float32)
        if rng.random() < 0.55:
            noise = 0.5 * (noise + np.roll(noise, shift=1, axis=int(rng.integers(0, 2))))
        apply_mask = ~lock
        out[apply_mask] = out[apply_mask] + noise[apply_mask]

    if rng.random() < 0.60:
        micro_mask = flat & (~lock) & (rng.random(arr.shape[:2]) < float(rng.uniform(0.02, 0.08)))
        if np.any(micro_mask):
            delta = rng.integers(-5, 6, size=(int(micro_mask.sum()), 3)).astype(np.float32)
            out[micro_mask] = out[micro_mask] + delta

    out = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    out[lock] = arr[lock]
    return Image.fromarray(out, mode="RGB")


def apply_pass2_v3_drift_and_halo(image: Image.Image, rng: np.random.Generator) -> Image.Image:
    """
    Stage 8.2 ramp-preserving Pass-1 float wobble + high-contrast 1px edge halo generator.

    Protects subtle 8-bit ramps (dRGB <= 8) from artificial +/-5 RGB cross-step mixing (capping
    ramp-band wobble to realistic +/-1 LSB Pass-1 rounding), while applying full +/-1..4 RGB
    wobble on broad plateaus and anti-aliased halos on contrast boundaries (>8 RGB).
    """
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    out = arr.astype(np.float32)
    lock = _isolated_1px_mask(arr)
    thin = _thin_stroke_1px_mask(arr)
    flat = _flat_interior_mask(arr)
    ramp = _subtle_ramp_mask(arr, max_step=8)

    # 1. Anti-aliased 1px edge halos strictly on contrast boundaries (excluding subtle ramps).
    if rng.random() < 0.85:
        p = np.pad(out, ((1, 1), (1, 1), (0, 0)), mode="edge")
        nbr_mean = 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
        is_contrast_edge = (~flat) & (~lock) & (~thin) & (~ramp)
        alpha = float(rng.uniform(0.10, 0.38))
        halo_mask = is_contrast_edge & (
            rng.random(arr.shape[:2]) < float(rng.uniform(0.40, 0.85))
        )
        out[halo_mask] = (1.0 - alpha) * out[halo_mask] + alpha * nbr_mean[halo_mask]

    # 2. Continuous Pass-1 float wobble: +/-1..4 RGB on broad fills, max +/-1 LSB on subtle ramps.
    if rng.random() < 0.88:
        sigma = float(rng.uniform(0.8, 2.2))
        noise = np.clip(rng.normal(0.0, sigma, size=out.shape), -4.0, 4.0).astype(np.float32)
        if rng.random() < 0.55:
            noise = 0.5 * (noise + np.roll(noise, shift=1, axis=int(rng.integers(0, 2))))
        broad_mask = (~lock) & (~ramp)
        ramp_mask = (~lock) & ramp
        out[broad_mask] = out[broad_mask] + noise[broad_mask]
        out[ramp_mask] = out[ramp_mask] + np.clip(noise[ramp_mask] * 0.4, -1.0, 1.0)

    # 3. Sparse micro-chatter strictly inside non-ramp flat plateaus.
    if rng.random() < 0.55:
        micro_mask = (
            flat & (~lock) & (~ramp) & (rng.random(arr.shape[:2]) < float(rng.uniform(0.02, 0.07)))
        )
        if np.any(micro_mask):
            delta = rng.integers(-4, 5, size=(int(micro_mask.sum()), 3)).astype(np.float32)
            out[micro_mask] = out[micro_mask] + delta

    out = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    out[lock] = arr[lock]
    return Image.fromarray(out, mode="RGB")


def apply_pass2_v2_craft(
    image: Image.Image,
    rng: np.random.Generator,
    *,
    protect_subtle_ramps: bool = False,
) -> Image.Image:
    """
    Stage 8.1 / 8.2 structural Pass-1 boundary flaws (L-corner partial doubles & 1px edge bleed)
    with zero interior 1px dust speckles and full protection of isolated 1px & thin strokes.
    """
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    out = arr.copy()
    h, w, _ = arr.shape
    lock = _isolated_1px_mask(arr)
    thin = _thin_stroke_1px_mask(arr)
    protect = lock | thin
    if protect_subtle_ramps:
        protect = protect | _subtle_ramp_mask(arr, max_step=6)

    if rng.random() < 0.75 and h >= 3 and w >= 3:
        p = np.pad(arr, ((1, 1), (1, 1), (0, 0)), mode="edge")
        up = p[:-2, 1:-1]
        dn = p[2:, 1:-1]
        lt = p[1:-1, :-2]
        rt = p[1:-1, 2:]
        prob = float(rng.uniform(0.12, 0.35))
        for a, b in ((up, lt), (up, rt), (dn, lt), (dn, rt)):
            same_ab = np.all(a == b, axis=2)
            diff_self = np.any(arr != a, axis=2)
            cand = same_ab & diff_self & (~protect) & (rng.random((h, w)) < prob)
            if np.any(cand):
                alpha = float(rng.uniform(0.35, 0.72))
                blended = np.rint(
                    (1.0 - alpha) * out[cand].astype(np.float32)
                    + alpha * a[cand].astype(np.float32)
                )
                out[cand] = np.clip(blended, 0, 255).astype(np.uint8)

    if rng.random() < 0.60 and h >= 3 and w >= 3:
        shift_axis = int(rng.integers(0, 2))
        shift_dir = int(rng.choice([-1, 1]))
        shifted = np.roll(arr, shift=shift_dir, axis=shift_axis)
        is_boundary = np.any(arr != shifted, axis=2)
        encroach = is_boundary & (~protect) & (rng.random((h, w)) < float(rng.uniform(0.06, 0.18)))
        if np.any(encroach):
            blend = float(rng.uniform(0.25, 0.60))
            mixed = np.rint(
                (1.0 - blend) * out[encroach].astype(np.float32)
                + blend * shifted[encroach].astype(np.float32)
            )
            out[encroach] = np.clip(mixed, 0, 255).astype(np.uint8)

    out[lock] = arr[lock]
    return Image.fromarray(out, mode="RGB")


def apply_pass2_v2_mild_ringing(image: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Mild high-quality JPEG chroma/ringing residual with isolated 1px details locked."""
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    lock = _isolated_1px_mask(arr)
    buf = io.BytesIO()
    quality = int(rng.integers(85, 97))
    subsampling = 0 if rng.random() < 0.6 else 2
    image.convert("RGB").save(buf, format="JPEG", quality=quality, subsampling=subsampling)
    buf.seek(0)
    with Image.open(buf) as decoded:
        out = np.asarray(decoded.convert("RGB"), dtype=np.uint8).copy()
    out[lock] = arr[lock]
    return Image.fromarray(out, mode="RGB")
