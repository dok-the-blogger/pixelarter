import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gated_residual import GatedResidualBlock

# 26 integer offsets of the 3x3x3 L_inf <= 1 cube (excluding (0, 0, 0)).
# Suppresses +/-1 LSB Pass-1 float wobble across all 3 RGB channels while
# keeping every authorial palette step with L_inf >= 2 (including dRGB = 2..4
# dense 8-bit isometric ramps) as an exact, un-averaged modal peak.
_LINF1_OFFSETS: tuple[tuple[int, int, int], ...] = tuple(
    (dr, dg, db)
    for dr in (-1, 0, 1)
    for dg in (-1, 0, 1)
    for db in (-1, 0, 1)
    if dr != 0 or dg != 0 or db != 0
)

_ALL27_OFFSETS: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0),
    *_LINF1_OFFSETS,
)


def _build_flatness_weight_lut() -> np.ndarray:
    lut = np.zeros((256, 5), dtype=np.int64)
    for diff_u8 in range(256):
        flat_f = math.exp(-14.0 * (diff_u8 / 255.0))
        for same_cnt in range(5):
            val = (flat_f * flat_f) * (1.0 + 0.75 * same_cnt) * 16384.0
            lut[diff_u8, same_cnt] = max(1, int(math.floor(val + 0.5)))
    return lut


_WEIGHT_LUT_INT64: np.ndarray = _build_flatness_weight_lut()


@dataclass(slots=True)
class GlobalCanvasPalette:
    """De-jittered exact-24-bit RGB histogram peaks extracted from a full Pass-1 canvas."""

    peak_keys: np.ndarray  # (M,) int32 packed 24-bit keys (r << 16) | (g << 8) | b
    peak_rgb: np.ndarray  # (M, 3) float32 in [0, 1]
    peak_masses: np.ndarray  # (M,) int64 absorbed integer flatness mass
    peak_conf: np.ndarray  # (M,) float32 normalized log1p mass in (0, 1]
    cube_owner: dict[int, int]  # packed 24-bit key in L_inf<=1 cube -> highest-priority peak idx


def _srgb_to_linear(rgb: torch.Tensor) -> torch.Tensor:
    rgb_c = rgb.clamp(0.0, 1.0)
    return torch.where(
        rgb_c <= 0.04045,
        rgb_c / 12.92,
        ((rgb_c + 0.055) / 1.055).clamp_min(1e-8) ** 2.4,
    )


def rgb_to_oklab(rgb: torch.Tensor) -> torch.Tensor:
    """Convert RGB tensor in [0, 1] with channel dim -1 or 1 to OKLab."""
    if rgb.ndim == 4 and rgb.shape[1] == 3:
        lin = _srgb_to_linear(rgb)
        r, g, b = lin[:, 0], lin[:, 1], lin[:, 2]
        l_ch = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).clamp_min(1e-8) ** (
            1.0 / 3.0
        )
        m_ch = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).clamp_min(1e-8) ** (
            1.0 / 3.0
        )
        s_ch = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).clamp_min(1e-8) ** (
            1.0 / 3.0
        )
        L = 0.2104542553 * l_ch + 0.7936177850 * m_ch - 0.0040720468 * s_ch
        a = 1.9779984951 * l_ch - 2.4285922050 * m_ch + 0.4505937099 * s_ch
        b_lab = 0.0259040371 * l_ch + 0.7827717662 * m_ch - 0.8086757660 * s_ch
        return torch.stack((L, a, b_lab), dim=1)

    lin = _srgb_to_linear(rgb)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l_ch = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).clamp_min(1e-8) ** (1.0 / 3.0)
    m_ch = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).clamp_min(1e-8) ** (1.0 / 3.0)
    s_ch = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).clamp_min(1e-8) ** (1.0 / 3.0)
    L = 0.2104542553 * l_ch + 0.7936177850 * m_ch - 0.0040720468 * s_ch
    a = 1.9779984951 * l_ch - 2.4285922050 * m_ch + 0.4505937099 * s_ch
    b_lab = 0.0259040371 * l_ch + 0.7827717662 * m_ch - 0.8086757660 * s_ch
    return torch.stack((L, a, b_lab), dim=-1)


def _rgb_np_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Vectorized float32 NumPy RGB [..., 3] in [0, 1] -> OKLab [..., 3]."""
    rgb_c = np.clip(rgb.astype(np.float32, copy=False), 0.0, 1.0)
    lin = np.where(
        rgb_c <= 0.04045,
        rgb_c / np.float32(12.92),
        np.power(
            np.maximum((rgb_c + np.float32(0.055)) / np.float32(1.055), np.float32(1e-8)),
            np.float32(2.4),
        ),
    ).astype(np.float32, copy=False)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    cbrt_exp = np.float32(1.0 / 3.0)
    l_ch = np.power(
        np.maximum(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b, 1e-8), cbrt_exp
    )
    m_ch = np.power(
        np.maximum(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b, 1e-8), cbrt_exp
    )
    s_ch = np.power(
        np.maximum(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b, 1e-8), cbrt_exp
    )
    L = 0.2104542553 * l_ch + 0.7936177850 * m_ch - 0.0040720468 * s_ch
    a = 1.9779984951 * l_ch - 2.4285922050 * m_ch + 0.4505937099 * s_ch
    b_lab = 0.0259040371 * l_ch + 0.7827717662 * m_ch - 0.8086757660 * s_ch
    return np.stack((L, a, b_lab), axis=-1).astype(np.float32, copy=False)


def _to_hwc_u8_and_f32(image: np.ndarray | torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Normalize (H,W,3) uint8/float or (3,H,W)/(1,3,H,W) tensor to (u8 int32, f32 [0,1])."""
    if isinstance(image, torch.Tensor):
        t = image.detach().cpu()
        if t.ndim == 4:
            if t.shape[0] != 1:
                raise ValueError(f"Expected single canvas tensor, got shape {tuple(t.shape)}")
            t = t[0]
        if t.ndim == 3 and t.shape[0] == 3 and t.shape[-1] != 3:
            arr = t.permute(1, 2, 0).contiguous().numpy()
        else:
            arr = t.contiguous().numpy()
    else:
        arr = np.asarray(image)
        if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
            arr = np.transpose(arr, (1, 2, 0))

    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB image, got shape {arr.shape}")

    if arr.dtype == np.uint8:
        u8 = arr.astype(np.int32)
        f32 = u8.astype(np.float32) / np.float32(255.0)
    else:
        f32 = np.clip(arr.astype(np.float32, copy=False), 0.0, 1.0)
        u8 = np.clip(np.floor(f32 * 255.0 + 0.5), 0.0, 255.0).astype(np.int32)
    return u8, f32


def _compute_exact_rgb_peaks_hwc(
    u8: np.ndarray,
    *,
    max_peaks: int,
    max_scan: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute 4-neighbor plateau-weighted 24-bit RGB histogram and greedy L_inf <= 1 Peak NMS.

    Returns:
        peak_keys (P,), peak_masses (P,), peak_conf (P,),
        uniq_k (U,), uniq_masses (U,), flat_keys (N,), flat_w_int (N,)
    """
    padded = np.pad(u8, ((1, 1), (1, 1), (0, 0)), mode="edge")
    du = np.max(np.abs(u8 - padded[:-2, 1:-1]), axis=2)
    dd = np.max(np.abs(u8 - padded[2:, 1:-1]), axis=2)
    dl = np.max(np.abs(u8 - padded[1:-1, :-2]), axis=2)
    dr = np.max(np.abs(u8 - padded[1:-1, 2:]), axis=2)
    max_nbr = np.maximum(np.maximum(du, dd), np.maximum(dl, dr))
    same_cnt = (
        (du <= 1).astype(np.int32)
        + (dd <= 1).astype(np.int32)
        + (dl <= 1).astype(np.int32)
        + (dr <= 1).astype(np.int32)
    )
    w_int = _WEIGHT_LUT_INT64[max_nbr, same_cnt]
    keys = (u8[:, :, 0] << 16) | (u8[:, :, 1] << 8) | u8[:, :, 2]

    flat_keys = keys.ravel()
    flat_w_int = w_int.ravel()
    uniq_k, inv = np.unique(flat_keys, return_inverse=True)
    uniq_masses = np.bincount(inv, weights=flat_w_int).astype(np.int64)

    # uniq_k is strictly ascending; stable sort on -uniq_masses yields exact (-mass, key24) order.
    order = np.argsort(-uniq_masses, kind="mergesort")
    if len(order) > max_scan:
        order = order[:max_scan]

    accepted_owner: dict[int, int] = {}
    peak_keys_list: list[int] = []
    peak_masses_list: list[int] = []

    for idx in order:
        k = int(uniq_k[idx])
        m = int(uniq_masses[idx])
        r = (k >> 16) & 255
        g = (k >> 8) & 255
        b = k & 255
        best_p = -1
        for dr_o, dg_o, db_o in _LINF1_OFFSETS:
            nr, ng, nb = r + dr_o, g + dg_o, b + db_o
            if 0 <= nr <= 255 and 0 <= ng <= 255 and 0 <= nb <= 255:
                p_idx = accepted_owner.get((nr << 16) | (ng << 8) | nb, -1)
                if p_idx != -1 and (best_p == -1 or p_idx < best_p):
                    best_p = p_idx
        if best_p != -1:
            peak_masses_list[best_p] += m
        elif len(peak_keys_list) < max_peaks:
            p_idx = len(peak_keys_list)
            accepted_owner[k] = p_idx
            peak_keys_list.append(k)
            peak_masses_list.append(m)

    peak_keys = np.asarray(peak_keys_list, dtype=np.int32)
    peak_masses = np.asarray(peak_masses_list, dtype=np.int64)
    if len(peak_masses) > 0:
        max_log = max(1e-8, math.log1p(float(peak_masses.max())))
        peak_conf = np.clip(np.log1p(peak_masses.astype(np.float64)) / max_log, 0.0, 1.0).astype(
            np.float32
        )
    else:
        peak_conf = np.zeros((0,), dtype=np.float32)

    return peak_keys, peak_masses, peak_conf, uniq_k, uniq_masses, flat_keys, flat_w_int


def _keys_to_rgb_f32(keys: np.ndarray) -> np.ndarray:
    if len(keys) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    r = ((keys >> 16) & 255).astype(np.float32) / np.float32(255.0)
    g = ((keys >> 8) & 255).astype(np.float32) / np.float32(255.0)
    b = (keys & 255).astype(np.float32) / np.float32(255.0)
    return np.stack((r, g, b), axis=-1)


def extract_global_canvas_palette(
    canvas: np.ndarray | torch.Tensor,
    *,
    max_peaks: int = 256,
    max_scan: int = 2048,
) -> GlobalCanvasPalette:
    """
    Extract up to `max_peaks` exact-24-bit RGB histogram peaks from a full Pass-1 canvas.

    Suppresses +/-1 LSB float wobble around dominant plateaus (keeping exact modal 8-bit RGB
    without averaging adjacent ramp shades) while preserving every dRGB >= 2 palette step.
    """
    u8, _ = _to_hwc_u8_and_f32(canvas)
    peak_keys, peak_masses, peak_conf, _, _, _, _ = _compute_exact_rgb_peaks_hwc(
        u8, max_peaks=max_peaks, max_scan=max_scan
    )
    peak_rgb = _keys_to_rgb_f32(peak_keys)

    # Map every cell of each accepted peak's 3x3x3 L_inf<=1 cube to the strongest owning peak.
    cube_owner: dict[int, int] = {}
    for p_idx in range(len(peak_keys) - 1, -1, -1):
        k = int(peak_keys[p_idx])
        r, g, b = (k >> 16) & 255, (k >> 8) & 255, k & 255
        for dr_o, dg_o, db_o in _ALL27_OFFSETS:
            nr, ng, nb = r + dr_o, g + dg_o, b + db_o
            if 0 <= nr <= 255 and 0 <= ng <= 255 and 0 <= nb <= 255:
                cube_owner[(nr << 16) | (ng << 8) | nb] = p_idx

    return GlobalCanvasPalette(
        peak_keys=peak_keys,
        peak_rgb=peak_rgb,
        peak_masses=peak_masses,
        peak_conf=peak_conf,
        cube_owner=cube_owner,
    )


def _mark_cube_covered(covered: set[int], key24: int) -> None:
    r, g, b = (key24 >> 16) & 255, (key24 >> 8) & 255, key24 & 255
    for dr_o, dg_o, db_o in _ALL27_OFFSETS:
        nr, ng, nb = r + dr_o, g + dg_o, b + db_o
        if 0 <= nr <= 255 and 0 <= ng <= 255 and 0 <= nb <= 255:
            covered.add((nr << 16) | (ng << 8) | nb)


def _append_global_anchors(
    anchors: list[tuple[float, float, float, float, float]],
    covered_cube: set[int],
    global_palette: GlobalCanvasPalette,
    uniq_k: np.ndarray,
    uniq_m: np.ndarray,
    max_local_log: float,
    k_global_cap: int,
) -> None:
    m_glob = len(global_palette.peak_keys)
    tile_sup = np.zeros((m_glob,), dtype=np.int64)
    cube_map = global_palette.cube_owner
    for uk, um in zip(uniq_k.tolist(), uniq_m.tolist(), strict=True):
        g_idx = cube_map.get(int(uk), -1)
        if g_idx != -1:
            tile_sup[g_idx] += int(um)

    present_indices = [i for i in range(m_glob) if tile_sup[i] > 0]
    present_indices.sort(
        key=lambda i: (
            -float(tile_sup[i]) * (1.0 + float(global_palette.peak_conf[i])),
            int(global_palette.peak_keys[i]),
        )
    )
    absent_indices = [i for i in range(m_glob) if tile_sup[i] == 0]
    ordered_global = (present_indices + absent_indices)[: min(k_global_cap, m_glob)]

    for g_idx in ordered_global:
        gk = int(global_palette.peak_keys[g_idx])
        rgb_g = global_palette.peak_rgb[g_idx]
        g_conf = float(global_palette.peak_conf[g_idx])
        sup_val = int(tile_sup[g_idx])
        l_conf = min(1.0, math.log1p(float(sup_val)) / max_local_log) if sup_val > 0 else 0.0
        anchors.append((float(rgb_g[0]), float(rgb_g[1]), float(rgb_g[2]), g_conf, l_conf))
        _mark_cube_covered(covered_cube, gk)


def _collect_stage82_anchors(
    local_keys: np.ndarray,
    local_confs: np.ndarray,
    uniq_k: np.ndarray,
    uniq_m: np.ndarray,
    max_local_log: float,
    k_anchors: int,
    k_global_cap: int,
    global_palette: GlobalCanvasPalette | None,
) -> list[tuple[float, float, float, float, float]]:
    anchors: list[tuple[float, float, float, float, float]] = []
    covered_cube: set[int] = set()
    if global_palette is not None and len(global_palette.peak_keys) > 0:
        _append_global_anchors(
            anchors, covered_cube, global_palette, uniq_k, uniq_m, max_local_log, k_global_cap
        )

    cube_lookup = global_palette.cube_owner if global_palette is not None else None
    for lk_val, l_conf_val in zip(local_keys.tolist(), local_confs.tolist(), strict=True):
        if len(anchors) >= k_anchors:
            break
        lk = int(lk_val)
        if lk in covered_cube:
            continue
        g_idx = cube_lookup.get(lk, -1) if cube_lookup is not None else -1
        g_conf = float(global_palette.peak_conf[g_idx]) if (g_idx != -1 and global_palette) else 0.0
        anchors.append(
            (
                ((lk >> 16) & 255) / 255.0,
                ((lk >> 8) & 255) / 255.0,
                (lk & 255) / 255.0,
                g_conf,
                float(l_conf_val),
            )
        )
        _mark_cube_covered(covered_cube, lk)

    if not anchors:
        anchors.append((0.0, 0.0, 0.0, 0.0, 0.0))
    while len(anchors) < k_anchors:
        anchors.append(anchors[0])
    return anchors


def build_single_tile_stage82_palette(
    tile: np.ndarray | torch.Tensor,
    *,
    palette_size: int = 64,
    global_palette: GlobalCanvasPalette | None = None,
) -> np.ndarray:
    """
    Build a deterministic (K, 5) Stage 8.2 candidate palette [R, G, B, global_conf, local_conf]
    for a single tile, optionally conditioned on full-canvas `GlobalCanvasPalette` peaks.
    """
    if palette_size < 4:
        raise ValueError(f"palette_size must be >= 4, got {palette_size!r}")

    u8, f32 = _to_hwc_u8_and_f32(tile)
    k_anchors = (palette_size * 3) // 4  # 48 for K=64
    k_fps = palette_size - k_anchors  # 16 for K=64
    k_global_cap = (palette_size * 5) // 8  # 40 for K=64

    (
        local_keys,
        local_masses,
        local_confs,
        uniq_k,
        uniq_m,
        flat_keys,
        flat_w_int,
    ) = _compute_exact_rgb_peaks_hwc(u8, max_peaks=k_anchors + 16, max_scan=512)

    max_local_log = (
        max(1e-8, math.log1p(float(local_masses.max()))) if len(local_masses) > 0 else 1.0
    )
    anchors = _collect_stage82_anchors(
        local_keys, local_confs, uniq_k, uniq_m, max_local_log, k_anchors, k_global_cap, global_palette
    )
    cube_lookup = global_palette.cube_owner if global_palette is not None else None

    out = np.empty((palette_size, 5), dtype=np.float32)
    out[:k_anchors] = np.asarray(anchors[:k_anchors], dtype=np.float32)

    pixels_rgb = f32.reshape(-1, 3)
    pixels_lab = _rgb_np_to_oklab(pixels_rgb)
    anchors_lab = _rgb_np_to_oklab(out[:k_anchors, :3])

    diff = pixels_lab[:, None, :] - anchors_lab[None, :, :]
    min_dist_sq = np.min(np.sum(diff * diff, axis=-1), axis=1)
    min_dist_sq = np.where(min_dist_sq < np.float32(1e-10), np.float32(0.0), min_dist_sq)

    for step in range(k_fps):
        farthest_idx = int(np.argmax(min_dist_sq))
        chosen_rgb = pixels_rgb[farthest_idx]
        chosen_lab = pixels_lab[farthest_idx]
        pk = int(flat_keys[farthest_idx])
        g_idx = cube_lookup.get(pk, -1) if cube_lookup is not None else -1
        g_conf = float(global_palette.peak_conf[g_idx]) if (g_idx != -1 and global_palette) else 0.0
        l_conf = min(1.0, math.log1p(float(flat_w_int[farthest_idx])) / max_local_log)
        slot = k_anchors + step
        out[slot, 0] = chosen_rgb[0]
        out[slot, 1] = chosen_rgb[1]
        out[slot, 2] = chosen_rgb[2]
        out[slot, 3] = g_conf
        out[slot, 4] = l_conf
        if step + 1 < k_fps:
            d_new = pixels_lab - chosen_lab[None, :]
            dist_sq_new = np.sum(d_new * d_new, axis=-1)
            dist_sq_new = np.where(dist_sq_new < np.float32(1e-10), np.float32(0.0), dist_sq_new)
            min_dist_sq = np.minimum(min_dist_sq, dist_sq_new)

    return np.clip(out, 0.0, 1.0)


@torch.no_grad()
def extract_stage82_candidate_palette(
    x: torch.Tensor,
    palette_size: int = 64,
    *,
    global_palette: GlobalCanvasPalette | list[GlobalCanvasPalette | None] | None = None,
) -> torch.Tensor:
    """
    Extract Stage 8.2 candidate palettes (B, K, 5) for a batch of tiles x (B, 3, H, W),
    preserving strict per-sample independence along dim=0.
    """
    x_cpu = x.detach().float().clamp(0.0, 1.0).permute(0, 2, 3, 1).contiguous().cpu().numpy()
    b_size = x_cpu.shape[0]
    batch_out = np.empty((b_size, palette_size, 5), dtype=np.float32)
    for i in range(b_size):
        gp_i = global_palette[i] if isinstance(global_palette, list) else global_palette
        batch_out[i] = build_single_tile_stage82_palette(
            x_cpu[i], palette_size=palette_size, global_palette=gp_i
        )
    return torch.from_numpy(batch_out).to(device=x.device, dtype=torch.float32)


@torch.no_grad()
def extract_candidate_palette(
    x: torch.Tensor,
    palette_size: int = 48,
    *,
    fine_buckets: bool = True,
) -> torch.Tensor:
    """
    Legacy Stage 8.0 / 8.1 dynamic candidate RGB palette (B, K, 3) from tile x (B, 3, H, W).

    Preserved verbatim for bit-exact reproduction of Stage 8.0 (K=32, 5-bit) and Stage 8.1
    (K=48, 6-bit) checkpoints and existing WebGPU v1 parity suites.
    """
    if palette_size < 2:
        raise ValueError(f"palette_size must be >= 2, got {palette_size!r}")

    x_f = x.detach().float().clamp(0.0, 1.0)
    b_size, _, h, w = x_f.shape
    n_pixels = h * w
    device = x_f.device

    padded = F.pad(x_f, (1, 1, 1, 1), mode="replicate")
    diff_u = (x_f - padded[:, :, :-2, 1:-1]).abs().amax(dim=1)
    diff_d = (x_f - padded[:, :, 2:, 1:-1]).abs().amax(dim=1)
    diff_l = (x_f - padded[:, :, 1:-1, :-2]).abs().amax(dim=1)
    diff_r = (x_f - padded[:, :, 1:-1, 2:]).abs().amax(dim=1)
    max_nbr = torch.maximum(torch.maximum(diff_u, diff_d), torch.maximum(diff_l, diff_r))
    flat_w = torch.exp(-12.0 * max_nbr).reshape(b_size, n_pixels)

    pixels_rgb = x_f.permute(0, 2, 3, 1).reshape(b_size, n_pixels, 3)
    pixels_lab = rgb_to_oklab(pixels_rgb)

    k_flat = palette_size // 2
    k_fps = palette_size - k_flat
    if fine_buckets:
        q = (pixels_rgb * 63.0).round().long().clamp(0, 63)
        bucket_idx = (q[:, :, 0] << 12) | (q[:, :, 1] << 6) | q[:, :, 2]
        num_buckets = 262144
        pixel_w = flat_w * flat_w + 1e-4
    else:
        q = (pixels_rgb * 31.0).round().long().clamp(0, 31)
        bucket_idx = (q[:, :, 0] << 10) | (q[:, :, 1] << 5) | q[:, :, 2]
        num_buckets = 32768
        pixel_w = flat_w + 1e-4

    weight_acc = torch.zeros((b_size, num_buckets), device=device, dtype=torch.float32)
    weight_acc.scatter_add_(1, bucket_idx, pixel_w)

    top_w, top_buckets = torch.topk(weight_acc, k=k_flat, dim=1, largest=True, sorted=True)

    matches = bucket_idx.unsqueeze(2) == top_buckets.unsqueeze(1)
    w_match = matches.float() * pixel_w.unsqueeze(2)
    denom = w_match.sum(dim=1, keepdim=True).clamp_min(1e-8)
    weighted_rgb = torch.einsum("bnk,bnc->bkc", w_match, pixels_rgb) / denom.transpose(1, 2)

    fallback_rgb = weighted_rgb[:, 0:1, :].expand(-1, k_flat, -1)
    has_weight = (top_w > 0.0).unsqueeze(-1)
    flat_anchors = torch.where(has_weight, weighted_rgb, fallback_rgb)

    anchors_lab = rgb_to_oklab(flat_anchors)
    min_dist = torch.cdist(
        pixels_lab, anchors_lab, p=2, compute_mode="donot_use_mm_for_euclid_dist"
    ).amin(dim=2)
    min_dist = torch.where(min_dist < 1e-5, torch.zeros_like(min_dist), min_dist)

    fps_colors = torch.empty((b_size, k_fps, 3), device=device, dtype=torch.float32)
    batch_arange = torch.arange(b_size, device=device)
    for step in range(k_fps):
        farthest_idx = min_dist.argmax(dim=1)
        chosen_rgb = pixels_rgb[batch_arange, farthest_idx]
        chosen_lab = pixels_lab[batch_arange, farthest_idx]
        fps_colors[:, step, :] = chosen_rgb
        if step + 1 < k_fps:
            dist_new = (pixels_lab - chosen_lab.unsqueeze(1)).norm(dim=-1)
            min_dist = torch.minimum(min_dist, dist_new)

    return torch.cat((flat_anchors, fps_colors), dim=1).clamp(0.0, 1.0)


class PalettePointerHead(nn.Module):
    """
    Differentiable OKLab palette pointer head with identity snap_gate and global-peak priors.

    Supports three checkpoint generations cleanly via `_palette_version`:
    - v0 (Stage 8.0): K=32 5-bit local palette, no snap_gate, no meta projections.
    - v1 (Stage 8.1): K=48 6-bit local palette + rectified snap_gate (`deadzone=0.03`).
    - v2 (Stage 8.2): K=64 exact-24-bit L_inf<=1 NMS + Full-Canvas Global Peaks with 5-channel
      palette input `[R, G, B, global_conf, local_conf]` driving `meta_key_proj` & `meta_logit_proj`.
    """

    def __init__(
        self,
        in_channels: int,
        pointer_dim: int = 32,
        residual_cap: float = 0.08,
        gate_deadzone: float = 0.03,
    ):
        super().__init__()
        self.pointer_dim = pointer_dim
        self.residual_cap = float(residual_cap)
        self.gate_deadzone = float(gate_deadzone)
        self.scale = 1.0 / math.sqrt(pointer_dim)
        self._legacy_v1_mode = False
        self._palette_version = 2

        self.query_proj = nn.Conv2d(in_channels, pointer_dim, kernel_size=1)
        nn.init.zeros_(self.query_proj.weight)
        nn.init.zeros_(self.query_proj.bias)

        self.temp_proj = nn.Conv2d(in_channels, 1, kernel_size=1)
        nn.init.zeros_(self.temp_proj.weight)
        nn.init.constant_(self.temp_proj.bias, -2.2)

        self.res_proj = nn.Conv2d(in_channels, 3, kernel_size=1)
        nn.init.zeros_(self.res_proj.weight)
        nn.init.zeros_(self.res_proj.bias)

        self.snap_gate_proj = nn.Conv2d(in_channels, 1, kernel_size=1)
        nn.init.zeros_(self.snap_gate_proj.weight)
        nn.init.constant_(self.snap_gate_proj.bias, -1.8)

        self.key_mlp = nn.Sequential(
            nn.Linear(6, pointer_dim),
            nn.GELU(),
            nn.Linear(pointer_dim, pointer_dim),
        )
        self.meta_key_proj = nn.Linear(2, pointer_dim)
        nn.init.zeros_(self.meta_key_proj.weight)
        nn.init.zeros_(self.meta_key_proj.bias)

        self.meta_logit_proj = nn.Linear(2, 1)
        with torch.no_grad():
            self.meta_logit_proj.weight.copy_(torch.tensor([[0.35, 0.15]], dtype=torch.float32))
            self.meta_logit_proj.bias.zero_()

        self.log_beta = nn.Parameter(torch.tensor(3.0, dtype=torch.float32))

    def compute_snap_gate(self, features: torch.Tensor) -> torch.Tensor:
        if self._legacy_v1_mode:
            return torch.ones(
                (features.shape[0], 1, features.shape[2], features.shape[3]),
                device=features.device,
                dtype=torch.float32,
            )
        raw_gate = torch.sigmoid(self.snap_gate_proj(features).float())
        dz = self.gate_deadzone
        if dz <= 0.0:
            return raw_gate
        return F.relu(raw_gate - dz) / (1.0 - dz)

    def forward(
        self,
        features: torch.Tensor,
        x_rgb: torch.Tensor,
        palette_tensor: torch.Tensor,
    ) -> torch.Tensor:
        pal_f = palette_tensor.float()
        if pal_f.shape[-1] >= 5:
            palette_rgb = pal_f[..., :3]
            palette_meta = pal_f[..., 3:5]
        else:
            palette_rgb = pal_f[..., :3]
            palette_meta = None

        palette_lab = rgb_to_oklab(palette_rgb)
        x_lab = rgb_to_oklab(x_rgb.float())

        key_in = torch.cat((palette_rgb, palette_lab), dim=-1).to(features.dtype)
        keys = self.key_mlp(key_in)
        if self._palette_version >= 2:
            if palette_meta is None:
                meta_in = torch.zeros(
                    (pal_f.shape[0], pal_f.shape[1], 2),
                    device=features.device,
                    dtype=features.dtype,
                )
            else:
                meta_in = palette_meta.to(features.dtype)
            keys = keys + self.meta_key_proj(meta_in)
            prior_bias = self.meta_logit_proj(meta_in).float().unsqueeze(-1)
        else:
            prior_bias = None

        queries = self.query_proj(features)
        b_size, dim, h, w = queries.shape
        k_size = keys.shape[1]
        q_flat = queries.float().reshape(b_size, dim, h * w)
        sim = torch.matmul(keys.float(), q_flat).reshape(b_size, k_size, h, w) * self.scale

        diff = x_lab.unsqueeze(1) - palette_lab.unsqueeze(-1).unsqueeze(-1)
        dist = torch.sqrt((diff * diff).sum(dim=2) + 1e-8)

        if self.training:
            beta = F.softplus(self.log_beta.float())
        else:
            beta = float(F.softplus(self.log_beta.detach().float()).item())
        if self._legacy_v1_mode:
            tau = 0.05 + 0.95 * torch.sigmoid(self.temp_proj(features).float())
            cap = 0.25
        else:
            tau = 0.02 + 0.48 * torch.sigmoid(self.temp_proj(features).float())
            cap = self.residual_cap

        raw_score = sim - beta * dist
        if prior_bias is not None:
            raw_score = raw_score + prior_bias
        logits = raw_score / tau
        probs = torch.softmax(logits, dim=1)

        probs_flat = probs.reshape(b_size, k_size, h * w)
        pal_t = palette_rgb.transpose(1, 2)
        snapped = torch.matmul(pal_t, probs_flat).reshape(b_size, 3, h, w)
        delta = cap * torch.tanh(self.res_proj(features).float())
        pal_target = snapped + delta
        if self._legacy_v1_mode:
            return pal_target.to(features.dtype)

        snap_gate = self.compute_snap_gate(features)
        out = x_rgb.float() + snap_gate * (pal_target - x_rgb.float())
        return out.to(features.dtype)


class PaletteRefinerCNN(nn.Module):
    """
    Stage 8 / 8.1 / 8.2 Pass-2 palette-aware pixel-art refiner (palette_refiner_cnn).

    Stage 8.2 (default `_palette_version = 2`, `palette_size = 64`) feeds `PalettePointerHead`
    exact-24-bit L_inf<=1 NMS peaks conditioned on full-canvas global histogram peaks
    (`[R, G, B, global_conf, local_conf]`), preventing dense 8-bit dRGB=3..4 ramp merging while
    retaining bit-exact `strict=True` backwards compatibility with Stage 8.0 and Stage 8.1 weights.
    """

    supports_polish_strength = True

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 128,
        out_channels: int = 3,
        num_blocks: int = 16,
        head_type: str = "rgb",
        palette_size: int = 64,
        pointer_dim: int = 32,
        residual_cap: float = 0.08,
        default_polish_strength: float = 1.0,
    ):
        super().__init__()
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {num_blocks!r}")
        if head_type != "rgb" or in_channels != 3 or out_channels != 3:
            raise ValueError("palette_refiner_cnn currently supports 3-channel RGB head_type='rgb'")

        self.in_channels = in_channels
        self.base_channels = base_channels
        self.out_channels = out_channels
        self.num_blocks = num_blocks
        self.head_type = head_type
        self.palette_size = palette_size
        self.default_polish_strength = float(default_polish_strength)
        self._legacy_v1_mode = False
        self._palette_version = 2

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.ModuleList([GatedResidualBlock(base_channels) for _ in range(num_blocks)])
        self.fuse = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.pointer_head = PalettePointerHead(
            in_channels=base_channels,
            pointer_dim=pointer_dim,
            residual_cap=residual_cap,
        )
        self._register_load_state_dict_pre_hook(self._upgrade_legacy_state_dict)

    @property
    def uses_global_canvas_palette(self) -> bool:
        return self._palette_version >= 2

    @property
    def palette_channels(self) -> int:
        return 5 if self._palette_version >= 2 else 3

    def _upgrade_legacy_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        del local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        query_key = f"{prefix}pointer_head.query_proj.weight"
        if query_key not in state_dict:
            return

        gate_w = f"{prefix}pointer_head.snap_gate_proj.weight"
        gate_b = f"{prefix}pointer_head.snap_gate_proj.bias"
        mk_w = f"{prefix}pointer_head.meta_key_proj.weight"
        mk_b = f"{prefix}pointer_head.meta_key_proj.bias"
        ml_w = f"{prefix}pointer_head.meta_logit_proj.weight"
        ml_b = f"{prefix}pointer_head.meta_logit_proj.bias"

        has_gate = gate_w in state_dict
        has_meta = mk_w in state_dict

        if not has_gate:
            # Stage 8.0 legacy v0 checkpoint (K=32, 5-bit, no snap_gate, no meta).
            self._legacy_v1_mode = True
            self._palette_version = 0
            self.palette_size = 32
            self.pointer_head._legacy_v1_mode = True
            self.pointer_head._palette_version = 0
            state_dict[gate_w] = torch.zeros_like(self.pointer_head.snap_gate_proj.weight)
            state_dict[gate_b] = torch.full_like(self.pointer_head.snap_gate_proj.bias, 20.0)
            state_dict[mk_w] = torch.zeros_like(self.pointer_head.meta_key_proj.weight)
            state_dict[mk_b] = torch.zeros_like(self.pointer_head.meta_key_proj.bias)
            state_dict[ml_w] = torch.zeros_like(self.pointer_head.meta_logit_proj.weight)
            state_dict[ml_b] = torch.zeros_like(self.pointer_head.meta_logit_proj.bias)
        elif not has_meta:
            # Stage 8.1 v1 checkpoint (K=48, 6-bit, snap_gate, no meta).
            self._legacy_v1_mode = False
            self._palette_version = 1
            self.palette_size = 48
            self.pointer_head._legacy_v1_mode = False
            self.pointer_head._palette_version = 1
            state_dict[mk_w] = torch.zeros_like(self.pointer_head.meta_key_proj.weight)
            state_dict[mk_b] = torch.zeros_like(self.pointer_head.meta_key_proj.bias)
            state_dict[ml_w] = torch.zeros_like(self.pointer_head.meta_logit_proj.weight)
            state_dict[ml_b] = torch.zeros_like(self.pointer_head.meta_logit_proj.bias)
        else:
            # Stage 8.2 v2 checkpoint (K=64, exact-24-bit NMS + Global Canvas Peaks + meta).
            self._legacy_v1_mode = False
            self._palette_version = 2
            if self.palette_size < 64:
                self.palette_size = 64
            self.pointer_head._legacy_v1_mode = False
            self.pointer_head._palette_version = 2

    def _resolve_strength(
        self, polish_strength: float | torch.Tensor | None, x: torch.Tensor
    ) -> torch.Tensor:
        if polish_strength is None:
            polish_strength = self.default_polish_strength
        if isinstance(polish_strength, torch.Tensor):
            s = polish_strength.to(device=x.device, dtype=x.dtype)
            while s.ndim < 4:
                s = s.unsqueeze(-1)
            return s.clamp(0.0, 1.0)
        return torch.tensor(float(polish_strength), device=x.device, dtype=x.dtype).clamp(0.0, 1.0)

    def forward(
        self,
        x: torch.Tensor,
        polish_strength: float | torch.Tensor | None = None,
        palette: torch.Tensor | None = None,
        global_palette: GlobalCanvasPalette | list[GlobalCanvasPalette | None] | None = None,
    ) -> torch.Tensor:
        s = self._resolve_strength(polish_strength, x)
        if palette is None:
            if self._palette_version == 0:
                cand_palette = extract_candidate_palette(x, palette_size=32, fine_buckets=False)
            elif self._palette_version == 1:
                cand_palette = extract_candidate_palette(x, palette_size=48, fine_buckets=True)
            else:
                cand_palette = extract_stage82_candidate_palette(
                    x, palette_size=self.palette_size, global_palette=global_palette
                )
        else:
            cand_palette = palette.to(device=x.device, dtype=torch.float32).clamp(0.0, 1.0)
            if cand_palette.ndim == 2:
                cand_palette = cand_palette.unsqueeze(0).expand(x.shape[0], -1, -1)

        feat = self.stem(x)
        for block in self.blocks:
            feat = block(feat)
        feat = self.fuse(feat)

        refined = self.pointer_head(feat, x, cand_palette)
        out = x + s * (refined - x)
        if not self.training and not self._legacy_v1_mode:
            out = out.clamp(0.0, 1.0)
        return out
