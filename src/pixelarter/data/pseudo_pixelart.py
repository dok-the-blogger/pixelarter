"""Discrete craft defect synthesis (`pseudo_pixelart_v1` and `pseudo_pixelart_v2`)."""

from __future__ import annotations

import math
import random
from collections import deque
from collections.abc import Callable

import numpy as np
from PIL import Image

_NEIGHBOR4: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _pack_rgb(arr: np.ndarray) -> np.ndarray:
    return (
        arr[:, :, 0].astype(np.int32)
        | (arr[:, :, 1].astype(np.int32) << 8)
        | (arr[:, :, 2].astype(np.int32) << 16)
    )


def _same_8_neighbor_counts(packed: np.ndarray) -> np.ndarray:
    """Count how many 8-connected neighbors share the exact same color as each pixel."""
    h, w = packed.shape
    padded = np.pad(packed, 1, mode="edge")
    counts = np.zeros((h, w), dtype=np.int8)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            counts += (padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w] == packed).astype(np.int8)
    return counts


def _scaled_seed_budget(h: int, w: int, low_per_tile: float, high_per_tile: float) -> int:
    """Scale local defect count with patch/subwindow area so 16x16 targets see consistent density."""
    tiles = max(1.0, (h * w) / (28.0 * 28.0))
    lo = max(1, int(round(low_per_tile * tiles)))
    hi = max(lo, int(round(high_per_tile * tiles)))
    return random.randint(lo, hi)


def _grow_one_encroach_cluster(
    out: np.ndarray,
    packed: np.ndarray,
    same8: np.ndarray,
    sy: int,
    sx: int,
) -> None:
    h, w, _ = out.shape
    center_col = int(packed[sy, sx])
    neighbor_colors = [
        tuple(int(v) for v in out[sy + dy, sx + dx])
        for dy, dx in _NEIGHBOR4
        if int(packed[sy + dy, sx + dx]) != center_col
    ]
    if not neighbor_colors:
        return
    encroach_rgb = random.choice(neighbor_colors)
    encroach_packed = encroach_rgb[0] | (encroach_rgb[1] << 8) | (encroach_rgb[2] << 16)
    target_size = random.randint(2, 5)
    cluster = [(sy, sx)]
    frontier = [(sy, sx)]
    visited = {(sy, sx)}

    while frontier and len(cluster) < target_size:
        cy, cx = frontier.pop(random.randrange(len(frontier)))
        dirs = list(_NEIGHBOR4)
        random.shuffle(dirs)
        for dy, dx in dirs:
            ny, nx = cy + dy, cx + dx
            if (
                not (1 <= ny < h - 1 and 1 <= nx < w - 1)
                or (ny, nx) in visited
                or abs(ny - sy) + abs(nx - sx) > 2
            ):
                continue
            visited.add((ny, nx))
            if same8[ny, nx] >= 1 and int(packed[ny, nx]) != encroach_packed:
                cluster.append((ny, nx))
                frontier.append((ny, nx))
                if len(cluster) >= target_size:
                    break

    for cy, cx in cluster:
        out[cy, cx] = encroach_rgb
        packed[cy, cx] = encroach_packed


def apply_cluster_encroach(arr: np.ndarray) -> np.ndarray:
    """Grow 2..5px adjacent-color cluster nibbles into thin strokes or borders (never erasing 1px dots)."""
    h, w, _ = arr.shape
    if h < 4 or w < 4:
        return arr
    out = arr.copy()
    packed = _pack_rgb(out)
    same8 = _same_8_neighbor_counts(packed)

    diff4 = np.zeros((h, w), dtype=bool)
    for dy, dx in _NEIGHBOR4:
        shifted = np.roll(packed, shift=(-dy, -dx), axis=(0, 1))
        diff4 |= shifted != packed
    diff4[0, :] = diff4[-1, :] = diff4[:, 0] = diff4[:, -1] = False
    eligible = np.argwhere(diff4 & (same8 >= 1))
    if len(eligible) == 0:
        return out

    budget = min(len(eligible), _scaled_seed_budget(h, w, 0.8, 1.8))
    chosen = eligible[random.sample(range(len(eligible)), k=budget)]
    for sy_raw, sx_raw in chosen:
        _grow_one_encroach_cluster(out, packed, same8, int(sy_raw), int(sx_raw))
    return out


def _inject_l_doubles(
    out: np.ndarray,
    packed: np.ndarray,
    same8: np.ndarray,
    total_budget: int,
) -> None:
    tl, tr = packed[:-1, :-1], packed[:-1, 1:]
    bl, br = packed[1:, :-1], packed[1:, 1:]
    main_coords = np.argwhere((tl == br) & (tl != tr) & (tl != bl))
    anti_coords = np.argwhere((tr == bl) & (tr != tl) & (tr != br))

    candidates: list[tuple[int, int, int, int]] = []
    for y_raw, x_raw in main_coords:
        y, x = int(y_raw), int(x_raw)
        dst = (y, x + 1) if random.random() < 0.5 else (y + 1, x)
        candidates.append((*dst, y, x))
    for y_raw, x_raw in anti_coords:
        y, x = int(y_raw), int(x_raw)
        dst = (y, x) if random.random() < 0.5 else (y + 1, x + 1)
        candidates.append((*dst, y, x + 1))

    if not candidates:
        return
    count = min(len(candidates), max(1, (total_budget * 2) // 3))
    for dst_y, dst_x, src_y, src_x in random.sample(candidates, k=count):
        if same8[dst_y, dst_x] >= 1:
            out[dst_y, dst_x] = out[src_y, src_x]
            packed[dst_y, dst_x] = packed[src_y, src_x]


def _slip_axis_edges(
    out: np.ndarray,
    same8: np.ndarray,
    edges: np.ndarray,
    budget: int,
    dy: int,
    dx: int,
) -> None:
    if len(edges) == 0:
        return
    chosen = edges[random.sample(range(len(edges)), k=min(len(edges), budget))]
    for y_raw, x_raw in chosen:
        y, x = int(y_raw), int(x_raw)
        ny, nx = y + dy, x + dx
        if random.random() < 0.5 and same8[ny, nx] >= 1:
            out[ny, nx] = out[y, x]
        elif same8[y, x] >= 1:
            out[y, x] = out[ny, nx]


def apply_l_doubles_and_jaggies(arr: np.ndarray) -> np.ndarray:
    """Inject classic amateur/AI L-doubles at 1px diagonal corners and 1px staircase slips."""
    h, w, _ = arr.shape
    if h < 4 or w < 4:
        return arr
    out = arr.copy()
    packed = _pack_rgb(out)
    same8 = _same_8_neighbor_counts(packed)

    total_budget = _scaled_seed_budget(h, w, 1.0, 2.4)
    _inject_l_doubles(out, packed, same8, total_budget)
    jaggy_budget = max(1, total_budget // 2)
    _slip_axis_edges(out, same8, np.argwhere(packed[:-1, :] != packed[1:, :]), jaggy_budget, 1, 0)
    _slip_axis_edges(out, same8, np.argwhere(packed[:, :-1] != packed[:, 1:]), jaggy_budget, 0, 1)
    return out


def _choose_banding_color(
    c1: np.ndarray,
    c2: np.ndarray,
    unique_colors: np.ndarray,
) -> np.ndarray:
    alpha = random.uniform(0.32, 0.68)
    mid = np.clip(np.rint(alpha * c1 + (1.0 - alpha) * c2), 0, 255).astype(np.uint8)
    if len(unique_colors) >= 3 and random.random() < 0.35:
        c1_i, c2_i = c1.astype(np.int16), c2.astype(np.int16)
        mask = ~((unique_colors == c1_i).all(axis=1) | (unique_colors == c2_i).all(axis=1))
        others = unique_colors[mask]
        if len(others) > 0:
            dists = np.abs(others - mid.astype(np.int16)).sum(axis=1)
            best_idx = int(np.argmin(dists))
            if dists[best_idx] <= 180:
                return others[best_idx].astype(np.uint8)
    return mid


def apply_muddy_banding(arr: np.ndarray) -> np.ndarray:
    """Insert 1px muddy halftone AA or wrong-palette pillow-banding strips along crisp edges."""
    h, w, _ = arr.shape
    if h < 4 or w < 4:
        return arr
    out = arr.copy()
    packed = _pack_rgb(out)
    same8 = _same_8_neighbor_counts(packed)

    diff_h = np.abs(out[:-1, :, :].astype(np.int16) - out[1:, :, :].astype(np.int16)).sum(axis=2)
    diff_v = np.abs(out[:, :-1, :].astype(np.int16) - out[:, 1:, :].astype(np.int16)).sum(axis=2)
    h_seeds = np.argwhere(diff_h >= 36)
    v_seeds = np.argwhere(diff_v >= 36)
    if len(h_seeds) == 0 and len(v_seeds) == 0:
        return out

    unique_colors = np.unique(out.reshape(-1, 3), axis=0).astype(np.int16)
    budget = _scaled_seed_budget(h, w, 0.7, 1.6)

    for _ in range(budget):
        use_horiz = len(h_seeds) > 0 and (len(v_seeds) == 0 or random.random() < 0.5)
        run_len = random.randint(2, 6)
        side = 0 if random.random() < 0.5 else 1
        if use_horiz:
            sy, sx = (int(v) for v in h_seeds[random.randrange(len(h_seeds))])
            c1, c2 = out[sy, sx].astype(np.float32), out[sy + 1, sx].astype(np.float32)
            coords = [
                (sy + side, nx)
                for nx in range(sx, min(w, sx + run_len))
                if diff_h[sy, nx] >= 24 and same8[sy + side, nx] >= 1
            ]
        else:
            sy, sx = (int(v) for v in v_seeds[random.randrange(len(v_seeds))])
            c1, c2 = out[sy, sx].astype(np.float32), out[sy, sx + 1].astype(np.float32)
            coords = [
                (ny, sx + side)
                for ny in range(sy, min(h, sy + run_len))
                if diff_v[ny, sx] >= 24 and same8[ny, sx + side] >= 1
            ]
        if not coords:
            continue
        mid = _choose_banding_color(c1, c2, unique_colors)
        for cy, cx in coords:
            out[cy, cx] = mid
    return out


def _clump_checker_dither(out: np.ndarray, packed: np.ndarray, budget: int) -> int:
    h, w, _ = out.shape
    tl, tr = packed[:-1, :-1], packed[:-1, 1:]
    bl, br = packed[1:, :-1], packed[1:, 1:]
    checker = np.argwhere((tl == br) & (tr == bl) & (tl != tr))
    if len(checker) == 0:
        return 0
    c_count = min(len(checker), max(1, (budget + 1) // 2))
    for y_raw, x_raw in checker[random.sample(range(len(checker)), k=c_count)]:
        y, x = int(y_raw), int(x_raw)
        dominant = out[y, x].copy() if random.random() < 0.5 else out[y, x + 1].copy()
        ph, pw = min(h - y, random.randint(2, 3)), min(w - x, random.randint(2, 3))
        for dy in range(ph):
            for dx in range(pw):
                if random.random() < 0.75:
                    out[y + dy, x + dx] = dominant
    return c_count


def apply_broken_dither_and_chatter(arr: np.ndarray) -> np.ndarray:
    """Clump structured 2x2 dithering or scatter 1..3 palette chatter cells near cluster edges."""
    h, w, _ = arr.shape
    if h < 4 or w < 4:
        return arr
    out = arr.copy()
    packed = _pack_rgb(out)
    same8 = _same_8_neighbor_counts(packed)

    budget = _scaled_seed_budget(h, w, 0.7, 1.6)
    used = _clump_checker_dither(out, packed, budget)
    rem = max(0, budget - used)
    if rem <= 0:
        return out

    edge_mask = (packed[:-1, :-1] != packed[1:, :-1]) | (packed[:-1, :-1] != packed[:-1, 1:])
    edges = np.argwhere(edge_mask)
    if len(edges) == 0:
        return out
    for y_raw, x_raw in edges[random.sample(range(len(edges)), k=min(len(edges), rem * 2))]:
        ey, ex = int(y_raw), int(x_raw)
        src_rgb = out[ey, ex].copy()
        src_pack = int(packed[ey, ex])
        ty, tx = ey + random.randint(-2, 2), ex + random.randint(-2, 2)
        if 0 <= ty < h and 0 <= tx < w and int(packed[ty, tx]) != src_pack and same8[ty, tx] >= 3:
            out[ty, tx] = src_rgb
    return out


def _pick_neartone_or_subtle_rgb(
    base_rgb: np.ndarray,
    unique_colors: np.ndarray,
    *,
    max_l1: int = 38,
) -> np.ndarray:
    """Pick an existing ultra-close palette slot (1 <= L1 <= max_l1) or subtle +-2..7 RGB step."""
    base_i = base_rgb.astype(np.int16)
    if len(unique_colors) >= 2:
        dists = np.abs(unique_colors - base_i).sum(axis=1)
        near_mask = (dists >= 1) & (dists <= max_l1)
        if np.any(near_mask):
            candidates = unique_colors[near_mask]
            chosen = candidates[random.randrange(len(candidates))]
            return chosen.astype(np.uint8)
    delta = np.array(
        [random.choice((-1, 1)) * random.randint(2, 6) for _ in range(3)], dtype=np.int16
    )
    jittered = np.clip(base_i + delta, 0, 255).astype(np.uint8)
    if np.array_equal(jittered, base_rgb):
        jittered[0] = np.uint8(254 if base_rgb[0] == 255 else base_rgb[0] + 1)
    return jittered


def _slump_attractor_contour(
    arr: np.ndarray,
    out: np.ndarray,
    orig_packed: np.ndarray,
    orig_same8: np.ndarray,
    locked_1px: np.ndarray,
    ell_d2: np.ndarray,
    proj_u: np.ndarray,
    y0: int,
    x0: int,
    step_y: int,
    step_x: int,
) -> None:
    h, w, _ = arr.shape
    for ly_raw, lx_raw in np.argwhere((ell_d2 <= 1.0) & (proj_u >= -0.35)):
        cy, cx = y0 + int(ly_raw), x0 + int(lx_raw)
        if locked_1px[cy, cx] or orig_same8[cy, cx] < 1:
            continue
        d2_val = float(ell_d2[ly_raw, lx_raw])
        mul = 2 if (d2_val < 0.28 and random.random() < 0.45) else 1
        sy = min(h - 1, max(0, cy + step_y * mul))
        sx = min(w - 1, max(0, cx + step_x * mul))
        if (
            locked_1px[sy, sx]
            or orig_same8[sy, sx] < 2
            or orig_packed[sy, sx] == orig_packed[cy, cx]
        ):
            continue
        if random.random() < 0.86 * (1.0 - 0.62 * d2_val):
            out[cy, cx] = arr[sy, sx]


def _scatter_leeward_wake(
    arr: np.ndarray,
    out: np.ndarray,
    orig_same8: np.ndarray,
    locked_1px: np.ndarray,
    unique_colors: np.ndarray,
    wake_pts: np.ndarray,
    y0: int,
    x0: int,
    step_y: int,
    step_x: int,
) -> None:
    if len(wake_pts) == 0:
        return
    h, w, _ = arr.shape
    wake_budget = min(len(wake_pts), random.randint(3, 11))
    for ly_raw, lx_raw in wake_pts[random.sample(range(len(wake_pts)), k=wake_budget)]:
        cy, cx = y0 + int(ly_raw), x0 + int(lx_raw)
        if random.random() < 0.78:
            out[cy, cx] = _pick_neartone_or_subtle_rgb(out[cy, cx], unique_colors, max_l1=40)
            continue
        mul = random.randint(1, 2)
        sy = min(h - 1, max(0, cy + step_y * mul))
        sx = min(w - 1, max(0, cx + step_x * mul))
        if not locked_1px[sy, sx] and orig_same8[sy, sx] >= 2:
            out[cy, cx] = arr[sy, sx]


def _apply_one_contour_attractor(
    arr: np.ndarray,
    out: np.ndarray,
    orig_packed: np.ndarray,
    orig_same8: np.ndarray,
    locked_1px: np.ndarray,
    unique_colors: np.ndarray,
    ay: int,
    ax: int,
) -> None:
    h, w, _ = arr.shape
    theta = random.uniform(0.0, 2.0 * math.pi)
    uy, ux = math.sin(theta), math.cos(theta)
    r_along = random.uniform(4.5, 10.0)
    r_lee = random.uniform(2.4, 5.2)

    pad_r = int(math.ceil(max(r_along, r_lee + 2.0))) + 1
    y0, y1 = max(1, ay - pad_r), min(h - 1, ay + pad_r + 1)
    x0, x1 = max(1, ax - pad_r), min(w - 1, ax + pad_r + 1)
    if y0 >= y1 or x0 >= x1:
        return

    yy, xx = np.mgrid[y0:y1, x0:x1]
    dy_f, dx_f = (yy - ay).astype(np.float32), (xx - ax).astype(np.float32)
    proj_u = dy_f * uy + dx_f * ux
    proj_t = -dy_f * ux + dx_f * uy
    r_side = np.where(proj_u >= 0.0, r_lee, 1.15)
    ell_d2 = (proj_t / r_along) ** 2 + (proj_u / r_side) ** 2

    step_y, step_x = int(round(-uy)), int(round(-ux))
    if step_y == 0 and step_x == 0:
        step_x = -1 if ux >= 0 else 1

    _slump_attractor_contour(
        arr, out, orig_packed, orig_same8, locked_1px, ell_d2, proj_u, y0, x0, step_y, step_x
    )
    wake_mask = (
        (proj_u >= 0.35)
        & (proj_u <= r_lee + 1.8)
        & (np.abs(proj_t) <= r_along * 0.95)
        & (~locked_1px[y0:y1, x0:x1])
        & (orig_same8[y0:y1, x0:x1] >= 2)
    )
    _scatter_leeward_wake(
        arr,
        out,
        orig_same8,
        locked_1px,
        unique_colors,
        np.argwhere(wake_mask),
        y0,
        x0,
        step_y,
        step_x,
    )


def apply_anisotropic_contour_attractor(arr: np.ndarray) -> np.ndarray:
    """Warp a 5..11px contour arc asymmetrically toward an attractor with leeward wake chatter."""
    h, w, _ = arr.shape
    if h < 6 or w < 6:
        return arr.copy()
    out = arr.copy()
    orig_packed = _pack_rgb(arr)
    orig_same8 = _same_8_neighbor_counts(orig_packed)
    locked_1px = orig_same8 == 0

    diff4 = np.zeros((h, w), dtype=bool)
    for dy, dx in _NEIGHBOR4:
        shifted = np.roll(orig_packed, shift=(-dy, -dx), axis=(0, 1))
        diff4 |= shifted != orig_packed
    diff4[:2, :] = diff4[-2:, :] = diff4[:, :2] = diff4[:, -2:] = False
    seeds = np.argwhere(diff4 & (orig_same8 >= 2) & (~locked_1px))
    if len(seeds) == 0:
        return out

    unique_colors = np.unique(arr.reshape(-1, 3), axis=0).astype(np.int16)
    count = min(len(seeds), min(3, _scaled_seed_budget(h, w, 0.55, 1.25)))
    for ay_raw, ax_raw in seeds[random.sample(range(len(seeds)), k=count)]:
        _apply_one_contour_attractor(
            arr,
            out,
            orig_packed,
            orig_same8,
            locked_1px,
            unique_colors,
            int(ay_raw),
            int(ax_raw),
        )
    out[locked_1px] = arr[locked_1px]
    return out


def apply_flat_fill_neartone_dust(arr: np.ndarray) -> np.ndarray:
    """Inject asymmetric near-tone palette-slot speckles (Delta RGB <= 36) inside flat fills."""
    h, w, _ = arr.shape
    if h < 4 or w < 4:
        return arr.copy()
    out = arr.copy()
    orig_packed = _pack_rgb(arr)
    orig_same8 = _same_8_neighbor_counts(orig_packed)
    locked_1px = orig_same8 == 0

    flat_coords = np.argwhere((orig_same8 >= 5) & (~locked_1px))
    if len(flat_coords) == 0:
        return out

    unique_colors = np.unique(arr.reshape(-1, 3), axis=0).astype(np.int16)
    attractor_count = min(len(flat_coords), min(2, _scaled_seed_budget(h, w, 0.5, 1.15)))
    for ay_raw, ax_raw in flat_coords[random.sample(range(len(flat_coords)), k=attractor_count)]:
        ay, ax = int(ay_raw), int(ax_raw)
        theta = random.uniform(0.0, 2.0 * math.pi)
        uy, ux = math.sin(theta), math.cos(theta)
        dust_color = _pick_neartone_or_subtle_rgb(arr[ay, ax], unique_colors, max_l1=36)
        base_pack = int(orig_packed[ay, ax])

        for _ in range(random.randint(4, 12)):
            along = random.gauss(1.8, 2.4)
            across = random.gauss(0.0, 1.6)
            cy = int(round(ay + along * uy - across * ux))
            cx = int(round(ax + along * ux + across * uy))
            if (
                0 <= cy < h
                and 0 <= cx < w
                and not locked_1px[cy, cx]
                and orig_same8[cy, cx] >= 5
                and int(orig_packed[cy, cx]) == base_pack
            ):
                out[cy, cx] = dust_color

    sparse_k = min(len(flat_coords), random.randint(1, 4))
    for sy_raw, sx_raw in flat_coords[random.sample(range(len(flat_coords)), k=sparse_k)]:
        sy, sx = int(sy_raw), int(sx_raw)
        out[sy, sx] = _pick_neartone_or_subtle_rgb(arr[sy, sx], unique_colors, max_l1=32)

    out[locked_1px] = arr[locked_1px]
    return out


_OPERATORS: tuple[tuple[float, Callable[[np.ndarray], np.ndarray]], ...] = (
    (0.31, apply_cluster_encroach),
    (0.28, apply_l_doubles_and_jaggies),
    (0.23, apply_muddy_banding),
    (0.18, apply_broken_dither_and_chatter),
)

_OPERATORS_V2: tuple[tuple[float, Callable[[np.ndarray], np.ndarray]], ...] = (
    (0.28, apply_anisotropic_contour_attractor),
    (0.22, apply_flat_fill_neartone_dust),
    (0.16, apply_cluster_encroach),
    (0.14, apply_l_doubles_and_jaggies),
    (0.11, apply_muddy_banding),
    (0.09, apply_broken_dither_and_chatter),
)


def _pick_from_table(
    table: tuple[tuple[float, Callable[[np.ndarray], np.ndarray]], ...],
    exclude_idx: int | None = None,
) -> tuple[int, Callable[[np.ndarray], np.ndarray]]:
    choices = [(idx, weight, fn) for idx, (weight, fn) in enumerate(table) if idx != exclude_idx]
    total = sum(w for _, w, _ in choices)
    draw = random.random() * total
    acc = 0.0
    for idx, w, fn in choices:
        acc += w
        if draw <= acc:
            return idx, fn
    idx, _, fn = choices[-1]
    return idx, fn


def _pick_operator(
    exclude_idx: int | None = None,
) -> tuple[int, Callable[[np.ndarray], np.ndarray]]:
    return _pick_from_table(_OPERATORS, exclude_idx=exclude_idx)


def apply_pseudo_pixelart_defects(img: Image.Image) -> Image.Image:
    """Synthesize discrete sharp Stage 6 pseudo-pixel-art craft flaws on a clean RGB work."""
    arr = np.asarray(img.convert("RGB"))
    idx1, fn1 = _pick_operator()
    corrupted = fn1(arr)
    if random.random() < 0.42:
        _, fn2 = _pick_operator(exclude_idx=idx1)
        corrupted = fn2(corrupted)
    return Image.fromarray(corrupted, mode="RGB")


def apply_pseudo_pixelart_v2_defects(img: Image.Image) -> Image.Image:
    """Synthesize Stage 7 anisotropic contour attractors, near-tone dust, and craft flaws."""
    arr = np.asarray(img.convert("RGB"))
    locked_1px = _same_8_neighbor_counts(_pack_rgb(arr)) == 0
    idx1, fn1 = _pick_from_table(_OPERATORS_V2)
    corrupted = fn1(arr)
    if random.random() < 0.48:
        _, fn2 = _pick_from_table(_OPERATORS_V2, exclude_idx=idx1)
        corrupted = fn2(corrupted)
    if not corrupted.flags.writeable:
        corrupted = corrupted.copy()
    corrupted[locked_1px] = arr[locked_1px]
    return Image.fromarray(corrupted, mode="RGB")


def detect_dither_zones(packed: np.ndarray) -> np.ndarray:
    """Detect authentic 2x2 structural dithering zones (checkerboard / Bayer / 2D alternating).

    Excludes isolated 1px dots, 1px horizontal/vertical strokes, and 1px diagonal contour lines
    by requiring pixels to belong to an alternating 2x2 cell (`tl == br` & `tr == bl` & `tl != tr`)
    and be connected to a core pixel with matching neighbors on both diagonal axes.
    """
    h, w = packed.shape
    if h < 3 or w < 3:
        return np.zeros((h, w), dtype=bool)

    tl = packed[:-1, :-1]
    tr = packed[:-1, 1:]
    bl = packed[1:, :-1]
    br = packed[1:, 1:]
    alt_cell = (tl == br) & (tr == bl) & (tl != tr)
    if not np.any(alt_cell):
        return np.zeros((h, w), dtype=bool)

    in_alt = np.zeros((h, w), dtype=bool)
    in_alt[:-1, :-1] |= alt_cell
    in_alt[:-1, 1:] |= alt_cell
    in_alt[1:, :-1] |= alt_cell
    in_alt[1:, 1:] |= alt_cell

    pad = np.pad(packed, 1, mode="edge")
    ul = pad[:-2, :-2]
    ur = pad[:-2, 2:]
    dl = pad[2:, :-2]
    dr = pad[2:, 2:]
    up = pad[:-2, 1:-1]
    dn = pad[2:, 1:-1]
    lt = pad[1:-1, :-2]
    rt = pad[1:-1, 2:]
    card_diff = (
        (up != packed).astype(np.int8)
        + (dn != packed).astype(np.int8)
        + (lt != packed).astype(np.int8)
        + (rt != packed).astype(np.int8)
    )
    both_diag = ((ul == packed) | (dr == packed)) & ((ur == packed) | (dl == packed))
    core = in_alt & both_diag & (card_diff >= 3)
    if not np.any(core):
        return np.zeros((h, w), dtype=bool)

    # 1-step 4-neighbor dilation restricted to alternating 2x2 cells captures patch corners/edges
    c_pad = np.pad(core, 1, mode="constant", constant_values=False)
    dilated = core | c_pad[:-2, 1:-1] | c_pad[2:, 1:-1] | c_pad[1:-1, :-2] | c_pad[1:-1, 2:]
    return in_alt & dilated


def apply_dither_to_gradient_mush(
    arr: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Replace authentic 2x2 dithering zones with smoothed/quantized gradient mush.

    Teaches the restoration model to reconstruct true artistic dithering from AI/quasi-art
    muddy intermediate gradients while strictly preserving isolated 1px accents.
    """
    h, w, _ = arr.shape
    if h < 4 or w < 4:
        return arr.copy()

    orig_packed = _pack_rgb(arr)
    orig_same8 = _same_8_neighbor_counts(orig_packed)
    locked_1px = orig_same8 == 0
    dither_mask = detect_dither_zones(orig_packed) & (~locked_1px)

    if int(dither_mask.sum()) < 4:
        if rng is None:
            return apply_broken_dither_and_chatter(arr)
        # Deterministic fallback when seeded rng is provided (e.g. benchmark synthesis)
        out = arr.copy()
        edge = (orig_same8 >= 1) & (orig_same8 <= 5) & (~locked_1px)
        coords = np.argwhere(edge)
        if len(coords) > 0:
            p = np.pad(arr.astype(np.float32), ((1, 1), (1, 1), (0, 0)), mode="edge")
            avg = 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
            sel = edge & (rng.random((h, w)) < 0.35)
            blended = 0.40 * arr.astype(np.float32) + 0.60 * avg
            out[sel] = np.clip(np.rint(blended[sel]), 0, 255).astype(np.uint8)
        out[locked_1px] = arr[locked_1px]
        return out

    arr_f = arr.astype(np.float32)
    pad = np.pad(arr_f, ((1, 1), (1, 1), (0, 0)), mode="edge")
    # 3x3 Gaussian-like kernel collapses 2x2 checkerboard into muddy intermediate tone
    smooth = (
        4.0 * arr_f
        + 2.0 * (pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:])
        + 1.0 * (pad[:-2, :-2] + pad[:-2, 2:] + pad[2:, :-2] + pad[2:, 2:])
    ) / 16.0

    # Optional second pass or coarse quantization for stronger gradient banding
    r_val = float(rng.random()) if rng is not None else random.random()
    if r_val < 0.45:
        pad2 = np.pad(smooth, ((1, 1), (1, 1), (0, 0)), mode="edge")
        smooth = (
            2.0 * smooth + pad2[:-2, 1:-1] + pad2[2:, 1:-1] + pad2[1:-1, :-2] + pad2[1:-1, 2:]
        ) / 6.0

    r_quant = float(rng.random()) if rng is not None else random.random()
    if r_quant < 0.55:
        step = float(int(rng.integers(10, 22)) if rng is not None else random.randint(10, 22))
        smooth = np.rint(smooth / step) * step

    alpha = float(rng.uniform(0.70, 1.0)) if rng is not None else random.uniform(0.70, 1.0)
    mush = np.clip(np.rint((1.0 - alpha) * arr_f + alpha * smooth), 0, 255).astype(np.uint8)

    out = arr.copy()
    out[dither_mask] = mush[dither_mask]
    out[locked_1px] = arr[locked_1px]
    return out


def apply_systemic_contour_defects(
    arr: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize denser systemic quasi-pixel-art contour flaws: L-doubles, jaggies, pillow-banding.

    Strictly preserves isolated 1px accents (`orig_same8 == 0`).
    """
    h, w, _ = arr.shape
    if h < 4 or w < 4:
        return arr.copy()

    out = arr.copy()
    orig_packed = _pack_rgb(arr)
    orig_same8 = _same_8_neighbor_counts(orig_packed)
    locked_1px = orig_same8 == 0
    dither_mask = detect_dither_zones(orig_packed)

    # The training loop seeds and checkpoints Python's RNG. Derive all contour
    # draws from that stream, including with num_workers=0. Lab passes its own RNG.
    if rng is None:
        rng = np.random.default_rng(random.getrandbits(64))

    pad = np.pad(arr, ((1, 1), (1, 1), (0, 0)), mode="edge")
    up, dn, lt, rt = pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]
    p_pad = np.pad(orig_packed, 1, mode="edge")
    pu, pd, pl, pr = p_pad[:-2, 1:-1], p_pad[2:, 1:-1], p_pad[1:-1, :-2], p_pad[1:-1, 2:]

    # 1. Systemic 2px L-corner doubles along diagonal contours (excluding dither & 1px dots)
    l_prob = float(rng.uniform(0.28, 0.52))
    for pa, pb, col_a in ((pu, pl, up), (pu, pr, up), (pd, pl, dn), (pd, pr, dn)):
        cand = (pa == pb) & (orig_packed != pa) & (~locked_1px) & (~dither_mask)
        if np.any(cand):
            r_grid = rng.random((h, w))
            hit = cand & (r_grid < l_prob)
            out[hit] = col_a[hit]

    # 2. Muddy 1px intermediate pillow-banding halo along remaining high-contrast edges
    edge = (
        ((pu != orig_packed) | (pd != orig_packed) | (pl != orig_packed) | (pr != orig_packed))
        & (~locked_1px)
        & (~dither_mask)
    )
    if np.any(edge):
        nbr_avg = 0.25 * (
            up.astype(np.float32)
            + dn.astype(np.float32)
            + lt.astype(np.float32)
            + rt.astype(np.float32)
        )
        band_prob = float(rng.uniform(0.25, 0.45))
        band_alpha = float(rng.uniform(0.35, 0.62))
        r_band = rng.random((h, w))
        hit_band = edge & (r_band < band_prob)
        if np.any(hit_band):
            blended = (1.0 - band_alpha) * out[hit_band].astype(np.float32) + band_alpha * nbr_avg[
                hit_band
            ]
            out[hit_band] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)

    out[locked_1px] = arr[locked_1px]
    return out


_OPERATORS_V3: tuple[tuple[float, Callable[[np.ndarray], np.ndarray]], ...] = (
    (0.24, apply_dither_to_gradient_mush),
    (0.24, apply_systemic_contour_defects),
    (0.18, apply_anisotropic_contour_attractor),
    (0.12, apply_l_doubles_and_jaggies),
    (0.10, apply_flat_fill_neartone_dust),
    (0.07, apply_muddy_banding),
    (0.05, apply_cluster_encroach),
)


def apply_pseudo_pixelart_v3_defects(img: Image.Image) -> Image.Image:
    """Synthesize Stage 8.4 quasi-pixel-art craft defects: dither mush, systemic contours, and dust."""
    arr = np.asarray(img.convert("RGB"))
    locked_1px = _same_8_neighbor_counts(_pack_rgb(arr)) == 0
    idx1, fn1 = _pick_from_table(_OPERATORS_V3)
    corrupted = fn1(arr)
    if random.random() < 0.58:
        _, fn2 = _pick_from_table(_OPERATORS_V3, exclude_idx=idx1)
        corrupted = fn2(corrupted)
    if not corrupted.flags.writeable:
        corrupted = corrupted.copy()
    corrupted[locked_1px] = arr[locked_1px]
    return Image.fromarray(corrupted, mode="RGB")


def _snap_bleed_to_palette(
    blended: np.ndarray,
    fg_rgb: np.ndarray,
    unique_colors: np.ndarray,
) -> np.ndarray:
    """Optionally snap a background-bleed tint to an existing intermediate palette color."""
    if len(unique_colors) < 4:
        return blended
    fg_i = fg_rgb.astype(np.int16)
    bl_i = blended.astype(np.int16)
    not_fg = ~np.all(unique_colors == fg_i, axis=1)
    others = unique_colors[not_fg]
    if len(others) == 0:
        return blended
    dists = np.abs(others - bl_i).sum(axis=1)
    best_idx = int(np.argmin(dists))
    if int(dists[best_idx]) <= 90:
        return others[best_idx].astype(np.uint8)
    return blended


def _bleed_region_priority(orig_packed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-pixel (border_contact_count, color_area) to separate exterior bg from fg."""
    uniq, inv, counts = np.unique(orig_packed.ravel(), return_inverse=True, return_counts=True)
    area_map = counts[inv].reshape(orig_packed.shape)
    border = np.concatenate(
        [orig_packed[0, :], orig_packed[-1, :], orig_packed[1:-1, 0], orig_packed[1:-1, -1]]
    )
    border_counts = np.bincount(np.searchsorted(uniq, border), minlength=len(uniq))
    border_map = border_counts[inv].reshape(orig_packed.shape)
    return border_map, area_map


def _collect_bleed_boundary_pairs(
    arr: np.ndarray,
    orig_packed: np.ndarray,
    orig_same8: np.ndarray,
    eligible_fg: np.ndarray,
) -> np.ndarray | None:
    h, w, _ = arr.shape
    arr_i16 = arr.astype(np.int16)
    border_map, area_map = _bleed_region_priority(orig_packed)
    pair_lists: list[np.ndarray] = []
    for dy, dx in _NEIGHBOR4:
        y0_f, y1_f = max(0, -dy), h - max(0, dy)
        x0_f, x1_f = max(0, -dx), w - max(0, dx)
        y0_b, y1_b = y0_f + dy, y1_f + dy
        x0_b, x1_b = x0_f + dx, x1_f + dx
        l1 = np.abs(arr_i16[y0_f:y1_f, x0_f:x1_f] - arr_i16[y0_b:y1_b, x0_b:x1_b]).sum(axis=2)
        bf = border_map[y0_f:y1_f, x0_f:x1_f]
        bb = border_map[y0_b:y1_b, x0_b:x1_b]
        af = area_map[y0_f:y1_f, x0_f:x1_f]
        ab = area_map[y0_b:y1_b, x0_b:x1_b]
        sf = orig_same8[y0_f:y1_f, x0_f:x1_f]
        sb = orig_same8[y0_b:y1_b, x0_b:x1_b]
        bg_dominates = (bb > bf) | ((bb == bf) & ((ab > af) | ((ab == af) & (sb > sf))))
        hit = (
            eligible_fg[y0_f:y1_f, x0_f:x1_f]
            & (sb >= 4)
            & bg_dominates
            & (orig_packed[y0_f:y1_f, x0_f:x1_f] != orig_packed[y0_b:y1_b, x0_b:x1_b])
            & (l1 >= 56)
        )
        if np.any(hit):
            fy, fx = np.nonzero(hit)
            fy, fx = fy + y0_f, fx + x0_f
            pair_lists.append(np.stack([fy, fx, fy + dy, fx + dx], axis=1))
    return np.concatenate(pair_lists, axis=0) if pair_lists else None


def _grow_bleed_rim(
    seed_pt: tuple[int, int],
    bg_pack: int,
    bg_by_fg: dict[tuple[int, int], set[int]],
    seg_len: int,
    h: int,
    w: int,
    rng: np.random.Generator,
) -> list[tuple[int, int]]:
    rim = [seed_pt]
    visited = {seed_pt}
    frontier = [seed_pt]
    while frontier and len(rim) < seg_len:
        cy, cx = frontier.pop(int(rng.integers(len(frontier))))
        for ny in range(max(0, cy - 1), min(h, cy + 2)):
            for nx in range(max(0, cx - 1), min(w, cx + 2)):
                pt = (ny, nx)
                if pt not in visited and bg_pack in bg_by_fg.get(pt, ()):
                    visited.add(pt)
                    rim.append(pt)
                    frontier.append(pt)
                    if len(rim) >= seg_len:
                        return rim
    return rim


def _bleed_depth2_neighbors(
    arr: np.ndarray,
    out: np.ndarray,
    orig_packed: np.ndarray,
    orig_same8: np.ndarray,
    eligible_inner: np.ndarray,
    rim_set: set[tuple[int, int]],
    ry: int,
    rx: int,
    bg_rgb: np.ndarray,
    alpha2: float,
) -> None:
    h, w, _ = arr.shape
    fg_pack = int(orig_packed[ry, rx])
    for dy, dx in _NEIGHBOR4:
        iy, ix = ry + dy, rx + dx
        if (
            0 <= iy < h
            and 0 <= ix < w
            and (iy, ix) not in rim_set
            and int(orig_packed[iy, ix]) == fg_pack
            and orig_same8[iy, ix] >= 3
            and eligible_inner[iy, ix]
        ):
            mixed = (1.0 - alpha2) * arr[iy, ix].astype(np.float32) + alpha2 * bg_rgb
            out[iy, ix] = np.clip(np.rint(mixed), 0, 255).astype(np.uint8)


def apply_background_bleed(
    arr: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Simulate high-contrast exterior background color bleeding 1-2px into foreground rims."""
    h, w, _ = arr.shape
    if h < 4 or w < 4:
        return arr.copy()
    if rng is None:
        rng = np.random.default_rng(random.getrandbits(64))

    out = arr.copy()
    orig_packed = _pack_rgb(arr)
    orig_same8 = _same_8_neighbor_counts(orig_packed)
    locked_1px = orig_same8 == 0
    eligible_inner = (~locked_1px) & (~detect_dither_zones(orig_packed))
    all_pairs = _collect_bleed_boundary_pairs(arr, orig_packed, orig_same8, eligible_inner & (orig_same8 >= 1))
    if all_pairs is None:
        return out

    unique_colors = np.unique(arr.reshape(-1, 3), axis=0).astype(np.int16)
    tiles = max(1.0, (h * w) / (28.0 * 28.0))
    lo, hi = max(1, int(round(0.8 * tiles))), max(1, min(6, int(round(2.0 * tiles))))
    seg_budget = min(len(all_pairs), int(rng.integers(lo, max(lo, hi) + 1)))
    bg_by_fg: dict[tuple[int, int], set[int]] = {}
    for fy_raw, fx_raw, by_raw, bx_raw in all_pairs:
        bg_by_fg.setdefault((int(fy_raw), int(fx_raw)), set()).add(
            int(orig_packed[int(by_raw), int(bx_raw)])
        )

    for s_idx in rng.choice(len(all_pairs), size=seg_budget, replace=False):
        fy, fx, by, bx = (int(v) for v in all_pairs[int(s_idx)])
        bg_pack = int(orig_packed[by, bx])
        bg_rgb = arr[by, bx].astype(np.float32)
        alpha1 = float(rng.uniform(0.25, 0.72))
        snap_pal = float(rng.random()) < 0.25
        do_depth2 = float(rng.random()) < 0.50
        alpha2 = alpha1 * float(rng.uniform(0.32, 0.55))
        rim = _grow_bleed_rim((fy, fx), bg_pack, bg_by_fg, int(rng.integers(3, 15)), h, w, rng)
        rim_set = set(rim)
        for ry, rx in rim:
            fg_rgb = arr[ry, rx]
            blended = np.clip(
                np.rint((1.0 - alpha1) * fg_rgb.astype(np.float32) + alpha1 * bg_rgb), 0, 255
            ).astype(np.uint8)
            out[ry, rx] = _snap_bleed_to_palette(blended, fg_rgb, unique_colors) if snap_pal else blended
            if do_depth2:
                _bleed_depth2_neighbors(
                    arr, out, orig_packed, orig_same8, eligible_inner, rim_set, ry, rx, bg_rgb, alpha2
                )

    out[locked_1px] = arr[locked_1px]
    return out


_OPERATORS_V4: tuple[tuple[float, Callable[[np.ndarray], np.ndarray]], ...] = (
    (0.20, apply_background_bleed),
    (0.20, apply_dither_to_gradient_mush),
    (0.20, apply_systemic_contour_defects),
    (0.14, apply_anisotropic_contour_attractor),
    (0.10, apply_l_doubles_and_jaggies),
    (0.07, apply_flat_fill_neartone_dust),
    (0.05, apply_muddy_banding),
    (0.04, apply_cluster_encroach),
)


def apply_pseudo_pixelart_v4_defects(img: Image.Image) -> Image.Image:
    """Synthesize Phase 2 quasi-pixel-art craft defects including exterior background bleed."""
    arr = np.asarray(img.convert("RGB"))
    locked_1px = _same_8_neighbor_counts(_pack_rgb(arr)) == 0
    idx1, fn1 = _pick_from_table(_OPERATORS_V4)
    corrupted = fn1(arr)
    if random.random() < 0.58:
        _, fn2 = _pick_from_table(_OPERATORS_V4, exclude_idx=idx1)
        corrupted = fn2(corrupted)
    if not corrupted.flags.writeable:
        corrupted = corrupted.copy()
    corrupted[locked_1px] = arr[locked_1px]
    return Image.fromarray(corrupted, mode="RGB")


def _seed_exterior_border(
    packed: np.ndarray, dominant: set[int]
) -> tuple[np.ndarray, deque[tuple[int, int]]]:
    h, w = packed.shape
    ext = np.zeros((h, w), dtype=bool)
    queue: deque[tuple[int, int]] = deque()
    border_coords = (
        [(0, x) for x in range(w)]
        + [(h - 1, x) for x in range(w)]
        + [(y, 0) for y in range(1, h - 1)]
        + [(y, w - 1) for y in range(1, h - 1)]
    )
    for y, x in border_coords:
        if int(packed[y, x]) in dominant and not ext[y, x]:
            ext[y, x] = True
            queue.append((y, x))
    return ext, queue


def detect_exterior_background_mask(
    arr: np.ndarray,
    orig_packed: np.ndarray | None = None,
    *,
    step_l1_tol: int = 18,
) -> np.ndarray:
    """Detect border-connected exterior background (flat or smooth gradient sky/backdrop)."""
    h, w, _ = arr.shape
    if h < 3 or w < 3:
        return np.zeros((h, w), dtype=bool)
    packed = _pack_rgb(arr) if orig_packed is None else orig_packed
    border = np.concatenate([packed[0, :], packed[-1, :], packed[1:-1, 0], packed[1:-1, -1]])
    uniq, counts = np.unique(border, return_counts=True)
    min_border = max(3, int(round(0.08 * len(border))))
    dominant = {int(c) for c, n in zip(uniq, counts, strict=True) if int(n) >= min_border}
    if not dominant:
        dominant = {int(uniq[int(np.argmax(counts))])}

    ext, queue = _seed_exterior_border(packed, dominant)
    arr_i16 = arr.astype(np.int16)
    while queue:
        cy, cx = queue.popleft()
        c0, c1, c2 = int(arr_i16[cy, cx, 0]), int(arr_i16[cy, cx, 1]), int(arr_i16[cy, cx, 2])
        for dy, dx in _NEIGHBOR4:
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and not ext[ny, nx]:
                diff = (
                    abs(int(arr_i16[ny, nx, 0]) - c0)
                    + abs(int(arr_i16[ny, nx, 1]) - c1)
                    + abs(int(arr_i16[ny, nx, 2]) - c2)
                )
                if diff <= step_l1_tol:
                    ext[ny, nx] = True
                    queue.append((ny, nx))
    return ext


def _collect_exterior_pocket_seeds(
    arr: np.ndarray,
    ext_bg: np.ndarray,
    eligible_fg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(pairs [N, 4] of (fy, fx, by, bx), is_concave [N])` on exterior bg->fg rims."""
    h, w, _ = arr.shape
    arr_i16 = arr.astype(np.int16)
    ext_n8 = np.zeros((h, w), dtype=np.int16)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            y0, y1 = max(0, -dy), h - max(0, dy)
            x0, x1 = max(0, -dx), w - max(0, dx)
            ext_n8[y0:y1, x0:x1] += ext_bg[y0 + dy : y1 + dy, x0 + dx : x1 + dx]

    pair_lists: list[np.ndarray] = []
    concave_lists: list[np.ndarray] = []
    for dy, dx in _NEIGHBOR4:
        y0_f, y1_f = max(0, -dy), h - max(0, dy)
        x0_f, x1_f = max(0, -dx), w - max(0, dx)
        y0_b, y1_b = y0_f + dy, y1_f + dy
        x0_b, x1_b = x0_f + dx, x1_f + dx
        l1 = np.abs(arr_i16[y0_f:y1_f, x0_f:x1_f] - arr_i16[y0_b:y1_b, x0_b:x1_b]).sum(axis=2)
        hit = (
            eligible_fg[y0_f:y1_f, x0_f:x1_f]
            & (~ext_bg[y0_f:y1_f, x0_f:x1_f])
            & ext_bg[y0_b:y1_b, x0_b:x1_b]
            & (l1 >= 56)
        )
        if np.any(hit):
            fy, fx = np.nonzero(hit)
            fy, fx = fy + y0_f, fx + x0_f
            pair_lists.append(np.stack([fy, fx, fy + dy, fx + dx], axis=1))
            concave_lists.append(ext_n8[fy, fx] >= 3)
    if not pair_lists:
        return np.zeros((0, 4), dtype=np.int32), np.zeros((0,), dtype=bool)
    return np.concatenate(pair_lists, axis=0), np.concatenate(concave_lists, axis=0)


def _grow_bleed_pocket(
    fy: int,
    fx: int,
    orig_packed: np.ndarray,
    ext_bg: np.ndarray,
    eligible_fg: np.ndarray,
    pocket_size: int,
    rng: np.random.Generator,
) -> list[tuple[int, int]]:
    h, w = orig_packed.shape
    fg_pack = int(orig_packed[fy, fx])
    pocket = [(fy, fx)]
    visited = {(fy, fx)}
    frontier = [(fy, fx)]
    while frontier and len(pocket) < pocket_size:
        cy, cx = frontier.pop(int(rng.integers(len(frontier))))
        for dy, dx in _NEIGHBOR4:
            ny, nx = cy + dy, cx + dx
            pt = (ny, nx)
            if (
                0 <= ny < h
                and 0 <= nx < w
                and pt not in visited
                and not ext_bg[ny, nx]
                and eligible_fg[ny, nx]
                and (int(orig_packed[ny, nx]) == fg_pack or abs(ny - fy) + abs(nx - fx) <= 2)
            ):
                visited.add(pt)
                pocket.append(pt)
                frontier.append(pt)
                if len(pocket) >= pocket_size:
                    break
    return pocket


def _paint_bleed_pocket(
    out: np.ndarray,
    arr: np.ndarray,
    pocket: list[tuple[int, int]],
    bg_rgb: np.ndarray,
    unique_colors: np.ndarray,
    rng: np.random.Generator,
) -> None:
    hard_pocket = float(rng.random()) < 0.72
    alpha = 1.0 if hard_pocket else float(rng.uniform(0.55, 0.90))
    snap_pal = (not hard_pocket) and (float(rng.random()) < 0.65)
    for py, px in pocket:
        if hard_pocket:
            out[py, px] = bg_rgb
        else:
            fg_rgb = arr[py, px]
            blended = np.clip(
                np.rint(
                    (1.0 - alpha) * fg_rgb.astype(np.float32) + alpha * bg_rgb.astype(np.float32)
                ),
                0,
                255,
            ).astype(np.uint8)
            out[py, px] = (
                _snap_bleed_to_palette(blended, fg_rgb, unique_colors) if snap_pal else blended
            )


def apply_palette_pocket_bleed(
    arr: np.ndarray,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Inject hard (alpha=1.0) or quantized exterior-bg pockets into concave foreground rims.

    Returns `(corrupted_u8, bleed_mask_bool)` marking every modified pixel.
    """
    h, w, _ = arr.shape
    empty_mask = np.zeros((h, w), dtype=bool)
    if h < 4 or w < 4:
        return arr.copy(), empty_mask
    if rng is None:
        rng = np.random.default_rng(random.getrandbits(64))

    out = arr.copy()
    orig_packed = _pack_rgb(arr)
    orig_same8 = _same_8_neighbor_counts(orig_packed)
    locked_1px = orig_same8 == 0
    eligible_fg = (~locked_1px) & (~detect_dither_zones(orig_packed)) & (orig_same8 >= 1)
    ext_bg = detect_exterior_background_mask(arr, orig_packed)
    pairs, is_concave = _collect_exterior_pocket_seeds(arr, ext_bg, eligible_fg)
    if len(pairs) == 0:
        return out, empty_mask

    unique_colors = np.unique(arr.reshape(-1, 3), axis=0).astype(np.int16)
    tiles = max(1.0, (h * w) / (28.0 * 28.0))
    lo, hi = max(1, int(round(0.8 * tiles))), max(1, min(6, int(round(2.2 * tiles))))
    budget = min(len(pairs), int(rng.integers(lo, max(lo, hi) + 1)))

    weights = np.where(is_concave, 3.0, 1.0)
    probs = weights / weights.sum()
    chosen_indices = rng.choice(len(pairs), size=budget, replace=False, p=probs)

    for s_idx in chosen_indices:
        fy, fx, by, bx = (int(v) for v in pairs[int(s_idx)])
        pocket = _grow_bleed_pocket(
            fy, fx, orig_packed, ext_bg, eligible_fg, int(rng.integers(2, 9)), rng
        )
        _paint_bleed_pocket(out, arr, pocket, arr[by, bx], unique_colors, rng)

    out[locked_1px] = arr[locked_1px]
    bleed_mask = np.any(out != arr, axis=2)
    return out, bleed_mask


def compute_thin_silhouette_isthmus_mask(
    arr: np.ndarray,
    exterior_bg: np.ndarray | None = None,
) -> np.ndarray:
    """Return bool mask of narrow (<=3px) foreground silhouette wedges/isthmuses bordering exterior_bg.

    Protects thin dragon wing tips, horns, fingers, and narrow silhouette necks from
    false cutout notches ("выемки") caused by overly aggressive bridge-split supervision.
    """
    h, w, _ = arr.shape
    if h < 5 or w < 5:
        return np.zeros((h, w), dtype=bool)
    ext_bg = (
        detect_exterior_background_mask(arr)
        if exterior_bg is None
        else np.asarray(exterior_bg, dtype=bool)
    )
    fg = ~ext_bg
    if not np.any(fg) or not np.any(ext_bg):
        return np.zeros((h, w), dtype=bool)

    pad = np.pad(ext_bg, ((2, 2), (2, 2)), mode="constant", constant_values=False)

    def _shift(dy: int, dx: int) -> np.ndarray:
        return pad[2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w]

    # Must border exterior_bg (4-connected) or sit 1px inside a thin silhouette tip.
    touches_bg_4 = _shift(-1, 0) | _shift(1, 0) | _shift(0, -1) | _shift(0, 1)
    touches_bg_diag = _shift(-1, -1) | _shift(-1, 1) | _shift(1, -1) | _shift(1, 1)
    near_bg = touches_bg_4 | touches_bg_diag

    # Narrow along at least one of the 4 axes: exterior_bg on BOTH opposite sides within 1..2px.
    narrow = np.zeros((h, w), dtype=bool)
    for dy, dx in ((1, 0), (0, 1), (1, 1), (1, -1)):
        side_pos = _shift(dy, dx) | _shift(2 * dy, 2 * dx)
        side_neg = _shift(-dy, -dx) | _shift(-2 * dy, -2 * dx)
        narrow |= side_pos & side_neg

    return fg & near_bg & narrow


def _is_thin_silhouette_bridge_blocked(
    ay: int,
    ax: int,
    by: int,
    bx: int,
    dy: int,
    dx: int,
    gap_len: int,
    exterior_bg: np.ndarray | None,
    isthmus_mask: np.ndarray | None,
) -> bool:
    if exterior_bg is None or isthmus_mask is None:
        return False
    if exterior_bg[ay, ax] or exterior_bg[by, bx]:
        return True
    if any(isthmus_mask[ay + dy * s, ax + dx * s] for s in range(1, gap_len + 1)):
        return True
    if isthmus_mask[ay, ax] or isthmus_mask[by, bx]:
        return any(exterior_bg[ay + dy * s, ax + dx * s] for s in range(1, gap_len + 1))
    return False


def _mine_multitone_bridge_candidates(
    arr: np.ndarray,
    orig_same8: np.ndarray,
    locked_1px: np.ndarray,
    *,
    exterior_bg: np.ndarray | None = None,
    isthmus_mask: np.ndarray | None = None,
) -> list[tuple[int, int, int, int, int, tuple[int, int]]]:
    """Find opposing multi-tone 1-2px stroke/feature pairs separated by 1..4px smooth gaps.

    Returns list of `(y0, x0, dy, dx, gap_len, stroke_endpoints_anchor)`.
    """
    h, w, _ = arr.shape
    arr_i16 = arr.astype(np.int16)
    candidates: list[tuple[int, int, int, int, int, tuple[int, int]]] = []
    dirs = ((0, 1), (1, 0), (1, 1), (1, -1))
    for dy, dx in dirs:
        for gap_len in (1, 2, 3, 4):
            span = gap_len + 1
            y_start = 1 if dy >= 0 else 1 + span
            y_end = h - 1 - span if dy >= 0 else h - 1
            x_start = 1 if dx >= 0 else 1 + span
            x_end = w - 1 - span if dx >= 0 else w - 1
            if y_start >= y_end or x_start >= x_end:
                continue
            ys = slice(y_start, y_end)
            xs = slice(x_start, x_end)
            a_rgb = arr_i16[ys, xs]
            b_rgb = arr_i16[
                y_start + dy * span : y_end + dy * span,
                x_start + dx * span : x_end + dx * span,
            ]
            # Opposing feature sides should be chromatically compatible (multi-tone eyebrows/horns)
            ab_l1 = np.abs(a_rgb - b_rgb).sum(axis=2)
            ok = ab_l1 <= 72
            if not np.any(ok):
                continue

            g0_rgb = arr_i16[
                y_start + dy : y_end + dy,
                x_start + dx : x_end + dx,
            ]
            # Check every interior gap pixel contrasts strongly with both sides & is smooth
            for step in range(1, gap_len + 1):
                gy0, gy1 = y_start + dy * step, y_end + dy * step
                gx0, gx1 = x_start + dx * step, x_end + dx * step
                g_rgb = arr_i16[gy0:gy1, gx0:gx1]
                ok &= (
                    (~locked_1px[gy0:gy1, gx0:gx1])
                    & (orig_same8[gy0:gy1, gx0:gx1] >= 2)
                    & (np.abs(g_rgb - a_rgb).sum(axis=2) >= 54)
                    & (np.abs(g_rgb - b_rgb).sum(axis=2) >= 54)
                    & (np.abs(g_rgb - g0_rgb).sum(axis=2) <= 32)
                )
            if np.any(ok):
                hits = np.argwhere(ok)
                if len(hits) > 48:
                    stride = max(1, len(hits) // 48)
                    hits = hits[::stride]
                for hy, hx in hits:
                    ay, ax = int(hy) + y_start, int(hx) + x_start
                    by, bx = ay + dy * span, ax + dx * span
                    if _is_thin_silhouette_bridge_blocked(
                        ay, ax, by, bx, dy, dx, gap_len, exterior_bg, isthmus_mask
                    ):
                        continue
                    candidates.append((ay, ax, dy, dx, gap_len, (by, bx)))
    return candidates


def _paint_false_bridge(
    out: np.ndarray,
    arr: np.ndarray,
    used: np.ndarray,
    locked_1px: np.ndarray,
    candidate: tuple[int, int, int, int, int, tuple[int, int]],
    rng: np.random.Generator,
) -> bool:
    h, w, _ = arr.shape
    ay, ax, dy, dx, gap_len, (by, bx) = candidate
    pts = [(ay + dy * step, ax + dx * step) for step in range(1, gap_len + 1)]
    if any(used[py, px] for py, px in pts):
        return False
    a_rgb = arr[ay, ax].astype(np.float32)
    b_rgb = arr[by, bx].astype(np.float32)
    mode = float(rng.random())
    thick = (dy == 0 or dx == 0) and float(rng.random()) < 0.35
    py_off, px_off = (1, 0) if dy == 0 else (0, 1)
    for step_idx, (py, px) in enumerate(pts):
        t = (step_idx + 0.5) / float(gap_len)
        if mode < 0.45:
            fill = arr[ay, ax] if step_idx < (gap_len + 1) // 2 else arr[by, bx]
        elif mode < 0.80:
            fill = np.clip(np.rint((1.0 - t) * a_rgb + t * b_rgb), 0, 255).astype(np.uint8)
        else:
            fill = arr[ay, ax]
        out[py, px] = fill
        used[py, px] = True
        if thick:
            ty, tx = py + py_off, px + px_off
            if (
                0 <= ty < h
                and 0 <= tx < w
                and not locked_1px[ty, tx]
                and not used[ty, tx]
                and int(np.abs(arr[ty, tx].astype(np.int16) - arr[py, px].astype(np.int16)).sum())
                <= 32
            ):
                out[ty, tx] = fill
                used[ty, tx] = True
    return True


def apply_false_bridge_split_defect(
    arr: np.ndarray,
    rng: np.random.Generator | None = None,
    *,
    filter_thin_silhouette: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthetically fuse opposing multi-tone 1-2px features across 1..4px clean gaps.

    Teaches Pass-2 to cut false bridges (e.g., monobrow fusions) back open to skin/background.
    When `filter_thin_silhouette=True` (Stage 12), excludes exterior-bg gaps anchored on thin
    silhouette wedges/isthmuses so Pass-2 does not learn to bite cutouts into wing tips.
    Returns `(corrupted_u8, bridge_split_mask_bool)`.
    """
    h, w, _ = arr.shape
    empty_mask = np.zeros((h, w), dtype=bool)
    if h < 6 or w < 6:
        return arr.copy(), empty_mask
    if rng is None:
        rng = np.random.default_rng(random.getrandbits(64))

    out = arr.copy()
    orig_packed = _pack_rgb(arr)
    orig_same8 = _same_8_neighbor_counts(orig_packed)
    locked_1px = orig_same8 == 0
    ext_bg = detect_exterior_background_mask(arr) if filter_thin_silhouette else None
    isthmus = (
        compute_thin_silhouette_isthmus_mask(arr, ext_bg) if filter_thin_silhouette else None
    )
    candidates = _mine_multitone_bridge_candidates(
        arr,
        orig_same8,
        locked_1px,
        exterior_bg=ext_bg,
        isthmus_mask=isthmus,
    )
    if not candidates:
        return out, empty_mask

    tiles = max(1.0, (h * w) / (32.0 * 32.0))
    max_bridges = min(len(candidates), max(1, min(6, int(round(1.6 * tiles)))))
    count = int(rng.integers(1, max_bridges + 1))
    order = rng.permutation(len(candidates))
    used = np.zeros((h, w), dtype=bool)
    applied = 0

    for idx in order:
        if applied >= count:
            break
        if _paint_false_bridge(out, arr, used, locked_1px, candidates[int(idx)], rng):
            applied += 1

    out[locked_1px] = arr[locked_1px]
    split_mask = np.any(out != arr, axis=2)
    return out, split_mask


def apply_pseudo_pixelart_v5_defects_with_masks(
    img: Image.Image,
) -> tuple[Image.Image, np.ndarray, np.ndarray]:
    """Synthesize Stage 11 quasi-pixel-art defects plus exact pocket-bleed & false-bridge masks."""
    arr = np.asarray(img.convert("RGB"))
    h, w, _ = arr.shape
    locked_1px = _same_8_neighbor_counts(_pack_rgb(arr)) == 0
    bleed_mask = np.zeros((h, w), dtype=bool)
    split_mask = np.zeros((h, w), dtype=bool)

    idx1, fn1 = _pick_from_table(_OPERATORS_V4)
    corrupted = fn1(arr)
    if fn1 is apply_background_bleed:
        bleed_mask |= np.any(corrupted != arr, axis=2)

    if random.random() < 0.52:
        prev = corrupted
        _, fn2 = _pick_from_table(_OPERATORS_V4, exclude_idx=idx1)
        corrupted = fn2(corrupted)
        if fn2 is apply_background_bleed:
            bleed_mask |= np.any(corrupted != prev, axis=2)

    if random.random() < 0.40:
        corrupted, b_mask = apply_palette_pocket_bleed(corrupted)
        bleed_mask |= b_mask

    if random.random() < 0.35:
        corrupted, s_mask = apply_false_bridge_split_defect(corrupted)
        split_mask |= s_mask

    if not corrupted.flags.writeable:
        corrupted = corrupted.copy()
    corrupted[locked_1px] = arr[locked_1px]
    bleed_mask &= ~locked_1px
    split_mask &= ~locked_1px
    return Image.fromarray(corrupted, mode="RGB"), bleed_mask, split_mask


def apply_ramp_to_dither_defect(
    arr: np.ndarray,
    rng: np.random.Generator | None = None,
    *,
    exterior_bg: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Flatten authentic 2x2 dither regions into banded solid ramps to teach Pass-2 dither recovery.

    Finds real checkerboard / ordered dither zones on the clean GT artwork (excluding
    `exterior_bg` and isolated 1px details) and collapses 1..3 local windows into flat
    color bands (alternating or dominant tone), simulating Pass-1 / upscaler dither washout.
    Returns `(corrupted_u8, dither_restore_mask_bool)`.
    """
    h, w, _ = arr.shape
    empty_mask = np.zeros((h, w), dtype=bool)
    if h < 6 or w < 6:
        return arr.copy(), empty_mask
    if rng is None:
        rng = np.random.default_rng(random.getrandbits(64))

    orig_packed = _pack_rgb(arr)
    locked_1px = _same_8_neighbor_counts(orig_packed) == 0
    ext_bg = (
        detect_exterior_background_mask(arr)
        if exterior_bg is None
        else np.asarray(exterior_bg, dtype=bool)
    )
    dither_zone = detect_dither_zones(orig_packed) & (~ext_bg) & (~locked_1px)
    coords = np.argwhere(dither_zone)
    if len(coords) < 8:
        return arr.copy(), empty_mask

    out = arr.copy()
    restore_mask = np.zeros((h, w), dtype=bool)
    n_windows = int(rng.integers(1, 4))
    for _ in range(n_windows):
        cy, cx = coords[int(rng.integers(0, len(coords)))]
        rad_y = int(rng.integers(5, 15))
        rad_x = int(rng.integers(5, 15))
        y0, y1 = max(0, int(cy) - rad_y), min(h, int(cy) + rad_y + 1)
        x0, x1 = max(0, int(cx) - rad_x), min(w, int(cx) + rad_x + 1)
        sub_mask = dither_zone[y0:y1, x0:x1]
        if int(sub_mask.sum()) < 4:
            continue

        # Collapse 2x2 checkerboards into flat bands: either pick one parity phase or
        # replace with a quantized mean of the two alternating tones.
        mode = float(rng.random())
        sub_arr = arr[y0:y1, x0:x1]
        sh, sw, _ = sub_arr.shape
        if mode < 0.55:
            # Parity collapse: copy even-parity pixel onto odd-parity neighbor (flat band).
            phase = int(rng.integers(0, 2))
            collapsed = sub_arr.copy()
            if sw >= 2:
                if phase == 0:
                    collapsed[:, 1::2] = sub_arr[:, 0 : sw - (sw % 2) : 2]
                else:
                    collapsed[:, 0 : sw - (sw % 2) : 2] = sub_arr[:, 1::2]
            out_sub = out[y0:y1, x0:x1]
            out_sub[sub_mask] = collapsed[sub_mask]
        else:
            # Flat median/mean tone across the dithered window (mushy gradient step).
            pts = sub_arr[sub_mask]
            mean_rgb = np.clip(np.rint(pts.mean(axis=0)), 0, 255).astype(np.uint8)
            out_sub = out[y0:y1, x0:x1]
            out_sub[sub_mask] = mean_rgb
        restore_mask[y0:y1, x0:x1] |= sub_mask

    out[locked_1px] = arr[locked_1px]
    restore_mask &= np.any(out != arr, axis=2) & (~locked_1px)
    return out, restore_mask


def apply_pseudo_pixelart_v6_defects_with_masks(
    img: Image.Image,
) -> tuple[Image.Image, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stage 12 quasi-pixel-art defects with topological isthmus guard & ramp-to-dither recovery.

    Returns `(corrupted_img, bleed_mask, split_mask, dither_mask, isthmus_mask)`.
    """
    arr = np.asarray(img.convert("RGB"))
    h, w, _ = arr.shape
    locked_1px = _same_8_neighbor_counts(_pack_rgb(arr)) == 0
    ext_bg = detect_exterior_background_mask(arr)
    isthmus_mask = compute_thin_silhouette_isthmus_mask(arr, ext_bg)

    bleed_mask = np.zeros((h, w), dtype=bool)
    split_mask = np.zeros((h, w), dtype=bool)
    dither_mask = np.zeros((h, w), dtype=bool)

    idx1, fn1 = _pick_from_table(_OPERATORS_V4)
    corrupted = fn1(arr)
    if fn1 is apply_background_bleed:
        bleed_mask |= np.any(corrupted != arr, axis=2)

    if random.random() < 0.50:
        prev = corrupted
        _, fn2 = _pick_from_table(_OPERATORS_V4, exclude_idx=idx1)
        corrupted = fn2(corrupted)
        if fn2 is apply_background_bleed:
            bleed_mask |= np.any(corrupted != prev, axis=2)

    if random.random() < 0.38:
        corrupted, b_mask = apply_palette_pocket_bleed(corrupted)
        bleed_mask |= b_mask

    if random.random() < 0.30:
        corrupted, s_mask = apply_false_bridge_split_defect(
            corrupted, filter_thin_silhouette=True
        )
        split_mask |= s_mask

    if random.random() < 0.55:
        corrupted, d_mask = apply_ramp_to_dither_defect(corrupted, exterior_bg=ext_bg)
        dither_mask |= d_mask

    if not corrupted.flags.writeable:
        corrupted = corrupted.copy()
    corrupted[locked_1px] = arr[locked_1px]
    bleed_mask &= ~locked_1px
    split_mask &= ~locked_1px
    dither_mask &= ~locked_1px
    return Image.fromarray(corrupted, mode="RGB"), bleed_mask, split_mask, dither_mask, isthmus_mask
