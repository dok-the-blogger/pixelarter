"""Discrete craft defect synthesis (`pseudo_pixelart_v1`) for pseudo-to-idiomatic pixel art."""

from __future__ import annotations

import random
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


_OPERATORS: tuple[tuple[float, Callable[[np.ndarray], np.ndarray]], ...] = (
    (0.31, apply_cluster_encroach),
    (0.28, apply_l_doubles_and_jaggies),
    (0.23, apply_muddy_banding),
    (0.18, apply_broken_dither_and_chatter),
)


def _pick_operator(exclude_idx: int | None = None) -> tuple[int, Callable[[np.ndarray], np.ndarray]]:
    choices = [
        (idx, weight, fn)
        for idx, (weight, fn) in enumerate(_OPERATORS)
        if idx != exclude_idx
    ]
    total = sum(w for _, w, _ in choices)
    draw = random.random() * total
    acc = 0.0
    for idx, w, fn in choices:
        acc += w
        if draw <= acc:
            return idx, fn
    idx, _, fn = choices[-1]
    return idx, fn


def apply_pseudo_pixelart_defects(img: Image.Image) -> Image.Image:
    """Synthesize discrete sharp pseudo-pixel-art craft flaws on a clean RGB work or subwindow."""
    arr = np.asarray(img.convert("RGB"))
    idx1, fn1 = _pick_operator()
    corrupted = fn1(arr)
    if random.random() < 0.42:
        _, fn2 = _pick_operator(exclude_idx=idx1)
        corrupted = fn2(corrupted)
    return Image.fromarray(corrupted, mode="RGB")
