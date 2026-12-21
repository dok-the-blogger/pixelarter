"""Selective corruption of 1px runs, curved arches, chamfer corners, and openings on the pixel grid."""

from dataclasses import dataclass

import numpy as np

from .pseudo_pixelart import _pack_rgb

_DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


@dataclass(frozen=True)
class Stroke:
    """Two intact anchors enclosing a short editable interval."""

    y: int
    x: int
    dy: int
    dx: int
    length: int
    kind: str

    @property
    def dotted(self):
        return self.kind == "dotted"

    def at(self, step: int) -> tuple[int, int]:
        return self.y + self.dy * step, self.x + self.dx * step

    def path(self) -> list[tuple[int, int]]:
        return [self.at(i) for i in range(self.length + 2)]

    def sides(self, step: int) -> tuple[tuple[int, int], tuple[int, int]]:
        y, x = self.at(step)
        return (y - self.dx, x + self.dy), (y + self.dx, x - self.dy)


@dataclass(frozen=True)
class ArcStroke:
    """A thin 1px curved arch or corner chamfer with intact anchors, offset apex, and clear chord."""

    anchor_a: tuple[int, int]
    anchor_b: tuple[int, int]
    arc_path: tuple[tuple[int, int], ...]
    chord_path: tuple[tuple[int, int], ...]
    outer_path: tuple[tuple[int, int], ...]
    kind: str = "arc_arch"

    @property
    def length(self) -> int:
        return len(self.arc_path)

    def all_points(self) -> tuple[tuple[int, int], ...]:
        return (self.anchor_a, *self.arc_path, self.anchor_b)


def _interior(valid: np.ndarray) -> np.ndarray:
    padded = np.pad(valid.astype(bool), 1)
    return np.lib.stride_tricks.sliding_window_view(padded, (3, 3)).all(axis=(2, 3))


def _shift(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Return the neighbor at +dy,+dx. Zero beyond the image, without wraparound."""
    h, w = a.shape
    out = np.zeros_like(a)
    if abs(dy) < h and abs(dx) < w:
        out[max(-dy, 0) : h - max(dy, 0), max(-dx, 0) : w - max(dx, 0)] = a[
            max(dy, 0) : h - max(-dy, 0), max(dx, 0) : w - max(-dx, 0)
        ]
    return out


def _degree_8(keys: np.ndarray) -> np.ndarray:
    degree = np.zeros(keys.shape, dtype=np.uint8)
    for dy, dx in _DIRECTIONS:
        degree += _shift(keys, dy, dx) == keys
        degree += _shift(keys, -dy, -dx) == keys
    return degree


def _events(mask, dy, dx, length, kind):
    for y, x in zip(*np.nonzero(mask), strict=True):
        yield Stroke(int(y), int(x), dy, dx, length, kind)


class StrokeGrid:
    """Precomputed zero-copy padded color/visibility/degree grid with sparse low-degree indices."""

    __slots__ = (
        "h",
        "w",
        "pad",
        "keys",
        "interior",
        "degree",
        "keys_pad",
        "interior_pad",
        "degree_pad",
        "deg1_y",
        "deg1_x",
        "deg2_y",
        "deg2_x",
        "lowdeg_y",
        "lowdeg_x",
    )

    def __init__(self, rgb: np.ndarray, valid: np.ndarray, *, pad: int = 14) -> None:
        p = max(2, int(pad))
        self.h, self.w = rgb.shape[:2]
        self.pad = p
        keys = _pack_rgb(rgb)
        interior = _interior(valid)
        self.keys = keys
        self.interior = interior
        kp = np.pad(keys, p, mode="constant", constant_values=0)
        self.keys_pad = kp
        self.interior_pad = np.pad(interior, p, mode="constant", constant_values=False)

        h, w = self.h, self.w
        deg = (
            (kp[p : p + h, p + 1 : p + 1 + w] == keys).astype(np.uint8)
            + (kp[p : p + h, p - 1 : p - 1 + w] == keys)
            + (kp[p + 1 : p + 1 + h, p : p + w] == keys)
            + (kp[p - 1 : p - 1 + h, p : p + w] == keys)
            + (kp[p + 1 : p + 1 + h, p + 1 : p + 1 + w] == keys)
            + (kp[p - 1 : p - 1 + h, p - 1 : p - 1 + w] == keys)
            + (kp[p + 1 : p + 1 + h, p - 1 : p - 1 + w] == keys)
            + (kp[p - 1 : p - 1 + h, p + 1 : p + 1 + w] == keys)
        )
        self.degree = deg
        self.degree_pad = np.pad(deg, p, mode="constant", constant_values=0)

        self.deg1_y, self.deg1_x = np.nonzero(interior & (deg == 1))
        self.deg2_y, self.deg2_x = np.nonzero(interior & (deg == 2))
        self.lowdeg_y, self.lowdeg_x = np.nonzero(interior & (deg <= 2))

    def ensure_pad(self, required_pad: int) -> "StrokeGrid":
        if required_pad <= self.pad:
            return self
        p = int(required_pad)
        extra = p - self.pad
        clone = object.__new__(StrokeGrid)
        clone.h, clone.w, clone.pad = self.h, self.w, p
        clone.keys, clone.interior, clone.degree = self.keys, self.interior, self.degree
        clone.keys_pad = np.pad(self.keys_pad, extra, mode="constant", constant_values=0)
        clone.interior_pad = np.pad(
            self.interior_pad, extra, mode="constant", constant_values=False
        )
        clone.degree_pad = np.pad(self.degree_pad, extra, mode="constant", constant_values=0)
        clone.deg1_y, clone.deg1_x = self.deg1_y, self.deg1_x
        clone.deg2_y, clone.deg2_x = self.deg2_y, self.deg2_x
        clone.lowdeg_y, clone.lowdeg_x = self.lowdeg_y, self.lowdeg_x
        return clone


def _resolve_grid(
    rgb: np.ndarray,
    valid: np.ndarray,
    grid: StrokeGrid | None,
    required_pad: int,
) -> StrokeGrid:
    if grid is None:
        return StrokeGrid(rgb, valid, pad=max(14, required_pad))
    return grid.ensure_pad(required_pad)


def _yield_strokes(
    yo: np.ndarray, xo: np.ndarray, mask: np.ndarray, dy: int, dx: int, length: int, kind: str
):
    if np.any(mask):
        for y, x in zip(yo[mask].tolist(), xo[mask].tolist(), strict=True):
            yield Stroke(y, x, dy, dx, length, kind)


def _yield_parallel_1px(grid: StrokeGrid, dy: int, dx: int):
    if grid.deg2_y.size == 0:
        return
    p = grid.pad
    kp, ip, dp = grid.keys_pad, grid.interior_pad, grid.degree_pad
    d2y, d2x = grid.deg2_y, grid.deg2_x
    p2y, p2x = d2y + p, d2x + p
    k2 = kp[p2y, p2x]
    s_here = (kp[p2y - dx, p2x + dy] == k2) & (kp[p2y + dx, p2x - dy] == k2)
    if not np.any(s_here):
        return
    i2 = np.flatnonzero(s_here)
    qy, qx, qk = p2y[i2], p2x[i2], k2[i2]
    ny2, nx2 = qy + 2 * dy, qx + 2 * dx
    ch = kp[qy + dy, qx + dx]
    par = (
        ip[ny2, nx2]
        & (dp[ny2, nx2] == 2)
        & (kp[ny2, nx2] == qk)
        & (kp[ny2 - dx, nx2 + dy] == qk)
        & (kp[ny2 + dx, nx2 - dy] == qk)
        & (ch != qk)
        & (kp[qy + dy - dx, qx + dx + dy] == ch)
        & (kp[qy + dy + dx, qx + dx - dy] == ch)
    )
    yield from _yield_strokes(d2y[i2], d2x[i2], par, dy, dx, 1, "parallel")


def _candidates_bridge_dir(
    grid: StrokeGrid,
    dy: int,
    dx: int,
    lengths: tuple[int, ...],
    max_step: int,
    py: np.ndarray,
    px: np.ndarray,
    k0: np.ndarray,
    d0: np.ndarray,
):
    if (dy == 0 or dx == 0) and 1 in lengths:
        yield from _yield_parallel_1px(grid, dy, dx)

    kp, ip, dp = grid.keys_pad, grid.interior_pad, grid.degree_pad
    prev_eq = kp[py - dy, px - dx] == k0
    nxt_eq = kp[py + dy, px + dx] == k0
    thin = d0 == (prev_eq.astype(np.uint8) + nxt_eq)
    dashed = thin & prev_eq & ip[py - dy, px - dx]
    dot = thin & (d0 == 0)
    start_cand = dashed | dot
    if not np.any(start_cand):
        return

    idx = np.flatnonzero(start_cand)
    qy, qx, qk = py[idx], px[idx], k0[idx]
    yo, xo = grid.lowdeg_y[idx], grid.lowdeg_x[idx]
    q_dashed, q_dot = dashed[idx], dot[idx]

    k1 = kp[qy + dy, qx + dx]
    cum: dict[int, np.ndarray] = {}
    acc = np.ones(len(idx), dtype=bool)
    for k in range(1, max_step):
        ky, kx = qy + dy * k, qx + dx * k
        kk = kp[ky, kx]
        ka = kp[ky - dx, kx + dy]
        kb = kp[ky + dx, kx - dy]
        acc = acc & ip[ky, kx] & (kk != qk) & (ka == kb) & (ka == kk) & (kk == k1)
        cum[k] = acc

    for length in lengths:
        step = length + 1
        sy, sx = dy * step, dx * step
        ny_s, nx_s = qy + sy, qx + sx
        v_base = (kp[ny_s, nx_s] == qk) & cum[length]
        if not np.any(v_base):
            continue
        e_prev = kp[ny_s - dy, nx_s - dx] == qk
        e_nxt = kp[ny_s + dy, nx_s + dx] == qk
        e_thin = ip[ny_s, nx_s] & (dp[ny_s, nx_s] == (e_prev.astype(np.uint8) + e_nxt))
        pair = q_dashed & e_thin & e_nxt & ip[ny_s + dy, nx_s + dx]

        dot_step = ip[ny_s, nx_s] & (dp[ny_s, nx_s] == 0)
        neg_y, neg_x = qy - sy, qx - sx
        rep_neg = ip[neg_y, neg_x] & (dp[neg_y, neg_x] == 0) & (kp[neg_y, neg_x] == qk)
        pos2_y, pos2_x = qy + 2 * sy, qx + 2 * sx
        rep_pos2 = ip[pos2_y, pos2_x] & (dp[pos2_y, pos2_x] == 0) & (kp[pos2_y, pos2_x] == qk)
        dotted = q_dot & dot_step & (rep_neg | rep_pos2)

        yield from _yield_strokes(yo, xo, v_base & dotted, dy, dx, length, "dotted")
        yield from _yield_strokes(yo, xo, v_base & pair, dy, dx, length, "dashed")


def _candidates_break_dir(
    grid: StrokeGrid,
    dy: int,
    dx: int,
    lengths: tuple[int, ...],
    max_step: int,
    py: np.ndarray,
    px: np.ndarray,
    k0: np.ndarray,
    d0: np.ndarray,
):
    kp, ip, dp = grid.keys_pad, grid.interior_pad, grid.degree_pad
    prev_eq = kp[py - dy, px - dx] == k0
    nxt_eq = kp[py + dy, px + dx] == k0
    thin = d0 == (prev_eq.astype(np.uint8) + nxt_eq)
    dashed = thin & prev_eq & ip[py - dy, px - dx]
    if not np.any(dashed):
        return

    idx = np.flatnonzero(dashed)
    qy, qx, qk = py[idx], px[idx], k0[idx]
    yo, xo = grid.lowdeg_y[idx], grid.lowdeg_x[idx]

    inside = kp[qy + dy - dx, qx + dx + dy] == kp[qy + dy + dx, qx + dx - dy]
    cum: dict[int, np.ndarray] = {}
    acc = np.ones(len(idx), dtype=bool)
    for k in range(1, max_step):
        ky, kx = qy + dy * k, qx + dx * k
        k_prev = kp[ky - dy, kx - dx] == qk
        k_nxt = kp[ky + dy, kx + dx] == qk
        k_thin = ip[ky, kx] & (dp[ky, kx] == (k_prev.astype(np.uint8) + k_nxt))
        k_ss = kp[ky - dx, kx + dy] == kp[ky + dx, kx - dy]
        acc = acc & k_thin & (kp[ky, kx] == qk) & (k_ss == inside)
        cum[k] = acc

    for length in lengths:
        step = length + 1
        ny_s, nx_s = qy + dy * step, qx + dx * step
        same = kp[ny_s, nx_s] == qk
        e_prev = kp[ny_s - dy, nx_s - dx] == qk
        e_nxt = kp[ny_s + dy, nx_s + dx] == qk
        e_thin = ip[ny_s, nx_s] & (dp[ny_s, nx_s] == (e_prev.astype(np.uint8) + e_nxt))
        viable = e_thin & e_nxt & ip[ny_s + dy, nx_s + dx] & same & cum[length]
        yield from _yield_strokes(yo, xo, viable & inside, dy, dx, length, "interior")
        yield from _yield_strokes(yo, xo, viable & ~inside, dy, dx, length, "boundary")


def candidates(
    rgb: np.ndarray,
    valid: np.ndarray,
    *,
    bridge: bool,
    lengths=None,
    grid: StrokeGrid | None = None,
):
    """Yield thin straight runs in four orientations, excluding invalid neighborhoods."""
    if lengths is None:
        lengths = (1, 2) if bridge else (1, 2, 3, 4, 5)
    clean_lengths = tuple(int(n) for n in lengths if n >= 1)
    if not clean_lengths:
        return
    max_step = max(clean_lengths) + 1
    req_pad = (2 * max_step + 1) if bridge else (max_step + 2)
    g = _resolve_grid(rgb, valid, grid, req_pad)
    if g.lowdeg_y.size == 0:
        return

    py, px = g.lowdeg_y + g.pad, g.lowdeg_x + g.pad
    k0 = g.keys_pad[py, px]
    d0 = g.degree_pad[py, px]
    runner = _candidates_bridge_dir if bridge else _candidates_break_dir
    for dy, dx in _DIRECTIONS:
        yield from runner(g, dy, dx, clean_lengths, max_step, py, px, k0, d0)


def _boundary_openings_by_len(
    grid: StrokeGrid, dy: int, dx: int, multi_lengths: tuple[int, ...], max_len: int
) -> dict[int, tuple[list[int], list[int]]]:
    out: dict[int, tuple[list[int], list[int]]] = {}
    if grid.deg1_y.size == 0:
        return out
    p = grid.pad
    kp, ip, dp = grid.keys_pad, grid.interior_pad, grid.degree_pad
    d1y, d1x = grid.deg1_y, grid.deg1_x
    py, px = d1y + p, d1x + p
    k0 = kp[py, px]
    st_ok = ip[py - dy, px - dx] & (kp[py - dy, px - dx] == k0)
    if not np.any(st_ok):
        return out

    idx = np.flatnonzero(st_ok)
    qy, qx, qk = py[idx], px[idx], k0[idx]
    yo, xo = d1y[idx], d1x[idx]
    acc_l = np.ones(len(idx), dtype=bool)
    acc_r = np.ones(len(idx), dtype=bool)
    cum_l: dict[int, np.ndarray] = {}
    cum_r: dict[int, np.ndarray] = {}
    for i in range(1, max_len + 1):
        iy, ix = qy + dy * i, qx + dx * i
        centre = kp[iy, ix]
        good = ip[iy, ix] & (centre != qk)
        one = kp[iy - dx, ix + dy]
        two = kp[iy + dx, ix - dy]
        neq = one != two
        acc_l = acc_l & good & (centre == one) & neq & (two != qk)
        acc_r = acc_r & good & (centre == two) & neq & (one != qk)
        cum_l[i], cum_r[i] = acc_l, acc_r

    for length in multi_lengths:
        stop = length + 1
        ny_s, nx_s = qy + dy * stop, qx + dx * stop
        end_ok = (
            (kp[ny_s, nx_s] == qk)
            & ip[ny_s, nx_s]
            & (dp[ny_s, nx_s] == 1)
            & ip[ny_s + dy, nx_s + dx]
            & (kp[ny_s + dy, nx_s + dx] == qk)
        )
        hit = end_ok & (cum_l[length] | cum_r[length])
        if np.any(hit):
            out[length] = (yo[hit].tolist(), xo[hit].tolist())
    return out


def _parallel_openings_by_len(
    grid: StrokeGrid, dy: int, dx: int, multi_lengths: tuple[int, ...], max_len: int
) -> dict[int, tuple[list[int], list[int]]]:
    out: dict[int, tuple[list[int], list[int]]] = {}
    if (dy * dx != 0) or grid.deg2_y.size == 0:
        return out
    p = grid.pad
    kp, ip, dp = grid.keys_pad, grid.interior_pad, grid.degree_pad
    d2y, d2x = grid.deg2_y, grid.deg2_x
    py, px = d2y + p, d2x + p
    k0 = kp[py, px]
    r_ok = (kp[py - dx, px + dy] == k0) & (kp[py + dx, px - dy] == k0)
    if not np.any(r_ok):
        return out

    idx = np.flatnonzero(r_ok)
    qy, qx, qk = py[idx], px[idx], k0[idx]
    yo, xo = d2y[idx], d2x[idx]
    k1 = kp[qy + dy, qx + dx]
    acc_p = np.ones(len(idx), dtype=bool)
    cum_p: dict[int, np.ndarray] = {}
    for i in range(1, max_len + 1):
        iy, ix = qy + dy * i, qx + dx * i
        centre = kp[iy, ix]
        one = kp[iy - dx, ix + dy]
        two = kp[iy + dx, ix - dy]
        acc_p = (
            acc_p & ip[iy, ix] & (centre != qk) & (one == two) & (one == centre) & (centre == k1)
        )
        cum_p[i] = acc_p

    for length in multi_lengths:
        stop = length + 1
        ny_s, nx_s = qy + dy * stop, qx + dx * stop
        rail_end = (
            (kp[ny_s, nx_s] == qk)
            & ip[ny_s, nx_s]
            & (dp[ny_s, nx_s] == 2)
            & (kp[ny_s - dx, nx_s + dy] == qk)
            & (kp[ny_s + dx, nx_s - dy] == qk)
        )
        hit = rail_end & cum_p[length]
        if np.any(hit):
            out[length] = (yo[hit].tolist(), xo[hit].tolist())
    return out


def collinear_openings(
    rgb: np.ndarray,
    visible: np.ndarray,
    *,
    lengths=(1, 2, 3, 4, 5),
    grid: StrokeGrid | None = None,
    min_contrast_l1: int = 28,
    max_side_diff_l1: int = 48,
):
    """Yield natural collinear stroke openings across shaded or non-uniform backgrounds.

    Unlike ``candidates(..., bridge=True)`` (which requires flat identical background across both
    sides and thin degree-1 tips) and ``_boundary_openings_by_len`` (which requires asymmetric
    two-color boundaries), this catches deliberate collinear gaps such as eyebrows, eyes, mouth
    corners, and spaced UI/detail bars separated by skin or gradient shading.
    """
    clean_lengths = tuple(int(n) for n in lengths if n >= 1)
    if not clean_lengths:
        return
    max_len = max(clean_lengths)
    g = _resolve_grid(rgb, visible, grid, max_len + 2)
    p = g.pad
    kp, ip = g.keys_pad, g.interior_pad
    rgb_pad = np.pad(rgb.astype(np.int16), ((p, p), (p, p), (0, 0)), mode="constant")
    h, w = g.h, g.w
    cy, cx = np.ogrid[p : p + h, p : p + w]
    k_center = kp[cy, cx]

    for dy, dx in _DIRECTIONS:
        prev_ok = ip[cy - dy, cx - dx] & (kp[cy - dy, cx - dx] == k_center)
        next_diff = kp[cy + dy, cx + dx] != k_center
        not_solid = (kp[cy - dx, cx + dy] != k_center) | (kp[cy + dx, cx - dy] != k_center)
        start_mask = g.interior & prev_ok & next_diff & not_solid
        if not np.any(start_mask):
            continue
        yo, xo = np.nonzero(start_mask)
        qy, qx = yo + p, xo + p
        qk = kp[qy, qx]
        ink_rgb = rgb_pad[qy, qx]

        acc = np.ones(len(yo), dtype=bool)
        cum: dict[int, np.ndarray] = {}
        for i in range(1, max_len + 1):
            iy, ix = qy + dy * i, qx + dx * i
            ck = kp[iy, ix]
            c_rgb = rgb_pad[iy, ix]
            sa_k = kp[iy - dx, ix + dy]
            sb_k = kp[iy + dx, ix - dy]
            sa_rgb = rgb_pad[iy - dx, ix + dy]
            sb_rgb = rgb_pad[iy + dx, ix - dy]
            contrast_ok = np.abs(c_rgb - ink_rgb).sum(axis=1) >= min_contrast_l1
            side_coh = (
                np.minimum(
                    np.abs(c_rgb - sa_rgb).sum(axis=1),
                    np.abs(c_rgb - sb_rgb).sum(axis=1),
                )
                <= max_side_diff_l1
            )
            acc = (
                acc
                & ip[iy, ix]
                & (ck != qk)
                & (sa_k != qk)
                & (sb_k != qk)
                & contrast_ok
                & side_coh
            )
            cum[i] = acc

        for length in clean_lengths:
            stop = length + 1
            ny_s, nx_s = qy + dy * stop, qx + dx * stop
            end_ok = (
                ip[ny_s, nx_s]
                & (kp[ny_s, nx_s] == qk)
                & ip[ny_s + dy, nx_s + dx]
                & (kp[ny_s + dy, nx_s + dx] == qk)
                & (kp[ny_s - dy, nx_s - dx] != qk)
                & ((kp[ny_s - dx, nx_s + dy] != qk) | (kp[ny_s + dx, nx_s - dy] != qk))
            )
            yield from _yield_strokes(yo, xo, end_ok & cum[length], dy, dx, length, "collinear")


def _multi_openings(g: StrokeGrid, multi_lengths: tuple[int, ...]):
    max_len = max(multi_lengths)
    for dy, dx in _DIRECTIONS:
        b_by_len = _boundary_openings_by_len(g, dy, dx, multi_lengths, max_len)
        p_by_len = _parallel_openings_by_len(g, dy, dx, multi_lengths, max_len)
        for length in multi_lengths:
            for y, x in zip(*b_by_len.get(length, ([], [])), strict=True):
                yield Stroke(y, x, dy, dx, length, "boundary")
            for y, x in zip(*p_by_len.get(length, ([], [])), strict=True):
                yield Stroke(y, x, dy, dx, length, "parallel")


def protected_openings(
    rgb: np.ndarray,
    visible: np.ndarray,
    *,
    lengths=(1, 2, 3, 4, 5),
    grid: StrokeGrid | None = None,
    include_collinear: bool = False,
):
    """Yield natural protected openings (dotted/dashed, parallel, boundary, optional collinear)."""
    clean_lengths = tuple(int(n) for n in lengths if n >= 1)
    if not clean_lengths:
        return
    g = _resolve_grid(rgb, visible, grid, 2 * (max(clean_lengths) + 1) + 1)
    seen: set[tuple[int, int, int, int, int]] = set()
    multi_lengths = tuple(n for n in clean_lengths if n >= 2)

    base_streams = [candidates(rgb, visible, bridge=True, lengths=clean_lengths, grid=g)]
    if multi_lengths:
        base_streams.append(_multi_openings(g, multi_lengths))

    for stream in base_streams:
        for item in stream:
            if include_collinear:
                seen.add((item.y, item.x, item.dy, item.dx, item.length))
            yield item

    if include_collinear:
        for item in collinear_openings(rgb, visible, lengths=clean_lengths, grid=g):
            key = (item.y, item.x, item.dy, item.dx, item.length)
            if key not in seen:
                seen.add(key)
                yield item


def _fade(ink, background, fraction):
    blended = np.rint(ink * (1 - fraction) + background * fraction).astype(np.uint8)
    # Adjacent RGB codes can have no representable intermediate shade.
    if np.array_equal(blended, ink) or np.array_equal(blended, background):
        return None
    return blended


def _stroke_event_fill(
    event: Stroke, ref_arr: np.ndarray, *, bridge: bool, rng, clean_geometry: bool
):
    side = int(rng.integers(2))
    ink = ref_arr[event.path()[0]]
    if bridge:
        return [ink] * event.length
    fill = [ref_arr[event.sides(k)[side]] for k in range(1, event.length + 1)]
    if event.kind == "interior" and event.length > 2:
        fraction = rng.uniform(0.65, 0.85)
        faded = [_fade(ink, bg, fraction) for bg in fill]
        if not clean_geometry and any(pixel is None for pixel in faded):
            return None
        fill = [px if px is not None else bg for px, bg in zip(faded, fill, strict=True)]
    return fill


def corrupt_strokes(
    truth,
    visible,
    *,
    bridge,
    rng,
    limit,
    source=None,
    lengths=None,
    grid: StrokeGrid | None = None,
    clean_geometry: bool = False,
    occupied: np.ndarray | None = None,
):
    """Return a new RGB input and disjoint events. Leave existing damage untouched."""
    out = (truth if source is None else source).copy()
    available = (
        (visible.copy() if occupied is None else (visible & (~occupied)))
        if clean_geometry
        else (visible & np.all(out == truth, axis=-1))
    )
    pool = list(candidates(truth, visible, bridge=bridge, lengths=lengths, grid=grid))
    if not pool or limit <= 0:
        return out, []
    rng.shuffle(pool)
    selected = []
    for event in pool:
        line = event.path()
        if not all(available[point] for point in line):
            continue
        fill = _stroke_event_fill(
            event,
            out if clean_geometry else truth,
            bridge=bridge,
            rng=rng,
            clean_geometry=clean_geometry,
        )
        if fill is None:
            continue
        for point, pixel in zip(line[1:-1], fill, strict=True):
            out[point] = pixel
        selected.append(event)
        for y, x in line:
            available[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2] = False
        if len(selected) >= limit:
            break
    return out, selected


def protected_line_tips(
    rgb: np.ndarray,
    visible: np.ndarray,
    *,
    length: int = 3,
    grid: StrokeGrid | None = None,
):
    """Yield free 1px stroke endpoints pointing into open background with no opposing anchor."""
    if length < 1:
        return
    g = _resolve_grid(rgb, visible, grid, length + 3)
    if g.deg1_y.size == 0:
        return
    p = g.pad
    kp, ip, dp = g.keys_pad, g.interior_pad, g.degree_pad
    ty, tx = g.deg1_y, g.deg1_x
    py, px = ty + p, tx + p
    k0 = kp[py, px]
    all_dirs = _DIRECTIONS + tuple((-dy, -dx) for dy, dx in _DIRECTIONS)
    for dy, dx in all_dirs:
        ok = ip[py - dy, px - dx] & (kp[py - dy, px - dx] == k0) & (dp[py - dy, px - dx] >= 2)
        if not np.any(ok):
            continue
        idx = np.flatnonzero(ok)
        qy, qx, qk = py[idx], px[idx], k0[idx]
        bg = kp[qy + dy, qx + dx]
        m = (bg != qk) & ip[qy + dy, qx + dx]
        for k in range(2, length + 1):
            ky, kx = dy * k, dx * k
            m &= ip[qy + ky, qx + kx] & (kp[qy + ky, qx + kx] == bg)
        for k in range(1, length + 2):
            ky, kx = dy * k, dx * k
            if k == length + 1:
                m &= kp[qy + ky, qx + kx] != qk
            m &= (kp[qy + ky - dx, qx + kx + dy] != qk) & (kp[qy + ky + dx, qx + kx - dy] != qk)
        yield from _yield_strokes(ty[idx], tx[idx], m, dy, dx, length, "line_tip")


def _arc_candidates_oriented(
    grid: StrokeGrid,
    dy: int,
    dx: int,
    ny: int,
    nx: int,
    clean_lengths: tuple[int, ...],
    max_len: int,
):
    p = grid.pad
    kp, ip, dp = grid.keys_pad, grid.interior_pad, grid.degree_pad
    apy, apx = grid.deg2_y, grid.deg2_x
    ay0, ax0 = apy - dy - ny, apx - dx - nx
    py, px = ay0 + p, ax0 + p
    k0 = kp[py, px]
    c1_y, c1_x = py + dy, px + dx
    o1_y, o1_x = py + dy + 2 * ny, px + dx + 2 * nx
    base_ok = (
        ip[py, px]
        & (kp[apy + p, apx + p] == k0)
        & ip[c1_y, c1_x]
        & (kp[c1_y, c1_x] != k0)
        & ip[o1_y, o1_x]
        & (kp[o1_y, o1_x] != k0)
    )
    if not np.any(base_ok):
        return

    idx = np.flatnonzero(base_ok)
    qy, qx, qk = py[idx], px[idx], k0[idx]
    yo, xo = ay0[idx], ax0[idx]
    cum: dict[int, np.ndarray] = {1: np.ones(len(idx), dtype=bool)}
    acc = cum[1]
    for k in range(2, max_len + 1):
        cy, cx = dy * k, dx * k
        apk_y, apk_x = cy + ny, cx + nx
        ok_y, ok_x = cy + 2 * ny, cx + 2 * nx
        acc = (
            acc
            & ip[qy + apk_y, qx + apk_x]
            & (kp[qy + apk_y, qx + apk_x] == qk)
            & (dp[qy + apk_y, qx + apk_x] == 2)
            & ip[qy + cy, qx + cx]
            & (kp[qy + cy, qx + cx] != qk)
            & ip[qy + ok_y, qx + ok_x]
            & (kp[qy + ok_y, qx + ok_x] != qk)
        )
        cum[k] = acc

    for length in clean_lengths:
        step = length + 1
        by, bx = dy * step, dx * step
        v = cum[length] & ip[qy + by, qx + bx] & (kp[qy + by, qx + bx] == qk)
        if np.any(v):
            for yi, xi in zip(yo[v].tolist(), xo[v].tolist(), strict=True):
                yield ArcStroke(
                    anchor_a=(yi, xi),
                    anchor_b=(yi + by, xi + bx),
                    arc_path=tuple((yi + dy * k + ny, xi + dx * k + nx) for k in range(1, step)),
                    chord_path=tuple((yi + dy * k, xi + dx * k) for k in range(1, step)),
                    outer_path=tuple(
                        (yi + dy * k + 2 * ny, xi + dx * k + 2 * nx) for k in range(1, step)
                    ),
                )


def corner_arc_candidates(
    rgb: np.ndarray,
    visible: np.ndarray,
    *,
    grid: StrokeGrid | None = None,
):
    """Yield 1px diagonal corner-chamfer curve transitions connecting perpendicular contour arms.

    For corner quadrant `(sy, sx)` around chamfer pixel `(yc, xc)` (`degree == 2`):
    - `anchor_a = (yc + sy, xc - sx)` continued along `(yc + sy, xc - 2*sx)`
    - `anchor_b = (yc - sy, xc + sx)` continued along `(yc - 2*sy, xc + sx)`
    - `outer_path = ((yc + sy, xc), (yc, xc + sx))` (outer sharp-corner pixels kept clear)
    - `chord_path = ((yc, xc - sx), (yc - sy, xc))` (inner concave pixels kept clear)
    """
    g = _resolve_grid(rgb, visible, grid, 6)
    if g.deg2_y.size == 0:
        return
    p = g.pad
    kp, ip = g.keys_pad, g.interior_pad
    cy, cx = g.deg2_y, g.deg2_x
    py, px = cy + p, cx + p
    k0 = kp[py, px]
    for sy in (-1, 1):
        for sx in (-1, 1):
            ay, ax = py + sy, px - sx
            ay2, ax2 = py + sy, px - 2 * sx
            by, bx = py - sy, px + sx
            by2, bx2 = py - 2 * sy, px + sx
            o1y, o1x = py + sy, px
            o2y, o2x = py, px + sx
            c1y, c1x = py, px - sx
            c2y, c2x = py - sy, px
            ok = (
                ip[py, px]
                & ip[ay, ax]
                & (kp[ay, ax] == k0)
                & ip[ay2, ax2]
                & (kp[ay2, ax2] == k0)
                & ip[by, bx]
                & (kp[by, bx] == k0)
                & ip[by2, bx2]
                & (kp[by2, bx2] == k0)
                & ip[o1y, o1x]
                & (kp[o1y, o1x] != k0)
                & ip[o2y, o2x]
                & (kp[o2y, o2x] != k0)
                & ip[c1y, c1x]
                & (kp[c1y, c1x] != k0)
                & ip[c2y, c2x]
                & (kp[c2y, c2x] != k0)
            )
            if np.any(ok):
                for yi, xi in zip(cy[ok].tolist(), cx[ok].tolist(), strict=True):
                    yield ArcStroke(
                        anchor_a=(yi + sy, xi - sx),
                        anchor_b=(yi - sy, xi + sx),
                        arc_path=((yi, xi),),
                        chord_path=((yi, xi - sx), (yi - sy, xi)),
                        outer_path=((yi + sy, xi), (yi, xi + sx)),
                        kind="corner_arc",
                    )


def arc_candidates(
    rgb: np.ndarray,
    visible: np.ndarray,
    *,
    lengths=(1, 2, 3),
    grid: StrokeGrid | None = None,
    include_corners: bool = False,
):
    """Yield 1px curved arches in four orientations (plus optional 1px corner chamfers)."""
    clean_lengths = tuple(int(n) for n in lengths if n >= 1)
    max_len = max(clean_lengths, default=1)
    g = _resolve_grid(rgb, visible, grid, max_len + 4)
    if g.deg2_y.size == 0:
        return
    if clean_lengths:
        for dy, dx in ((0, 1), (1, 0)):
            for sign in (-1, 1):
                yield from _arc_candidates_oriented(
                    g, dy, dx, sign * dx, -sign * dy, clean_lengths, max_len
                )
    if include_corners:
        yield from corner_arc_candidates(rgb, visible, grid=g)


def corrupt_arcs(
    truth,
    visible,
    *,
    rng,
    limit,
    source=None,
    lengths=(1, 2, 3),
    grid: StrokeGrid | None = None,
    candidates_pool: list[ArcStroke] | tuple[ArcStroke, ...] | None = None,
    include_corners: bool = False,
    clean_geometry: bool = False,
    occupied: np.ndarray | None = None,
):
    """Break 1px curved arches (and optional corner chamfers) while leaving anchors and chords intact."""
    out = (truth if source is None else source).copy()
    if clean_geometry:
        available = visible.copy() if occupied is None else (visible & (~occupied))
    else:
        available = visible & np.all(out == truth, axis=-1)
    pool = (
        list(candidates_pool)
        if candidates_pool is not None
        else list(
            arc_candidates(
                truth,
                visible,
                lengths=lengths,
                grid=grid,
                include_corners=include_corners,
            )
        )
    )
    if not pool or limit <= 0:
        return out, []
    rng.shuffle(pool)
    selected = []
    ref_arr = out if clean_geometry else truth
    for event in pool:
        check_pts = (*event.all_points(), *event.chord_path, *event.outer_path)
        if not all(available[pt] for pt in check_pts):
            continue
        ink = ref_arr[event.anchor_a]
        use_chord_bg = bool(rng.integers(2) == 0)
        bg_pts = event.chord_path if use_chord_bg else event.outer_path
        fill = [ref_arr[bg_pts[min(i, len(bg_pts) - 1)]] for i in range(event.length)]
        if event.length >= 2 and float(rng.random()) < 0.6:
            fraction = float(rng.uniform(0.65, 0.85))
            faded = [_fade(ink, bg, fraction) for bg in fill]
            if all(px is not None for px in faded):
                fill = faded
        for pt, pixel in zip(event.arc_path, fill, strict=True):
            out[pt] = pixel
        selected.append(event)
        for y, x in (*event.all_points(), *event.chord_path):
            available[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2] = False
        if len(selected) >= limit:
            break
    return out, selected
