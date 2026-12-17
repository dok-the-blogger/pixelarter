"""Selective corruption of 1px runs and intentional gaps on the logical pixel grid."""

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


def _parallel(keys, interior, degree, dy, dx, ahead):
    # Two parallel 1px strands sharing an intact one-cell channel.
    strand = interior & (degree == 2)
    for sign in (-1, 1):
        strand &= _shift(keys, sign * dx, -sign * dy) == keys
    channel = ahead(keys, 1)
    parallel = strand & ahead(strand, 2) & (ahead(keys, 2) == keys) & (channel != keys)
    for sign in (-1, 1):
        parallel &= _shift(channel, sign * dx, -sign * dy) == channel
    for y, x in zip(*np.nonzero(parallel), strict=True):
        yield Stroke(int(y), int(x), dy, dx, 1, "parallel")


def _direction_candidates(keys, interior, degree, dy, dx, bridge, lengths):
    """Use existing RGB runs only. A diagonal already connects corner-touching cells."""

    def ahead(arr, step):
        return _shift(arr, dy * step, dx * step)

    a = _shift(keys, -dx, dy)
    b = _shift(keys, dx, -dy)
    same_sides = a == b
    on_background = a == keys
    prev = ahead(keys, -1) == keys
    nxt = ahead(keys, 1) == keys
    # No same-color support off the axis (thick lines, crossings, checkerboards).
    thin = interior & (degree == prev.astype(np.uint8) + nxt)
    dashed = thin & prev & ahead(interior, -1)
    ends = thin & nxt & ahead(interior, 1)
    if bridge and (dy == 0 or dx == 0) and 1 in lengths:
        yield from _parallel(keys, interior, degree, dy, dx, ahead)
    for length in lengths:
        step = length + 1
        same = ahead(keys, step) == keys
        if bridge:
            # Require two collinear segments or a genuine rhythm of at least three dots.
            pair = dashed & ahead(ends, step)
            dot = thin & (degree == 0)
            repeated = (ahead(dot, -step) & (ahead(keys, -step) == keys)) | (
                ahead(dot, 2 * step) & (ahead(keys, 2 * step) == keys)
            )
            dotted = dot & ahead(dot, step) & repeated
            viable = (pair | dotted) & same
            for k in range(1, step):
                # Only close gaps in a homogeneous background, never across an edge.
                viable &= ahead(interior, k) & (ahead(keys, k) != keys)
                viable &= ahead(same_sides & on_background, k)
                viable &= ahead(keys, k) == ahead(keys, 1)
        else:
            viable = dashed & ahead(ends, step) & same
            inside = ahead(same_sides, 1)
            for k in range(1, step):
                viable &= ahead(thin, k) & (ahead(keys, k) == keys)
                viable &= ahead(same_sides, k) == inside
        if bridge:
            yield from _events(viable & dotted, dy, dx, length, "dotted")
            yield from _events(viable & pair, dy, dx, length, "dashed")
        else:
            yield from _events(viable & inside, dy, dx, length, "interior")
            yield from _events(viable & ~inside, dy, dx, length, "boundary")


def _events(mask, dy, dx, length, kind):
    for y, x in zip(*np.nonzero(mask), strict=True):
        yield Stroke(int(y), int(x), dy, dx, length, kind)


def candidates(rgb, valid, *, bridge, lengths=None):
    """Yield thin straight runs in four orientations, excluding invalid neighborhoods."""
    if lengths is None:
        lengths = (1, 2) if bridge else (1, 2, 3, 4, 5)
    keys = _pack_rgb(rgb)
    interior = _interior(valid)
    degree = np.zeros_like(keys, dtype=np.uint8)
    for dy, dx in _DIRECTIONS:
        degree += _shift(keys, dy, dx) == keys
        degree += _shift(keys, -dy, -dx) == keys
    for dy, dx in _DIRECTIONS:
        yield from _direction_candidates(keys, interior, degree, dy, dx, bridge, lengths)


def protected_openings(rgb, visible, *, lengths=(1, 2, 3, 4, 5)):
    """Yield natural protected openings (dotted/dashed rhythms, parallel channels, boundary voids)."""
    yield from candidates(rgb, visible, bridge=True, lengths=lengths)
    multi_lengths = tuple(n for n in lengths if n >= 2)
    if not multi_lengths:
        return
    keys = _pack_rgb(rgb)
    valid = _interior(visible)
    degree = np.zeros(keys.shape, dtype=np.uint8)
    for dy, dx in _DIRECTIONS:
        for sign in (-1, 1):
            degree += keys == _shift(keys, sign * dy, sign * dx)

    for dy, dx in _DIRECTIONS:

        def ahead(arr, n, dy=dy, dx=dx):
            return _shift(arr, n * dy, n * dx)

        a = _shift(keys, -dx, dy)
        b = _shift(keys, dx, -dy)
        rail = valid & (keys == a) & (keys == b) & (degree == 2)
        ends = valid & (degree == 1)
        start = ends & ahead(valid, -1) & (ahead(keys, -1) == keys)
        end = ends & ahead(valid, 1) & (ahead(keys, 1) == keys)
        for length in multi_lengths:
            stop = length + 1
            same = ahead(keys, stop) == keys
            boundary = start & same & ahead(end, stop)
            parallel = rail & same & ahead(rail, stop) & (dy * dx == 0)
            left, right = boundary.copy(), boundary.copy()
            for i in range(1, stop):
                centre = ahead(keys, i)
                good = ahead(valid, i) & (centre != keys)
                one, two = ahead(a, i), ahead(b, i)
                left &= good & (centre == one) & (one != two) & (two != keys)
                right &= good & (centre == two) & (one != two) & (one != keys)
                parallel &= good & (one == two) & (one == centre) & (centre == ahead(keys, 1))
            for mask, kind in ((left | right, "boundary"), (parallel, "parallel")):
                yield from _events(mask, dy, dx, length, kind)


def _fade(ink, background, fraction):
    blended = np.rint(ink * (1 - fraction) + background * fraction).astype(np.uint8)
    # Adjacent RGB codes can have no representable intermediate shade.
    if np.array_equal(blended, ink) or np.array_equal(blended, background):
        return None
    return blended


def corrupt_strokes(truth, visible, *, bridge, rng, limit, source=None, lengths=None):
    """Return a new RGB input and disjoint events. Leave existing damage untouched."""
    out = (truth if source is None else source).copy()
    available = visible & np.all(out == truth, axis=-1)
    pool = list(candidates(truth, visible, bridge=bridge, lengths=lengths))
    if not pool or limit <= 0:
        return out, []
    rng.shuffle(pool)
    selected = []
    for event in pool:
        line = event.path()
        if not all(available[point] for point in line):
            continue
        side = int(rng.integers(2))
        ink = truth[line[0]]
        fill = [ink] * event.length
        if not bridge:
            fill = [truth[event.sides(k)[side]] for k in range(1, event.length + 1)]
            if event.kind == "interior" and event.length > 2:
                fraction = rng.uniform(0.65, 0.85)
                fill = [_fade(ink, bg, fraction) for bg in fill]
                if any(pixel is None for pixel in fill):
                    continue
        for point, pixel in zip(line[1:-1], fill, strict=True):
            out[point] = pixel
        selected.append(event)
        for y, x in line:
            available[y - 1 : y + 2, x - 1 : x + 2] = False
        if len(selected) >= limit:
            break
    return out, selected


@dataclass(frozen=True)
class ArcStroke:
    """A thin 1px curved arch with two intact anchors, an offset apex, and a clear chord."""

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


def _degree_8(keys: np.ndarray) -> np.ndarray:
    degree = np.zeros(keys.shape, dtype=np.uint8)
    for dy, dx in _DIRECTIONS:
        degree += _shift(keys, dy, dx) == keys
        degree += _shift(keys, -dy, -dx) == keys
    return degree


def protected_line_tips(rgb, visible, *, length: int = 3):
    """Yield free 1px stroke endpoints pointing into open background with no opposing anchor."""
    if length < 1:
        return
    keys = _pack_rgb(rgb)
    interior = _interior(visible)
    degree = _degree_8(keys)
    all_dirs = _DIRECTIONS + tuple((-dy, -dx) for dy, dx in _DIRECTIONS)
    for dy, dx in all_dirs:

        def ahead(arr, step, dy=dy, dx=dx):
            return _shift(arr, dy * step, dx * step)

        side_a = _shift(keys, -dx, dy)
        side_b = _shift(keys, dx, -dy)
        # Tip has degree 1 and its unique neighbor is an interior stroke pixel (degree >= 2).
        tip = interior & (degree == 1)
        prev_same = ahead(interior, -1) & (ahead(keys, -1) == keys) & (ahead(degree, -1) >= 2)
        viable = tip & prev_same
        bg = ahead(keys, 1)
        viable &= bg != keys
        for k in range(1, length + 1):
            viable &= ahead(interior, k) & (ahead(keys, k) == bg)
        # Reject if any same-color pixel appears in the forward cone (k=1..length+1 and sides).
        for k in range(1, length + 2):
            viable &= ahead(keys, k) != keys
            viable &= ahead(side_a, k) != keys
            viable &= ahead(side_b, k) != keys
        yield from _events(viable, dy, dx, length, "line_tip")


def arc_candidates(rgb, visible, *, lengths=(1, 2, 3)):
    """Yield 1px curved arches in four orientations (top/bottom/left/right) with clear chords."""
    keys = _pack_rgb(rgb)
    interior = _interior(visible)
    degree = _degree_8(keys)

    for dy, dx in ((0, 1), (1, 0)):
        for sign in (-1, 1):
            ny, nx = sign * dx, -sign * dy
            for length in lengths:
                if length < 1:
                    continue
                step = length + 1
                anchor_b_y = dy * step
                anchor_b_x = dx * step
                viable = (
                    interior
                    & _shift(interior, anchor_b_y, anchor_b_x)
                    & (_shift(keys, anchor_b_y, anchor_b_x) == keys)
                )
                for k in range(1, step):
                    cy, cx = dy * k, dx * k
                    ay, ax = cy + ny, cx + nx
                    oy, ox = cy + 2 * ny, cx + 2 * nx
                    # Apex is a genuine thin 1px arch (degree == 2), while chord & outer are non-ink.
                    viable &= _shift(interior, ay, ax)
                    viable &= _shift(keys, ay, ax) == keys
                    viable &= _shift(degree, ay, ax) == 2
                    viable &= _shift(interior, cy, cx) & (_shift(keys, cy, cx) != keys)
                    viable &= _shift(interior, oy, ox) & (_shift(keys, oy, ox) != keys)
                for y, x in zip(*np.nonzero(viable), strict=True):
                    yi, xi = int(y), int(x)
                    anchor_a = (yi, xi)
                    anchor_b = (yi + anchor_b_y, xi + anchor_b_x)
                    arc_path = tuple((yi + dy * k + ny, xi + dx * k + nx) for k in range(1, step))
                    chord_path = tuple((yi + dy * k, xi + dx * k) for k in range(1, step))
                    outer_path = tuple(
                        (yi + dy * k + 2 * ny, xi + dx * k + 2 * nx) for k in range(1, step)
                    )
                    yield ArcStroke(
                        anchor_a=anchor_a,
                        anchor_b=anchor_b,
                        arc_path=arc_path,
                        chord_path=chord_path,
                        outer_path=outer_path,
                    )


def corrupt_arcs(truth, visible, *, rng, limit, source=None, lengths=(1, 2, 3)):
    """Break 1px curved arches at their apex while leaving anchors and chords intact."""
    out = (truth if source is None else source).copy()
    available = visible & np.all(out == truth, axis=-1)
    pool = list(arc_candidates(truth, visible, lengths=lengths))
    if not pool or limit <= 0:
        return out, []
    rng.shuffle(pool)
    selected = []
    for event in pool:
        check_pts = (*event.all_points(), *event.chord_path, *event.outer_path)
        if not all(available[pt] for pt in check_pts):
            continue
        ink = truth[event.anchor_a]
        use_chord_bg = bool(rng.integers(2) == 0)
        bg_pts = event.chord_path if use_chord_bg else event.outer_path
        fill = [truth[pt] for pt in bg_pts]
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
