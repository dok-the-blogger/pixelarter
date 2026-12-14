"""Batch geometry on CPU. All positions are relative to the supervised centres."""

from dataclasses import replace
from functools import lru_cache

import numpy as np

from ..data.pseudo_pixelart import _pack_rgb
from ..data.strokes import candidates


def batch_candidates(rgb, visible, *, bridge=False, lengths=None):
    """Evaluate the unchanged single-image detector once per batch.

    Six invisible rows also isolate the longest three-dot test (two strides of 3).
    Keeping the per-image enumeration order makes deterministic shuffles possible.
    """
    n, h, w = visible.shape
    stride = h + 6
    canvas = np.zeros((n, stride, w, 3), dtype=np.uint8)
    valid = np.zeros((n, stride, w), dtype=bool)
    canvas[:, :h] = rgb
    valid[:, :h] = visible
    grouped = [[] for _ in range(n)]
    for item in candidates(
        canvas.reshape(-1, w, 3), valid.reshape(-1, w), bridge=bridge, lengths=lengths
    ):
        i, y = divmod(item.y, stride)
        grouped[i].append(replace(item, y=y))
    return grouped


@lru_cache(maxsize=1)
def _cuts():
    """Index the eight-neighbour ring by its bitset. Without the centre
    four-connected neighbours form a cycle. Each retained arc must touch
    at least one cardinal position to be part of the original component.
    """
    table = np.zeros(256, dtype=bool)
    for bits in range(256):
        ring = [(bits >> i) & 1 for i in range(8)]
        if not all(ring):
            first = ring.index(0)
            groups, touched = 0, False
            for k in range(first + 1, first + 9):
                if not ring[k % 8]:
                    groups += int(touched)
                    touched = False
                elif k % 2 == 0:
                    touched = True
            table[bits] = groups >= 2
    return table


def local_masks(rgb, visible):
    """N,H,W masks. Test only complete, visible 3x3 neighbourhoods."""
    n, h, w = visible.shape
    keys = _pack_rgb(rgb.reshape(-1, w, 3)).reshape(n, h, w)
    view = np.lib.stride_tricks.sliding_window_view(keys, (3, 3), axis=(1, 2))
    valid = np.lib.stride_tricks.sliding_window_view(visible, (3, 3), axis=(1, 2)).all((-1, -2))
    ring = [
        view[..., y, x] for y, x in ((0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0), (0, 0))
    ]
    same = [a == view[..., 1, 1] for a in ring]
    degree = sum(same[::2])
    cuts = _cuts()[sum(a.astype(np.uint8) << i for i, a in enumerate(same))]
    crossbar = np.zeros_like(valid)
    pocket = np.zeros_like(valid)
    for i in range(0, 8, 2):
        across = (i + 4) % 8
        matching = ring[i - 2] == ring[(i + 2) % 8]
        pocket |= same[i] & matching & (ring[i - 2] == ring[across])
        if i < 4:
            crossbar |= (
                same[i]
                & same[across]
                & matching
                & (same[i - 1] | same[i + 1])
                & (same[across - 1] | same[across + 1])
            )
    # In an X, the four corners remain 8-connected iff at least three
    # cardinal positions connect successive pairs of corners.
    # An H also has four matching corners. Count its crossbar once.
    bar = cuts & (degree == 2) & crossbar
    rules = {
        "junction": cuts & (degree >= 3),
        "crossbar": bar,
        "pocket": (degree == 1) & pocket,
        "diagonal": ~bar & (degree <= 2) & np.logical_and.reduce(same[1::2]),
    }
    return {name: np.pad(mask & valid, ((0, 0), (1, 1), (1, 1))) for name, mask in rules.items()}


def protection_sources(truth, visible):
    result = local_masks(truth, visible)
    for name in ("dashed", "dotted", "parallel"):
        result[name] = np.zeros_like(visible)
    for i, routes in enumerate(batch_candidates(truth, visible, bridge=True, lengths=(1, 2))):
        for event in routes:
            for y, x in event.path():
                result[event.kind][i, y, x] = True
    return result
