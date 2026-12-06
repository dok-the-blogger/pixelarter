"""Exact RGB projection shared by restoration and reference scoring."""

from collections.abc import Iterator

import numpy as np


def nearest_indices(pixels: np.ndarray, palette: np.ndarray) -> Iterator[tuple[slice, np.ndarray]]:
    """Yield slices and nearest palette slots, resolving ties in palette order."""
    colors = palette.astype(np.int32, copy=False)
    norms = np.sum(colors**2, axis=1, dtype=np.int32)
    chunk = max(1, 1_048_576 // max(1, len(colors)))
    for start in range(0, len(pixels), chunk):
        region = slice(start, start + chunk)
        # The query norm is constant across candidates in squared Euclidean RGB.
        distances = norms - 2 * (pixels[region].astype(np.int32) @ colors.T)
        yield region, np.argmin(distances, axis=1)
