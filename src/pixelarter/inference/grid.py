"""Sample a raster on a chosen square-pixel grid before RGB restoration."""

import numpy as np
from PIL import Image

DEFAULT_CELL_METHOD = "medoid"
CELL_METHODS = (DEFAULT_CELL_METHOD, "mean")


def _medoid(rgb: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Select an observed RGB minimizing the sum of Euclidean distances."""
    # The input is already in centre-first, then raster order. Aggregate repeated
    # colors without losing their weight or their place in the tie-break.
    colors, first, inverse = np.unique(rgb, axis=0, return_index=True, return_inverse=True)
    if len(colors) == 1:
        return colors[0]
    masses = np.bincount(inverse.ravel(), weights=weights, minlength=len(colors))
    points = colors.astype(np.float64)
    scores = np.empty(len(points))
    # Bound the candidate-by-sample temporary for large cells.
    batch = max(1, 65536 // len(points))
    for start in range(0, len(points), batch):
        delta = points[start:start + batch, None] - points
        distances = np.sqrt(np.einsum("...c,...c->...", delta, delta))
        scores[start:start + batch] = np.sum(distances * masses, axis=1)
    tied = np.flatnonzero(np.isclose(scores, scores.min(), rtol=1e-14, atol=0))
    return colors[tied[np.argmin(first[tied])]]


def sample_grid(
    image: Image.Image, cell_size: int, method: str = DEFAULT_CELL_METHOD
) -> tuple[Image.Image, Image.Image]:
    """Return the model input and the common mean-color palette source, both RGBA.

    The grid starts at the top left. A partial edge cell uses only its real samples.
    Half or more alpha coverage makes a cell visible. Hidden RGB never votes.
    """
    if type(cell_size) is not int or cell_size < 1:
        raise ValueError("Cell size must be a positive integer.")
    if method not in CELL_METHODS:
        raise ValueError(f"Unknown cell method {method!r}. Choose from {CELL_METHODS}.")
    rgba = np.array(image.convert("RGBA"))
    if cell_size == 1:
        visible = rgba[:, :, 3] >= 128
        rgba[~visible] = 0
        rgba[:, :, 3] = visible.astype(np.uint8) * 255
        native = Image.fromarray(rgba)
        return native, native

    height, width = rgba.shape[:2]
    ys = range(0, height, cell_size)
    xs = range(0, width, cell_size)
    means = np.zeros((len(ys), len(xs), 4), dtype=np.uint8)
    samples = means if method == "mean" else np.zeros_like(means)
    orders = {}
    for row, top in enumerate(ys):
        for col, left in enumerate(xs):
            block = rgba[top:top + cell_size, left:left + cell_size]
            h, w = block.shape[:2]
            pixels = block.reshape(-1, 4)
            alpha = pixels[:, 3].astype(np.float64)
            if 2 * alpha.sum() < 255 * len(pixels):
                continue
            rgb = pixels[:, :3]
            mean = np.floor(np.average(rgb, axis=0, weights=alpha) + 0.5)
            means[row, col] = (*mean, 255)
            if method == "medoid":
                if (h, w) not in orders:
                    y, x = np.indices((h, w))
                    distance = (2 * y - h + 1)**2 + (2 * x - w + 1)**2
                    orders[h, w] = np.argsort(distance.ravel(), kind="stable")
                order = orders[h, w]
                visible = order[alpha[order] > 0]
                samples[row, col] = (*_medoid(rgb[visible], alpha[visible]), 255)
    return Image.fromarray(samples), Image.fromarray(means)
