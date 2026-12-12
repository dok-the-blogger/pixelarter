"""Turn a near-pixel-art raster into a finished, palette-indexed logical image."""

from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

from pixelarter.formats.pixelart import save_pixelart
from pixelarter.formats.png import hex_to_rgb, rgb_to_hex, unused_slot
from pixelarter.inference.grid import DEFAULT_CELL_METHOD, sample_grid
from pixelarter.models.pixelart import DEFAULT_PIXEL_SIZE, PixelArtImage
from pixelarter.palette.projection import nearest_indices
from pixelarter.palette.registry import get_builtin_palette

DEFAULT_COLORS = 48


def _source_palette(image: Image.Image, pixels: np.ndarray, limit: int) -> np.ndarray:
    """Keep a small source palette exactly, otherwise fit it on the shared cell means."""
    rgba = np.asarray(image.convert("RGBA"))
    visible_rgb = rgba[rgba[:, :, 3] > 0, :3]
    exact = Image.fromarray(visible_rgb.reshape(-1, 1, 3)).getcolors(limit)
    if exact is not None:
        return np.array(sorted(color for _, color in exact), dtype=np.uint8)
    colors = np.unique(pixels, axis=0)
    if len(colors) > limit:
        cells = pixels.astype(np.uint32)
        bins = (cells[:, 0] // 8) * 1024 + (cells[:, 1] // 8) * 32 + cells[:, 2] // 8
        counts = np.bincount(bins, minlength=32768)
        used = counts > 0
        centers = np.column_stack([
            np.bincount(bins, weights=channel, minlength=32768)[used] / counts[used]
            for channel in cells.T
        ])
        if len(centers) > limit:
            from sklearn.cluster import KMeans
            from threadpoolctl import threadpool_limits

            # Weight frequent colors without letting a flat background dominate accents.
            with threadpool_limits(limits=1):
                fit = KMeans(n_clusters=limit, random_state=997, n_init=6, max_iter=200, algorithm="lloyd")
                centers = fit.fit(centers, sample_weight=counts[used]**0.75).cluster_centers_
        colors = np.unique(np.rint(centers).clip(0, 255).astype(np.uint8), axis=0)
    return colors[np.argsort(colors @ [0.2126, 0.7152, 0.0722], kind="stable")]


def restore_image(
    image: Image.Image,
    predict: Callable[[Image.Image], Image.Image],
    *,
    cell_size: int = 1,
    cell_method: str = DEFAULT_CELL_METHOD,
    colors: int = DEFAULT_COLORS,
    palette_id: str | None = None,
    pixel_size: int = DEFAULT_PIXEL_SIZE,
) -> PixelArtImage:
    """Sample the grid, restore its RGB with the supplied model, then index its colors."""
    if type(colors) is not int or not 1 <= colors <= 256:
        raise ValueError("Palette size must be between 1 and 256.")
    sampled, means = sample_grid(image, cell_size, cell_method)
    rgba = np.asarray(means)
    visible = rgba[:, :, 3] > 0
    indices = np.zeros(visible.shape, dtype=np.uint8)
    palette = get_builtin_palette(palette_id) if palette_id is not None else []
    transparent_index = None
    if visible.any():
        limit = colors - int(not visible.all())
        if not limit:
            raise ValueError("Visible and transparent cells need at least two palette entries.")
        if palette_id is not None:
            rgb_palette = np.asarray([hex_to_rgb(c) for c in palette], dtype=np.uint8)
        else:
            rgb_palette = _source_palette(image, rgba[visible, :3], limit)
            palette = [rgb_to_hex(*color) for color in rgb_palette]
        prediction = predict(sampled.convert("RGB"))
        if prediction.mode != "RGB" or prediction.size != sampled.size:
            raise ValueError("Expected an RGB model output on the chosen logical grid.")
        pixels = np.asarray(prediction).reshape(-1, 3)
        flat = indices.ravel()
        for region, slots in nearest_indices(pixels, rgb_palette):
            flat[region] = slots
    if not visible.all():
        if palette_id is not None:
            transparent_index = unused_slot(len(palette), set(indices[visible].tolist()))
        else:
            transparent_index = len(palette)
            palette.append("#000000")
        indices[~visible] = transparent_index
    return PixelArtImage(
        width=sampled.width, height=sampled.height, pixel_size=pixel_size,
        palette_mode="builtin" if palette_id is not None else "embedded", palette_id=palette_id,
        palette=None if palette_id is not None else palette,
        indices=indices, transparent_index=transparent_index,
        metadata={"cell_size": cell_size, "cell_method": cell_method},
    )


def save_restoration(
    art: PixelArtImage, output: Path, *, compression: str = "auto", png_scale: int = 1
) -> None:
    """Publish both supported formats from the same index buffer and palette."""
    suffix = output.suffix.lower()
    if suffix not in {".pixelart", ".png"}:
        raise ValueError("Choose an output ending in .png or .pixelart.")
    with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        if suffix == ".pixelart":
            save_pixelart(art, temporary, compression=compression)
        else:
            colors = get_builtin_palette(art.palette_id) if art.palette_mode == "builtin" else art.palette
            if len(colors) > 256 or art.indices.min() < 0 or art.indices.max() >= len(colors):
                raise ValueError("Indexed PNG requires valid indices into a palette of up to 256 colors.")
            indices = np.asarray(art.indices, dtype=np.uint8)
            image = Image.frombytes("P", (art.width, art.height), indices.tobytes())
            image.putpalette([c for color in colors for c in hex_to_rgb(color)])
            if art.transparent_index is not None:
                image.info["transparency"] = art.transparent_index
            if art.display_scale(png_scale) > 1:
                image = image.resize((art.width * png_scale, art.height * png_scale), Image.Resampling.NEAREST)
            image.save(temporary, format="PNG")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
