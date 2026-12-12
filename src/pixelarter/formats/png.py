import numpy as np
from PIL import Image

from pixelarter.models.pixelart import PixelArtImage
from pixelarter.palette.monochrome import from_raster
from pixelarter.palette.registry import get_builtin_palette
from pixelarter.view.render import render_preview


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Convert #RRGGBB hex string to (R, G, B) tuple."""
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))


def rgb_to_hex(r: int, g: int, b: int) -> str:
    """Convert (R, G, B) tuple to #RRGGBB hex string."""
    return f"#{r:02x}{g:02x}{b:02x}"


def _build_palette_from_image(img: Image.Image) -> tuple[list[str], np.ndarray, int | None]:
    """
    Extract exact unique colors from the image to build an embedded palette.
    Returns (palette_hex_list, indices_array, transparent_index).
    Raises an error if the number of unique colors is too large.
    """
    # Convert image to RGBA to easily handle transparency
    img = img.convert("RGBA")
    data = np.array(img)

    # Flatten array to list of (R, G, B, A) tuples
    pixels = data.reshape(-1, 4)
    pixels_tuples = [tuple(p) for p in pixels]

    unique_pixels = list(dict.fromkeys(pixels_tuples))  # Preserve order, unique

    # Simple limit to prevent massive files or accidental non-pixel-art images
    MAX_COLORS = 256
    if len(unique_pixels) > MAX_COLORS:
        raise ValueError(
            f"Image contains {len(unique_pixels)} unique colors, which exceeds the limit of {MAX_COLORS} "
            f"for automatic embedded palette. This may not be a valid pixel-art image or requires quantization."
        )

    # Build the palette list (ignoring alpha for the hex colors, but we track transparent index)
    palette_hex = []
    transparent_index = None
    color_to_idx = {}

    for idx, (r, g, b, a) in enumerate(unique_pixels):
        if a == 0:
            # We treat any fully transparent pixel as the transparent color
            if transparent_index is None:
                transparent_index = idx
                palette_hex.append(rgb_to_hex(0, 0, 0))  # Store as black for the palette array
            else:
                # If there are multiple transparent colors, we can just map them to the same transparent_index
                pass
            color_to_idx[(r, g, b, a)] = transparent_index
        else:
            palette_hex.append(rgb_to_hex(r, g, b))
            color_to_idx[(r, g, b, a)] = len(palette_hex) - 1

    # Remap image data to indices
    indices_flat = np.array([color_to_idx[p] for p in pixels_tuples], dtype=np.int32)
    indices = indices_flat.reshape(data.shape[0], data.shape[1])

    return palette_hex, indices, transparent_index


def _remap_to_builtin_palette(img: Image.Image, palette_id: str) -> tuple[np.ndarray, int | None]:
    """Exact match. One unused slot may represent fully transparent pixels."""
    colors = get_builtin_palette(palette_id)
    rgba = np.asarray(img.convert("RGBA"))
    visible = rgba[:, :, 3] != 0
    if np.any(visible & (rgba[:, :, 3] != 255)):
        raise ValueError("A builtin palette cannot represent partial alpha")
    indices = np.zeros(visible.shape, dtype=np.int32)
    # Resolve each distinct RGB just once, preserving the registry’s original slots.
    rgb = rgba[visible, :3].astype(np.uint32)
    values, inverse = np.unique(
        rgb @ np.array([65536, 256, 1], dtype=np.uint32), return_inverse=True
    )
    lookup = {int(c[1:], 16): i for i, c in enumerate(colors)}
    try:
        slots = np.array([lookup[value] for value in values], dtype=np.int32)
    except KeyError as exc:
        raise ValueError(f"Input contains colors outside builtin palette {palette_id!r}") from exc
    indices[visible] = slots[inverse]
    transparent = None
    if not visible.all():
        transparent = unused_slot(len(colors), set(slots.tolist()))
        indices[~visible] = transparent
    return indices, transparent


def unused_slot(count: int, used: set[int]) -> int:
    for i in reversed(range(count)):
        if i not in used:
            return i
    raise ValueError("No unused palette slot for transparency. Use an embedded palette.")


def import_from_png(
    filepath: str, palette_id: str | None = None, *, monochrome: bool = False
) -> PixelArtImage:
    """
    Import a PNG image into a PixelArtImage.
    If palette_id is provided, remaps to the builtin palette.
    Otherwise, builds an embedded palette from exact image colors.
    """
    try:
        img = Image.open(filepath)
    except Exception as e:
        raise ValueError(f"Failed to load PNG from {filepath}: {e}") from e

    if monochrome:
        with img:
            return from_raster(img, palette_id)

    width, height = img.size

    if palette_id:
        indices, transparent_index = _remap_to_builtin_palette(img, palette_id)
        return PixelArtImage(
            width=width,
            height=height,
            palette_mode="builtin",
            palette_id=palette_id,
            palette=None,
            transparent_index=transparent_index,
            indices=indices,
        )
    else:
        palette, indices, transparent_index = _build_palette_from_image(img)
        return PixelArtImage(
            width=width,
            height=height,
            palette_mode="embedded",
            palette_id=None,
            palette=palette,
            transparent_index=transparent_index,
            indices=indices,
        )


def export_to_png(image: PixelArtImage, filepath: str, scale: int | None = None) -> None:
    """Render an RGBA PNG at the author's size, or an explicit absolute integer scale."""
    render_preview(image, scale=scale).save(filepath, format="PNG")
