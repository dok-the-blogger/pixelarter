import os
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw

from pixelarter.models.pixelart import PixelArtImage
from pixelarter.palette.registry import get_builtin_palette


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Convert #RRGGBB hex string to (R, G, B) tuple."""
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))


def render_preview(
    image: PixelArtImage,
    scale: int | None = None,
    grid: bool = False,
    bg_mode: Literal["transparent", "checker", "solid"] = "transparent",
    bg_color: str | None = None,
) -> Image.Image:
    """
    Renders a PixelArtImage to a PIL Image suitable for viewing or exporting as a preview.

    Args:
        image: The PixelArtImage to render.
        scale: Absolute integer size per cell. None honors the artist’s setting.
        grid: Whether to draw a grid overlay.
        bg_mode: Background compositing mode for transparent pixels.
        bg_color: Hex color string for solid background mode (e.g. '#FF00FF').

    Returns:
        PIL.Image.Image in RGBA or RGB mode.
    """
    scale = image.display_scale(scale)

    colors = (
        get_builtin_palette(image.palette_id) if image.palette_mode == "builtin" else image.palette
    )
    table = np.asarray([(*hex_to_rgb(c), 255) for c in colors], dtype=np.uint8)
    if image.transparent_index is not None:
        table[image.transparent_index] = 0
    img = Image.fromarray(table[image.indices])
    w, h = img.size

    # Apply scaling (nearest neighbor)
    if scale > 1:
        img = img.resize((w * scale, h * scale), resample=Image.Resampling.NEAREST)

    # Background Compositing
    if image.transparent_index is not None and bg_mode != "transparent":
        img = _composite(img, scale, bg_mode, bg_color)

    # Grid Overlay
    if grid and scale > 1:
        # Draw grid lines
        draw = ImageDraw.Draw(img)
        # Choose a grid color with some transparency
        grid_color = (128, 128, 128, 128)

        # Draw vertical lines
        for x in range(0, img.width + 1, scale):
            draw.line([(x, 0), (x, img.height)], fill=grid_color, width=1)
        # Draw horizontal lines
        for y in range(0, img.height + 1, scale):
            draw.line([(0, y), (img.width, y)], fill=grid_color, width=1)

    return img


def _composite(img: Image.Image, scale: int, bg_mode: str, bg_color: str | None) -> Image.Image:
    bg_img = Image.new("RGBA", img.size)
    if bg_mode == "solid":
        if not bg_color:
            bg_color = "#FFFFFF"  # default to white if not provided
        solid_rgb = hex_to_rgb(bg_color)
        bg_img.paste(solid_rgb + (255,), (0, 0, img.width, img.height))
    elif bg_mode == "checker":
        # Draw a checkerboard pattern
        checker_size = max(8, scale)  # Reasonable checker size
        draw = ImageDraw.Draw(bg_img)
        color1 = (200, 200, 200, 255)
        color2 = (255, 255, 255, 255)

        for y in range(0, img.height, checker_size):
            for x in range(0, img.width, checker_size):
                c = color1 if ((x // checker_size) + (y // checker_size)) % 2 == 0 else color2
                draw.rectangle([x, y, x + checker_size - 1, y + checker_size - 1], fill=c)

    # Composite the image over the background
    bg_img.paste(img, (0, 0), img)
    return bg_img


def get_sidecar_path(filepath: str) -> str:
    """
    Generates the sidecar preview path for a given .pixelart file.
    Example: 'sprite.pixelart' -> 'sprite.preview.png'
    """
    base, ext = os.path.splitext(filepath)
    if ext.lower() == ".pixelart":
        return f"{base}.preview.png"
    return f"{filepath}.preview.png"
