"""Portable, network-free preview of a single two-slot work."""

import base64
import json
from importlib.resources import files

import numpy as np

from pixelarter.models.pixelart import MAX_RENDER_PIXELS, PixelArtImage
from pixelarter.palette.monochrome import PRESETS, ink_paper, saved_schemes


def ink_paper_html(image: PixelArtImage, scale: int | None = None) -> str:
    """Only embed the display data. Keep unrelated metadata and file paths private."""
    scale = image.display_scale(scale)
    if max(image.width, image.height) * scale > 16384:
        raise ValueError("HTML preview exceeds 16384 px per side. Choose a smaller scale.")
    data = {
        "width": image.width,
        "height": image.height,
        "scale": scale,
        "limit": MAX_RENDER_PIXELS,
        "active": ink_paper(image),
        "saved": list(saved_schemes(image).items()),
        "presets": list(PRESETS.items()),
        "mask": base64.b64encode(np.packbits(image.indices)).decode("ascii"),
    }
    # Prevent even a literal closing script tag in a user-provided scheme name.
    payload = json.dumps(data, ensure_ascii=True, separators=(",", ":")).replace("<", r"\u003c")
    template = files("pixelarter.view").joinpath("ink_paper.html").read_text(encoding="utf-8")
    return template.replace("{{WORK}}", payload)
