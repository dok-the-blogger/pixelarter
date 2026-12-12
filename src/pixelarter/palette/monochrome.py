"""Two fixed roles on an ordinary two-entry palette. No new PXAR codes."""

import re
from collections.abc import Iterable
from dataclasses import replace

import numpy as np
from PIL import Image

from pixelarter.models.pixelart import PixelArtImage
from pixelarter.palette.registry import builtin_palette

MONO_ID = "mono-v1"
BW = builtin_palette(MONO_ID).colors
TRANSPARENT = "transparent"
SCHEMES_KEY = "pixelarter.ink_paper.v1"
Pair = tuple[str, str]  # paper (index 0), ink (index 1)
PRESETS: dict[str, Pair] = {
    "bw": BW,
    "paper": ("#f5e6c8", "#302820"),
    "green": ("#001800", "#33ff66"),
    "amber": ("#180c00", "#ffb000"),
    "blueprint": ("#e8e0ca", "#182c50"),
    "stencil": (TRANSPARENT, "#ffffff"),
}


def _color(value: str) -> str:
    if isinstance(value, str):
        if value.lower() == TRANSPARENT:
            return TRANSPARENT
        if re.fullmatch(r"#?[0-9a-fA-F]{6}", value):
            return "#" + value.lstrip("#").lower()
    raise ValueError("Expected an RGB color (#RRGGBB) or 'transparent'")


def _pair(paper: str, ink: str) -> Pair:
    pair = _color(paper), _color(ink)
    if pair == (TRANSPARENT, TRANSPARENT):
        raise ValueError("Only one of Paper and Ink can be transparent")
    return pair


def _slots(image: PixelArtImage) -> Pair:
    colors = (
        image.palette if image.palette is not None else builtin_palette(image.palette_id).colors
    )
    if len(colors) != 2:
        raise ValueError("1-bit Ink/Paper requires exactly two palette entries")
    return colors[0].lower(), colors[1].lower()


def ink_paper(image: PixelArtImage) -> Pair:
    """Return the active (Paper, Ink) pair, respecting either transparency index."""
    paper, ink = _slots(image)
    if image.transparent_index == 0:
        return TRANSPARENT, ink
    if image.transparent_index == 1:
        return paper, TRANSPARENT
    return paper, ink


def _check_name(name: str) -> None:
    if (
        not isinstance(name, str)
        or not name.strip()
        or name != name.strip()
        or not name.isprintable()
    ):
        raise ValueError("Use a printable scheme name without leading or trailing whitespace")
    if name in PRESETS:
        raise ValueError(f"Reserved 1-bit scheme name: {name!r}")


def saved_schemes(image: PixelArtImage) -> dict[str, Pair]:
    """Read only the optional extension. Ordinary decoding never depends on it."""
    data = image.metadata.get(SCHEMES_KEY, {})
    if not isinstance(data, dict):
        raise ValueError(f"Invalid {SCHEMES_KEY} metadata")
    pairs = {}
    for name, values in data.items():
        _check_name(name)
        if not isinstance(values, list) or len(values) != 2:
            raise ValueError(f"Expected [Paper, Ink] for scheme {name!r}")
        pairs[name] = _pair(*values)
    return pairs


def _apply_pair(image: PixelArtImage, pair: Pair) -> PixelArtImage:
    # Keep the hidden RGB of a transparent slot. It occupies no extra v2 field.
    old = _slots(image)
    colors = tuple(old[i] if c == TRANSPARENT else c for i, c in enumerate(pair))
    builtin = colors == BW
    return replace(
        image,
        palette_mode="builtin" if builtin else "embedded",
        palette_id=MONO_ID if builtin else None,
        palette=None if builtin else list(colors),
        transparent_index=pair.index(TRANSPARENT) if TRANSPARENT in pair else None,
    )


def recolor(
    image: PixelArtImage,
    *,
    paper: str | None = None,
    ink: str | None = None,
    scheme: str | None = None,
    add_schemes: Iterable[tuple[str, str, str]] = (),
) -> PixelArtImage:
    """Share the original index grid. Resolve a named pair first, then apply overrides."""
    current = ink_paper(image)
    additions = list(add_schemes)
    if additions:
        pairs = saved_schemes(image)
        for name, bg, fg in additions:
            _check_name(name)
            if name in pairs:
                raise ValueError(f"Duplicate 1-bit scheme name: {name!r}")
            pairs[name] = _pair(bg, fg)
        data = {name: list(pair) for name, pair in pairs.items()}
        image = replace(image, metadata={**image.metadata, SCHEMES_KEY: data})

    if scheme is not None:
        if scheme in PRESETS:
            current = PRESETS[scheme]
        else:
            try:
                current = saved_schemes(image)[scheme]
            except KeyError as exc:
                raise ValueError(f"Unknown 1-bit scheme: {scheme!r}") from exc
    elif ink is None and paper is None:
        return image

    return _apply_pair(
        image,
        _pair(current[0] if paper is None else paper, current[1] if ink is None else ink),
    )


def from_raster(image: Image.Image, palette_id: str | None = None) -> PixelArtImage:
    """Losslessly assign roles on *new* imports, independent of raster scan order."""
    if palette_id not in (None, MONO_ID):
        raise ValueError("1-bit mode conflicts with a different builtin palette")
    rgba = np.array(image.convert("RGBA"))
    alpha = rgba[:, :, 3]
    if np.any((alpha != 0) & (alpha != 255)):
        raise ValueError("1-bit import cannot represent partial alpha")
    rgba[alpha == 0] = 0
    entries = Image.fromarray(rgba).getcolors(2)
    if entries is None:
        raise ValueError("1-bit import accepts at most two colors including transparency")

    # Transparent paper first, otherwise dark to light with a stable RGB tie-break.
    colors = sorted(
        (c for _, c in entries),
        key=lambda c: (c[3], 2126 * c[0] + 7152 * c[1] + 722 * c[2], c),
    )
    if palette_id and any(c[3] and "#" + bytes(c[:3]).hex() not in BW for c in colors):
        raise ValueError(f"Input contains colors outside builtin palette {palette_id!r}")
    if len(colors) == 1:
        if colors[0][3] and colors[0] != (0, 0, 0, 255):
            colors.insert(0, (0, 0, 0, 255))
        else:
            colors.append((255, 255, 255, 255))
    indices = np.all(rgba == np.asarray(colors[1], dtype=np.uint8), axis=2).astype(np.uint8)
    art = PixelArtImage(image.width, image.height, "builtin", MONO_ID, None, None, indices)
    pair = [("#" + bytes(c[:3]).hex()) if c[3] else TRANSPARENT for c in colors]
    return _apply_pair(art, (pair[0], pair[1]))


def restored_roles(image: PixelArtImage) -> PixelArtImage:
    """Normalize only a freshly projected mono-v1 silhouette, before applying its tint."""
    if image.palette_id == MONO_ID and image.transparent_index == 1:
        # Restoration reserves an unused slot for alpha. A black silhouette therefore
        # arrives as visible zeroes. On a new work the visible silhouette should be Ink.
        return replace(
            image,
            indices=1 - image.indices,
            transparent_index=0,
            palette_mode="embedded",
            palette_id=None,
            palette=[BW[1], BW[0]],
        )
    return image
