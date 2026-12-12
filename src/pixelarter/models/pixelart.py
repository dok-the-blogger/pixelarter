from dataclasses import dataclass, field
from re import compile

import numpy as np

from pixelarter.palette.registry import builtin_palette

DEFAULT_PIXEL_SIZE = 2
MAX_PIXEL_SIZE = 65535
MAX_RENDER_PIXELS = 64 * 1024 * 1024
_RGB = compile(r"#[0-9a-fA-F]{6}")


def validate_pixel_size(value: int) -> int:
    if type(value) is not int or not DEFAULT_PIXEL_SIZE <= value <= MAX_PIXEL_SIZE:
        raise ValueError(
            f"pixel_size must be an integer from {DEFAULT_PIXEL_SIZE} to {MAX_PIXEL_SIZE}"
        )
    return value


@dataclass
class PixelArtImage:
    width: int
    height: int
    palette_mode: str
    palette_id: str | None
    palette: list[str] | None
    transparent_index: int | None
    indices: np.ndarray
    metadata: dict = field(default_factory=dict)
    # The artist's intended display size is independent of the source sampling grid.
    pixel_size: int = DEFAULT_PIXEL_SIZE

    def __post_init__(self):
        self.validate()

    def validate(self) -> None:
        validate_pixel_size(self.pixel_size)
        if any(type(n) is not int or n < 1 for n in (self.width, self.height)):
            raise ValueError("Logical dimensions must be positive integers")
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be an object")
        if self.indices.shape != (self.height, self.width) or self.indices.dtype.kind not in "iu":
            raise ValueError("Expected a height × width grid of integer indices")
        count = self._palette_size()
        if self.indices.min() < 0 or self.indices.max() >= count:
            raise ValueError("Index outside the palette")
        index = self.transparent_index
        if index is not None and (type(index) is not int or not 0 <= index < count):
            raise ValueError("transparent_index outside the palette")

    def _palette_size(self) -> int:
        if self.palette_mode == "builtin":
            if not isinstance(self.palette_id, str) or self.palette is not None:
                raise ValueError("Expected only a palette_id for builtin mode")
            count = len(builtin_palette(self.palette_id).colors)
        elif self.palette_mode == "embedded":
            if (
                not isinstance(self.palette, list)
                or not self.palette
                or self.palette_id is not None
            ):
                raise ValueError("Expected only a non-empty palette for embedded mode")
            if any(not isinstance(c, str) or not _RGB.fullmatch(c) for c in self.palette):
                raise ValueError("Expected #RRGGBB colors")
            count = len(self.palette)
        else:
            raise ValueError(f"Unknown palette_mode: {self.palette_mode!r}")
        return count

    def display_scale(self, scale: int | None = None) -> int:
        scale = validate_pixel_size(self.pixel_size) if scale is None else scale
        if type(scale) is not int or scale < 1:
            raise ValueError("Scale must be a positive integer")
        if self.width * self.height * scale**2 > MAX_RENDER_PIXELS:
            raise ValueError("Preview exceeds 64 Mi pixels. Choose a smaller integer scale.")
        return scale
