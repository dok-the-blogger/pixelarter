"""Read legacy JSON and binary files. All normal saves write PXAR v2."""

import json
from pathlib import Path

import numpy as np

from pixelarter.formats import binary
from pixelarter.models.pixelart import DEFAULT_PIXEL_SIZE, PixelArtImage


def save_pixelart(image: PixelArtImage, filepath: str | Path, *, compression: str = "auto") -> None:
    data = binary.encode(image, compression)
    Path(filepath).write_bytes(data)


def _load_v1(data: bytes) -> PixelArtImage:
    obj = json.loads(data.decode("utf-8-sig"))
    if not isinstance(obj, dict) or obj.get("format") != "pixelart":
        raise ValueError("Not a .pixelart file")
    if obj.get("version") != 1 or obj.get("encoding") != "rows":
        raise ValueError("Expected .pixelart v1 rows")
    try:
        rows = np.asarray(obj["rows"])
        if rows.dtype.kind not in "iu" or (
            rows.size and (rows.min() < 0 or rows.max() > np.iinfo(np.int32).max)
        ):
            raise ValueError("Invalid v1 index type or range")
        return PixelArtImage(
            obj["width"],
            obj["height"],
            obj["palette_mode"],
            obj.get("palette_id"),
            obj.get("palette"),
            obj.get("transparent_index"),
            rows.astype(np.int32),
            obj.get("metadata", {}),
            DEFAULT_PIXEL_SIZE,
        )
    except KeyError as exc:
        raise ValueError(f"Missing v1 field: {exc}") from exc


def read_pixelart(filepath: str | Path) -> tuple[PixelArtImage, dict]:
    """Return storage information separately from the artwork and its metadata."""
    with Path(filepath).open("rb") as stream:
        prefix = stream.read(len(binary.MAGIC))
        if prefix != binary.MAGIC:
            return _load_v1(prefix + stream.read()), {"version": 1, "encoding": "rows"}
        data = prefix + stream.read(binary.MAX_FILE + 1 - len(prefix))
    image = binary.decode(data)
    return image, {
        "version": 2,
        "encoding": "tiles8" if data[6] else "rows",
        "compression": "zlib" if data[5] else "none",
        "bits": data[7],
    }


def load_pixelart(filepath: str | Path) -> PixelArtImage:
    return read_pixelart(filepath)[0]
