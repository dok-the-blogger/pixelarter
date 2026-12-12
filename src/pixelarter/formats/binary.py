"""PXAR v2. See docs/pixelart_format.md for the byte layout."""

import json
import struct
import zlib

import numpy as np

from pixelarter.models.pixelart import PixelArtImage, validate_pixel_size
from pixelarter.palette.registry import builtin_palette

MAGIC = b"PXAR"
HEADER = struct.Struct("<4sBBBBIIHHHHI")
CRC = struct.Struct("<I")
OPAQUE = 0xFFFF
MAX_CELLS = 16 * 1024 * 1024
MAX_METADATA = 1024 * 1024
MAX_FILE = 36 * 1024 * 1024
_CHUNK = 65536  # A multiple of eight, so chunk boundaries always land on whole bytes.


def _check_size(w: int, h: int, count: int, meta_size: int) -> None:
    if not 1 <= w * h <= MAX_CELLS or not 1 <= count <= 65535:
        raise ValueError("Invalid v2 grid or palette size")
    if meta_size > MAX_METADATA:
        raise ValueError("v2 metadata exceeds 1 MiB")


def _transfer_tiles(grid: np.ndarray, stream: np.ndarray, *, decode: bool) -> None:
    """Copy between row-major and clipped 8x8 order without padding or a permutation table."""
    h, w = grid.shape
    full_width = w // 8 * 8
    full_height = h // 8 * 8
    for y, bands, height in ((0, h // 8, 8), (full_height, 1, h % 8)):
        if not bands or not height:
            continue
        end = y + bands * height
        rows = grid[y:end].reshape(bands, height, w)
        linear = stream[y * w : end * w].reshape(bands, height * w)
        split = full_width * height
        tiles = rows[:, :, :full_width].reshape(bands, height, w // 8, 8).swapaxes(1, 2)
        edge = rows[:, :, full_width:]
        for matrix, packed in ((tiles, linear[:, :split]), (edge, linear[:, split:])):
            if decode:
                matrix[...] = packed.reshape(matrix.shape)
            else:
                packed.reshape(matrix.shape)[...] = matrix


def _pack(values: np.ndarray, bits: int) -> bytes:
    if bits == 8:
        return values.astype(np.uint8, copy=False).tobytes()
    shifts = np.arange(bits, dtype=np.uint16)[::-1]
    out = bytearray()
    for start in range(0, values.size, _CHUNK):
        group = values[start : start + _CHUNK].astype(np.uint16, copy=False)
        out.extend(np.packbits((group[:, None] >> shifts) & 1).tobytes())
    return bytes(out)


def _unpack(raw: bytes, size: int, bits: int) -> np.ndarray:
    if bits == 8:
        return np.frombuffer(raw, dtype=np.uint8).astype(np.int32)
    pad = (-size * bits) % 8
    if raw[-1] & ((1 << pad) - 1):
        raise ValueError("Nonzero v2 padding bits")
    result = np.empty(size, dtype=np.int32)
    weights = 1 << np.arange(bits, dtype=np.int32)[::-1]
    packed = np.frombuffer(raw, dtype=np.uint8)
    for start in range(0, size, _CHUNK):
        group = result[start : start + _CHUNK]
        offset = start * bits // 8
        n = group.size * bits
        binary = np.unpackbits(packed[offset : offset + (n + 7) // 8], count=n)
        group[:] = binary.reshape(-1, bits) @ weights
    return result


def _payload(indices: np.ndarray, bits: int, compression: str) -> tuple[int, int, bytes]:
    if compression not in ("none", "auto", "zlib"):
        raise ValueError("Expected compression auto, none or zlib")
    raw = _pack(indices.ravel(), bits)
    if compression == "none":
        return 0, 0, raw
    candidates = [(0, 0, raw)] if compression == "auto" else []
    candidates.append((1, 0, zlib.compress(raw)))
    if indices.shape[0] > 1 and indices.shape[1] > 8:
        stream = np.empty(indices.size, dtype=np.uint16)
        _transfer_tiles(indices, stream, decode=False)
        candidates.append((1, 1, zlib.compress(_pack(stream, bits))))
    return min(candidates, key=lambda item: len(item[2]))


def encode(image: PixelArtImage, compression: str = "auto") -> bytes:
    image.validate()
    if image.palette_mode == "builtin":
        palette = builtin_palette(image.palette_id)
        code, count, rgb = palette.code, len(palette.colors), b""
    else:
        code, count = 0, len(image.palette)
        rgb = bytes.fromhex("".join(color[1:] for color in image.palette))
    metadata = b""
    if image.metadata:
        metadata = json.dumps(
            image.metadata, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode("utf-8")
    _check_size(image.width, image.height, count, len(metadata))
    bits = max(1, (count - 1).bit_length())
    method, layout, payload = _payload(image.indices, bits, compression)
    header = HEADER.pack(
        MAGIC,
        2,
        method,
        layout,
        bits,
        image.width,
        image.height,
        image.pixel_size,
        code,
        count,
        OPAQUE if image.transparent_index is None else image.transparent_index,
        len(metadata),
    )
    body = header + rgb + metadata + payload
    return body + CRC.pack(zlib.crc32(body))


def _inflate(data: bytes, expected: int) -> bytes:
    stream = zlib.decompressobj()
    try:
        raw = stream.decompress(data, expected + 1)
    except zlib.error as exc:
        raise ValueError("Invalid zlib stream") from exc
    if len(raw) != expected or not stream.eof or stream.unused_data or stream.unconsumed_tail:
        raise ValueError("Incorrect v2 compressed length or trailing data")
    return raw


def _restore_grid(stream: np.ndarray, h: int, w: int, layout: int) -> np.ndarray:
    if not layout:
        return stream.reshape(h, w)
    grid = np.empty((h, w), dtype=np.int32)
    _transfer_tiles(grid, stream, decode=True)
    return grid


def _read_palette(data: bytes, code: int, count: int) -> tuple[str | None, list[str] | None, int]:
    offset = HEADER.size
    if code:
        palette = builtin_palette(code)
        if count != len(palette.colors):
            raise ValueError("Incorrect builtin palette length")
        key, colors = palette.key, None
    else:
        end = offset + count * 3
        if end > len(data) - CRC.size:
            raise ValueError("Truncated RGB table")
        colors = ["#" + data[i : i + 3].hex() for i in range(offset, end, 3)]
        key, offset = None, end
    return key, colors, offset


def _reject_constant(value: str):
    raise ValueError(f"Invalid JSON constant: {value}")


def decode(data: bytes) -> PixelArtImage:
    if not HEADER.size + CRC.size < len(data) <= MAX_FILE:
        raise ValueError("Invalid v2 file size")
    magic, version, method, layout, bits, w, h, scale, code, count, trans, n = HEADER.unpack_from(
        data
    )
    if magic != MAGIC or version != 2 or method > 1 or layout > 1:
        raise ValueError("Unknown v2 header, compression or layout")
    _check_size(w, h, count, n)
    validate_pixel_size(scale)
    if bits != max(1, (count - 1).bit_length()) or (trans != OPAQUE and trans >= count):
        raise ValueError("Invalid v2 bit width or transparent index")
    if zlib.crc32(memoryview(data)[: -CRC.size]) != CRC.unpack_from(data, len(data) - CRC.size)[0]:
        raise ValueError("v2 CRC32 mismatch")
    key, colors, offset = _read_palette(data, code, count)
    if offset + n >= len(data) - CRC.size:
        raise ValueError("Truncated v2 metadata or indices")
    metadata = {}
    if n:
        try:
            metadata = json.loads(
                data[offset : offset + n].decode("utf-8"), parse_constant=_reject_constant
            )
        except RecursionError as exc:
            raise ValueError("Metadata is nested too deeply") from exc
    payload = data[offset + n : -CRC.size]
    expected = (w * h * bits + 7) // 8
    raw = _inflate(payload, expected) if method else payload
    if len(raw) != expected:
        raise ValueError("Wrong number of v2 index bytes")
    stream = _unpack(raw, w * h, bits)
    grid = _restore_grid(stream, h, w, layout)
    return PixelArtImage(
        w,
        h,
        "builtin" if code else "embedded",
        key,
        colors,
        None if trans == OPAQUE else trans,
        grid,
        metadata,
        scale,
    )
