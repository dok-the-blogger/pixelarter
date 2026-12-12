"""Compatibility, wire format and display checks for the v2 writer and both readers."""

import hashlib
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pixelarter import cli
from pixelarter.formats.binary import decode, encode
from pixelarter.formats.pixelart import load_pixelart, read_pixelart, save_pixelart
from pixelarter.formats.png import export_to_png, import_from_png
from pixelarter.inference.restoration import restore_image, save_restoration
from pixelarter.models.pixelart import PixelArtImage
from pixelarter.palette.registry import PALETTES, builtin_palette
from pixelarter.view.render import render_preview

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["pixelarter", *map(str, args)])
    cli.main()


def crc(body):
    return body + struct.pack("<I", zlib.crc32(body))


def builtin(key, rows, scale=2):
    return PixelArtImage(
        rows.shape[1], rows.shape[0], "builtin", key, None, None, rows, pixel_size=scale
    )


def test_stable_registry():
    # A changed code or RGB order would silently recolor existing binary files.
    frozen = [builtin_palette(i) for i in range(1, 12)]
    data = "".join(f"{p.code}/{p.key}/{''.join(p.colors)}" for p in frozen)
    assert (
        hashlib.sha256(data.encode()).hexdigest()
        == "3bd543a7bca7248d1e9acce7e6ef34cacb752730645574aa375791aca0332e59"
    )
    assert len({p.code for p in PALETTES}) == len({p.key for p in PALETTES}) == len(PALETTES)
    assert all(0 < p.code <= 65535 and builtin_palette(p.key) == p for p in PALETTES)


@pytest.mark.parametrize("palette", PALETTES, ids=lambda p: p.key)
def test_all_builtin_slots_and_exact_import(palette, tmp_path):
    grid = np.arange(len(palette.colors)).reshape(1, -1)
    art = builtin(palette.key, grid, 3)
    raw = encode(art, "none")
    assert raw[:5] == b"PXAR\x02"
    assert int.from_bytes(raw[18:20], "little") == palette.code
    assert len(raw) == 32 + (grid.size * raw[7] + 7) // 8
    other = decode(raw)
    assert other.palette_id == art.palette_id and other.palette is None and other.pixel_size == 3
    np.testing.assert_array_equal(other.indices, grid)
    png = tmp_path / "colors.png"
    export_to_png(other, png, scale=1)
    np.testing.assert_array_equal(import_from_png(png, palette.key).indices, grid)


def test_reference_stream_and_cross_row_padding():
    # Independent vector: two rows of 3 nibbles, packed across the row boundary.
    image = builtin("pxa-16-v1", np.array([[0, 15, 1], [2, 3, 4]]))
    header = bytes.fromhex("50584152 02000004 03000000 02000000 0200 0100 1000 ffff 00000000")
    assert encode(image) == crc(header + bytes.fromhex("0f1234"))
    grid = np.arange(64).reshape(8, 8)
    assert len(encode(builtin("pxa-16-v1", grid % 16), "none")) == 64
    assert len(encode(builtin("pxa-32-v1", grid % 32), "none")) == 72


@pytest.mark.parametrize(
    "count", [1, 2, 3, 5, 16, 17, 48, 65, 256, 257, 513, 1025, 2049, 4097, 8193, 16385, 65535]
)
def test_packing_across_chunks(count):
    rng = np.random.default_rng(count)
    grid = rng.integers(0, count, (257, 259), dtype=np.int32)
    grid[0, 0] = count - 1
    colors = ["#ef1133"] * count  # Repeated slots have distinct identities.
    art = PixelArtImage(259, 257, "embedded", None, colors, count - 1, grid, {"artist": "ДОК"}, 7)
    payload = encode(art, "none")
    bits = max(1, (count - 1).bit_length())
    assert payload[7] == bits
    assert payload[28:31] == bytes.fromhex("ef1133")
    expected = 32 + count * 3 + len('{"artist":"ДОК"}'.encode()) + (grid.size * bits + 7) // 8
    assert len(payload) == expected
    other = decode(payload)
    np.testing.assert_array_equal(other.indices, grid)
    assert other.palette == colors and other.transparent_index == count - 1
    assert other.metadata == art.metadata and other.pixel_size == 7


@pytest.mark.parametrize(("h", "w"), [(1, 1), (15, 1), (2, 37), (17, 16), (16, 17), (21, 27)])
def test_independent_clipped_tile_vectors(h, w):
    values = np.arange(w * h).reshape(h, w) % 32
    ordered = [
        int(v)
        for y in range(0, h, 8)
        for x in range(0, w, 8)
        for v in values[y : y + 8, x : x + 8].flat
    ]
    binary = "".join(f"{v:05b}" for v in ordered)
    binary += "0" * (-len(binary) % 8)
    raw = int(binary, 2).to_bytes(len(binary) // 8, "big")
    for compressed in [False, True]:
        header = struct.pack("<4sBBBBIIHHHHI", b"PXAR", 2, compressed, 1, 5, w, h, 3, 2, 32, 0, 0)
        art = decode(crc(header + (zlib.compress(raw) if compressed else raw)))
        np.testing.assert_array_equal(art.indices, values)
        assert art.transparent_index == 0


def test_automatic_layout_and_compression():
    rng = np.random.default_rng(12)
    tiles = rng.integers(0, 16, size=(6, 8, 8))
    ids = rng.integers(0, 6, size=(10, 9))
    grid = tiles[ids].transpose(0, 2, 1, 3).reshape(80, 72)[:-3, :-1]
    art = builtin("pxa-16-v1", grid)
    raw = encode(art, "none")
    auto = encode(art)
    assert raw[5:7] == bytes([0, 0]) and auto[5:7] == bytes([1, 1])
    assert len(auto) < 32 + len(zlib.compress(raw[28:-4]))
    np.testing.assert_array_equal(decode(auto).indices, grid)
    tiny = builtin("mono-v1", np.array([[0, 1]]))
    assert encode(tiny)[5] == 0 and encode(tiny, "zlib")[5] == 1


def test_reject_invalid_streams():
    art = builtin("zx-spectrum-v1", np.array([[0, 14, 1]]))
    data = encode(art, "none")
    body = data[:-4]
    header = body[:28]
    zipped = encode(art, "zlib")[:-4]
    bad = [
        data[:16],
        data[:-1],
        data[:-1] + bytes([data[-1] ^ 1]),
        crc(body + b"\x00"),
        crc(body[:-1]),
        crc(header + b"\xf0\x00"),
        crc(header + b"\x00\x01"),
        crc(zipped + b"x"),
        crc(zipped[:-1]),
        crc(zipped[:28] + zlib.compress(bytes(100000))),
        crc(zipped + zlib.compress(b"")),
    ]
    for offset, invalid in [
        (4, 3),
        (5, 2),
        (6, 7),
        (7, 5),
        (8, 0),
        (12, 0),
        (16, 1),
        (18, 255),
        (20, 14),
        (24, 244),
    ]:
        bad.append(crc(body[:offset] + bytes([invalid]) + body[offset + 1 :]))
    for corrupt in bad:
        with pytest.raises(ValueError):
            decode(corrupt)


@pytest.mark.parametrize("name", ["small_builtin", "small_embedded"])
def test_legacy_examples_and_conversion(name, tmp_path, monkeypatch, capsys):
    src = EXAMPLES / f"{name}.pixelart"
    original = src.read_bytes()
    old, info = read_pixelart(src)
    assert info["version"] == 1 and old.pixel_size == 2
    sample = load_pixelart(EXAMPLES / f"{name}_v2.pixelart")
    np.testing.assert_array_equal(render_preview(old), render_preview(sample))
    out = tmp_path / "saved.pixelart"
    run(monkeypatch, "convert", src, "-o", out, "--pixel-size", "5")
    assert src.read_bytes() == original
    new, info = read_pixelart(out)
    assert info["version"] == 2 and new.pixel_size == 5 and new.metadata == old.metadata
    np.testing.assert_array_equal(new.indices, old.indices)
    run(monkeypatch, "inspect", out)
    assert "Pixel size:   5 px" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        run(monkeypatch, "convert", out, "-o", out)


def test_preview_png_and_native_grid(tmp_path, monkeypatch):
    source = tmp_path / "source.png"
    grid = np.array([[[8, 24, 32, 255], [52, 104, 86, 255], [0, 0, 0, 0]]], dtype=np.uint8)
    Image.fromarray(grid).save(source)
    art = tmp_path / "demo.pixelart"
    run(
        monkeypatch,
        "import-png",
        "-i",
        source,
        "-o",
        art,
        "-p",
        "gb-bgb-v1",
        "--pixel-size",
        "3",
        "--write-preview",
    )
    image = load_pixelart(art)
    assert image.pixel_size == 3 and image.transparent_index == 3
    expected = np.repeat(np.repeat(grid, 3, axis=0), 3, axis=1)
    np.testing.assert_array_equal(render_preview(image), expected)
    np.testing.assert_array_equal(Image.open(tmp_path / "demo.preview.png"), expected)
    out = tmp_path / "output.png"
    run(monkeypatch, "export-png", "-i", art, "-o", out)
    np.testing.assert_array_equal(Image.open(out), expected)
    run(monkeypatch, "preview", art, "-o", out, "--scale", "1")
    np.testing.assert_array_equal(Image.open(out), grid)
    with pytest.raises(SystemExit):
        run(monkeypatch, "preview", art, "-o", out, "--scale", "2.5")
    with pytest.raises(SystemExit):
        run(monkeypatch, "convert", art, "-o", tmp_path / "bad.pixelart", "--pixel-size", "1")


def test_import_and_restoration_treat_color_matching_differently(tmp_path):
    source = tmp_path / "off.png"
    img = Image.new("RGBA", (3, 2), (12, 18, 37, 255))
    img.putpixel((0, 0), (0, 0, 0, 0))
    img.save(source)
    with pytest.raises(ValueError, match="outside builtin"):
        import_from_png(source, "gb-bgb-v1")
    art = restore_image(img, lambda x: x, palette_id="gb-bgb-v1", pixel_size=5)
    assert art.palette_id == "gb-bgb-v1" and art.transparent_index == 3
    assert art.indices[1, 1] == 0 and art.pixel_size == 5
    out = tmp_path / "result.png"
    save_restoration(art, out, png_scale=5)
    with Image.open(out) as result:
        assert result.mode == "P" and result.size == (15, 10)
        assert result.info["transparency"] == 3
    full = Image.new("RGBA", (3, 1), (0, 0, 0, 0))
    full.putpixel((0, 0), (0, 0, 0, 255))
    full.putpixel((1, 0), (255, 255, 255, 255))
    full.save(source)
    with pytest.raises(ValueError, match="No unused"):
        import_from_png(source, "mono-v1")


def test_reject_invalid_values_before_overwrite(tmp_path):
    path = tmp_path / "existing.pixelart"
    img = builtin("mono-v1", np.array([[0, 1]]))
    save_pixelart(img, path)
    original = path.read_bytes()
    for scale in [0, 1, -2, True, 3.5, 65536]:
        img.pixel_size = scale
        with pytest.raises(ValueError):
            save_pixelart(img, path)
    img.pixel_size = 2
    for scale in [0, -1, 2.5, True, 65535]:
        with pytest.raises(ValueError):
            render_preview(img, scale=scale)
    img.indices[0, 0] = -1
    with pytest.raises(ValueError):
        save_pixelart(img, path)
    assert path.read_bytes() == original
    obj = json.loads((EXAMPLES / "small_builtin.pixelart").read_bytes())
    obj["rows"][1][2] = -4294967296
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        load_pixelart(path)
