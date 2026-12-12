"""Independent v1/v2 fixtures and BGRA references for the native decoder. Stdlib only."""

import json
import runpy
import struct
import sys
import zlib
from pathlib import Path

root = Path(__file__).resolve().parents[2]
dest = Path(sys.argv[1])
dest.mkdir(parents=True, exist_ok=True)
entries = runpy.run_path(str(root / "src/pixelarter/palette/registry.py"))["PALETTES"]
palettes = {entry.key: entry for entry in entries}


def expected(name, document, scale=2):
    palette = document.get("palette") or palettes[document["palette_id"]].colors
    data = bytearray(struct.pack("<II", document["width"] * scale, document["height"] * scale))
    for row in document["rows"]:
        line = bytearray()
        for index in row:
            rgb = int(palette[index][1:], 16)
            value = 0 if index == document.get("transparent_index") else 0xFF000000 | rgb
            line.extend(struct.pack("<I", value) * scale)
        data.extend(line * scale)
    (dest / (name + ".bgra")).write_bytes(data)


def checksum(body):
    return body + struct.pack("<I", zlib.crc32(body))


def v2(name, doc, scale, *, compress=False, tiled=False):
    w, h = doc["width"], doc["height"]
    if "palette" in doc:
        count = len(doc["palette"])
        code = 0
        colors = bytes.fromhex("".join(c[1:] for c in doc["palette"]))
    else:
        entry = palettes[doc["palette_id"]]
        count, code, colors = len(entry.colors), entry.code, b""
    bits = max(1, (count - 1).bit_length())
    meta = '{"artist":"Тест"}'.encode()
    header = struct.pack(
        "<4sBBBBIIHHHHI",
        b"PXAR",
        2,
        compress,
        tiled,
        bits,
        w,
        h,
        scale,
        code,
        count,
        doc.get("transparent_index", 65535),
        len(meta),
    )
    step = 8 if tiled else max(w, h)
    binary = "".join(
        f"{doc['rows'][y][x]:0{bits}b}"
        for ty in range(0, h, step)
        for tx in range(0, w, step)
        for y in range(ty, min(ty + step, h))
        for x in range(tx, min(tx + step, w))
    )
    binary += "0" * (-len(binary) % 8)
    raw = int(binary, 2).to_bytes(len(binary) // 8, "big")
    body = header + colors + meta + (zlib.compress(raw) if compress else raw)
    (dest / (name + ".pixelart")).write_bytes(checksum(body))
    expected(name, doc, scale)
    return body


for path in (root / "examples").glob("*.pixelart"):
    contents = path.read_bytes()
    (dest / path.name).write_bytes(contents)
    # Generated binary examples are paired with their original v1 reference.
    original = path.with_name(path.stem.removesuffix("_v2") + ".pixelart")
    expected(path.stem, json.loads(original.read_bytes()))

for name, entry in palettes.items():
    size = len(entry.colors)
    doc = {
        "rows": [list(range(size))],
        "transparent_index": min(2, size - 1),
        "palette_mode": "builtin",
        "palette_id": name,
        "width": size,
        "height": 1,
        "version": 1,
        "encoding": "rows",
        "format": "pixelart",
    }
    (dest / (name + ".pixelart")).write_bytes(("\r\n\t " + json.dumps(doc)).encode())
    expected(name, doc)
    v2(name + "-packed", doc, 3)

shell = {
    "format": "pixelart",
    "version": 1,
    "encoding": "rows",
    "palette_mode": "embedded",
    "width": 40,
    "height": 24,
    "palette": ["#ff0000", "#00ff00"],
    "rows": [[0] * 20 + [1] * 20] * 24,
}
(dest / "legacy.pixelart").write_bytes(json.dumps(shell, indent=2).replace("\n", "\r\n").encode())
expected("legacy", shell)
body = v2("shell", shell, 4, compress=True)
v2(
    "edges",
    {
        "width": 19,
        "height": 11,
        "palette_id": "pxa-32-v1",
        "transparent_index": 4,
        "rows": [[(y * 19 + x) % 32 for x in range(19)] for y in range(11)],
    },
    5,
    compress=True,
    tiled=True,
)
v2(
    "wide",
    {"width": 3, "height": 1, "palette": ["#123456"] * 256 + ["#654321"], "rows": [[0, 256, 23]]},
    2,
)

for name, doc in {
    "other": {"format": "something-else"},
    "bad-index": {**shell, "width": 1, "height": 1, "rows": [[2]]},
    "bad-size": {**shell, "width": 0},
    "wrong-version": {**shell, "version": 2},
}.items():
    (dest / (name + ".invalid")).write_text(json.dumps(doc), encoding="utf-8")

for name, raw in {
    "checksum": checksum(body)[:-1] + bytes([checksum(body)[-1] ^ 1]),
    "trailing": checksum(body + b"extra"),
    "truncated": checksum(body[:-1]),
    "dimension": checksum(body[:8] + bytes([255]) * 4 + body[12:]),
    "size": checksum(body[:16] + bytes(2) + body[18:]),
    "layout": checksum(body[:6] + bytes([2]) + body[7:]),
    "expansion": checksum(body[:8] + struct.pack("<II", 1, 1) + body[16:]),
}.items():
    (dest / (name + ".invalid")).write_bytes(raw)
