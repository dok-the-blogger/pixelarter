"""Create test files and independent BGRA references using the project's palette registry."""

import json
import runpy
import struct
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
dest = Path(sys.argv[1])
dest.mkdir(parents=True, exist_ok=True)
palettes = runpy.run_path(str(root / "src/pixelarter/palette/registry.py"))["_BUILTIN_PALETTES"]


def expected(name, document):
    palette = document.get("palette") or palettes[document["palette_id"]]
    data = bytearray(struct.pack("<II", document["width"], document["height"]))
    for row in document["rows"]:
        for index in row:
            rgb = int(palette[index][1:], 16)
            value = 0 if index == document.get("transparent_index") else 0xff000000 | rgb
            data.extend(struct.pack("<I", value))
    (dest / (name + ".bgra")).write_bytes(data)


for path in (root / "examples").glob("*.pixelart"):
    contents = path.read_bytes()
    (dest / path.name).write_bytes(contents)
    expected(path.stem, json.loads(contents))

# All palette entries, a nonzero transparent index, arbitrary key order and whitespace.
for name, palette in palettes.items():
    doc = dict(rows=[list(range(len(palette)))], transparent_index=2, palette_mode="builtin",
               palette_id=name, width=len(palette), height=1, version=1, encoding="rows", format="pixelart")
    (dest / (name + ".pixelart")).write_bytes(("\r\n\t " + json.dumps(doc)).encode())
    expected(name, doc)

shell = dict(format="pixelart", version=1, encoding="rows", palette_mode="embedded",
             width=40, height=24, palette=["#ff0000", "#00ff00"], rows=[[0] * 20 + [1] * 20] * 24)
(dest / "shell.pixelart").write_bytes(json.dumps(shell, indent=2).replace("\n", "\r\n").encode())
expected("shell", shell)

for name, doc in {
    "other": {"format": "something-else"},
    "bad-index": {**shell, "width": 1, "height": 1, "rows": [[2]]},
    "bad-size": {**shell, "width": 0},
    "wrong-version": {**shell, "version": 2},
}.items():
    (dest / (name + ".invalid")).write_text(json.dumps(doc), encoding="utf-8")
