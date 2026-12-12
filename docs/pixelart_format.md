# PixelArt image format

A logical cell holds a palette index. The file also records the artist's intended
display size for that cell. A 32×24 drawing with `pixel_size=3` has 768 indices
and opens at 96×72. Training, grid analysis, evaluation and deduplication always
work at 32×24. The source sampling step (`--cell-size`) is independent.

## Reading and writing

New files use binary v2. `load_pixelart` reads both v1 and v2. Python and the
Windows imaging codec 0.2.0 share a versioned registry. Older decoders require
an upgrade to open v2. Opening an existing work never rewrites it.

```sh
pixelarter palettes --colors
pixelarter convert examples/small_builtin.pixelart -o sprite.pixelart --pixel-size 5
pixelarter inspect sprite.pixelart
pixelarter export-png -i sprite.pixelart -o sprite.png
pixelarter export-png -i sprite.pixelart -o grid.png --scale 1
```

`convert` preserves the source pixel size unless overridden. Use a separate
output path. A conversion changes file hashes, so keep existing training
manifests paired with their original files. Generate fresh manifests for any
new corpus. A folder containing both versions of one work can sample it twice.

## 1-bit Ink and Paper

Any **two-slot** work, including a v1 file or a custom embedded palette, can use
these controls. Every index 0 selects Paper and every index 1 selects Ink.
Existing grids always retain their slot order, even when index 0 is lighter.
Select the two colors in reverse to invert the image. A work with more palette
slots must be converted to two colors explicitly before recoloring.

| Preset | Paper (0) | Ink (1) |
| --- | --- | --- |
| `bw` | `#000000` | `#ffffff` |
| `paper` | `#f5e6c8` | `#302820` |
| `green` | `#001800` | `#33ff66` |
| `amber` | `#180c00` | `#ffb000` |
| `blueprint` | `#e8e0ca` | `#182c50` |
| `stencil` | transparent | `#ffffff` |

```sh
pixelarter import-png -i original.png -o mono.pixelart --mono
pixelarter convert mono.pixelart -o edition.pixelart --scheme amber --pixel-size 5 \
  --add-scheme Night "#101828" "#94e8ff" --add-scheme Sprite transparent ff8844
pixelarter inspect edition.pixelart
pixelarter view edition.pixelart --scheme Night
pixelarter preview edition.pixelart -o colors.html
pixelarter preview-sidecar edition.pixelart --scheme green
pixelarter export-png -i edition.pixelart -o icon.png --scheme Sprite --ink ffd080 --scale 1
```

- `--scheme` selects a full pair. `--ink` and `--paper` then override individual
  colors. Use six RGB hex digits with an optional leading `#` or the word
  `transparent` for one of the two slots. An omitted role retains its color
  and transparency. Transparency consumes a slot.
- `convert` writes a separate v2 file. Repeating `--add-scheme NAME PAPER INK`
  stores alternatives. Names are case-sensitive and must be distinct from
  presets and other saved names. Adding a scheme alone preserves the active pair.
- `view`, `preview`, `preview-sidecar` and `export-png` apply colors temporarily.
  A `.html` preview includes the mask, active pair and schemes, works offline,
  and exports a PNG at the displayed integer scale. Other metadata stays private.
  Grid and background overlays are PNG preview options.
- For **new** `import-png` and `ingest-png` works, `--mono` or any 1-bit option
  assigns the transparent slot to Paper and the visible silhouette to Ink.
  Two opaque colors are ordered dark to light by 2126R + 7152G + 722B, breaking
  ties by RGB. A single black color uses Paper, any other opaque color uses Ink.
  Inputs with a third state or partial alpha are rejected after any requested
  ingest normalizations. Plain imports keep their previous behavior.
- `restore` first projects predictions onto `mono-v1` when a 1-bit option is
  present, then colors the result. An opaque black silhouette on transparency
  becomes Ink on transparent Paper. Two visible colors plus transparency need
  three slots and cannot be represented. Use `.pixelart` output to store variants.

**Storage.** The active colors are authoritative in the standard v2 palette.
Canonical black and white use builtin code 3. Custom RGB pairs take six bytes
in the embedded table. The existing transparent index handles alpha. The index
stream remains one bit per cell before compression. A tint alone needs no
metadata. WIC 0.2.0 and ordinary renderers display the active pair.

Only explicit alternatives use the optional metadata key `pixelarter.ink_paper.v1`.
Its value is a JSON object mapping names to ordered pairs of color strings,
for example `{"Night":["#101828","#94e8ff"],"Sprite":["transparent","#ff8844"]}`.
Decoders that ignore the extension retain the intended appearance. Python callers
can use `pixelarter.palette.monochrome.recolor(image, scheme="amber", ink="#ff9900")`
to share the original index array while changing the palette.

## Binary v2

All multi-byte integers are unsigned and little-endian. The fixed header is
28 bytes, equivalent to Python `struct.Struct("<4sBBBBIIHHHHI")`.

| Offset | Bytes | Meaning |
| ---: | ---: | --- |
| 0 | 4 | ASCII `PXAR` (50 58 41 52 hex) |
| 4 | 1 | Version 2 |
| 5 | 1 | Compression, 0 for raw or 1 for one zlib stream |
| 6 | 1 | Traversal, 0 for rows or 1 for clipped 8×8 tiles |
| 7 | 1 | Index width, `max(1, (K - 1).bit_length())` bits |
| 8 | 4 | Logical width W |
| 12 | 4 | Logical height H |
| 16 | 2 | Display pixels per side of one square cell, 2–65535, default 2 |
| 18 | 2 | Palette code, 0 for embedded RGB or a registered nonzero code |
| 20 | 2 | Number of palette slots K, 1–65535 |
| 22 | 2 | Transparent slot, 0–K−1, or 65535 for an opaque image |
| 24 | 4 | Metadata byte length M |

The following sections are contiguous.

1. For code 0, write K consecutive RGB triples, one byte per channel. For a
   registered palette write no color bytes. K must match the registered count.
   Slot order, duplicates, unused entries and RGB under transparency are significant.
2. Write M bytes of a UTF-8 JSON object with application metadata. M=0 means
   an empty object. Writers omit the empty object. Metadata has no effect on
   decoding or presentation.
3. Write the raw or compressed index stream. It ends four bytes before EOF.
4. Write the little-endian CRC-32 (as in `zlib.crc32`) over every preceding
   byte, including the header and the stored, possibly compressed, stream.

The uncompressed stream contains exactly `ceil(W * H * bits / 8)` bytes.
Write each index most significant bit first. Fill a byte from bit 7 down to
bit 0. There is no padding between rows or tiles. Unused low bits of the final
byte must be zero. With 16 colors the two rows `[0,15,1]` and `[2,3,4]` yield
the three bytes `0f 12 34`. A transparent index consumes one existing slot.
All other slots are opaque.

Row traversal visits increasing y then x. Tile traversal visits bands from
top to bottom, tiles from left to right within each band, then cells in row
order inside each tile. Clip the final column and band to the image bounds.
The logical image and the global palette remain identical under both traversals.

`--compression auto` (default) compares raw rows, zlib rows and zlib tiles and
keeps the shortest payload in that tie order. `none` selects raw rows. `zlib`
selects the smaller of the two compressed streams. Identical traversals need
only one attempt. Any standalone zlib stream with the specified uncompressed
length is valid. Trailing bytes, extra streams and preset dictionaries are invalid.

The reference implementations require positive dimensions, up to 16,777,216
cells, up to 1 MiB of metadata and a maximum v2 file size of 36 MiB. They reject
unknown codes and methods, inconsistent counts, bad CRC, invalid indices,
invalid padding and malformed compression. Decompression is bounded by the
expected number of index bytes. Presentation has a separate 67,108,864-pixel
limit. Python accepts a smaller explicit scale for oversized previews. WIC
falls back to 1× for those images to bound client allocations.

## Palette registry

The numeric code, string ID and RGB order form a permanent mapping. Add
entries with fresh codes. Never renumber entries or reorder existing slots.
The table links to the source RGB variants. Vintage hardware has multiple
possible RGB interpretations. These codes select the listed variants and
do not impose the machines' other graphics restrictions.

| Code | ID | Palette and source | Colors | Bits |
| ---: | --- | --- | ---: | ---: |
| 1 | `pxa-16-v1` | [DawnBringer 16](https://lospec.com/palette-list/dawnbringer-16) | 16 | 4 |
| 2 | `pxa-32-v1` | [DawnBringer 32](https://lospec.com/palette-list/dawnbringer-32) | 32 | 5 |
| 3 | `mono-v1` | Black and white | 2 | 1 |
| 4 | `gb-bgb-v1` | [Game Boy (BGB)](https://lospec.com/palette-list/nintendo-gameboy-bgb) | 4 | 2 |
| 5 | `zx-spectrum-v1` | [ZX Spectrum (D8/FF)](https://lospec.com/palette-list/zx-spectrum) | 15 | 4 |
| 6 | `msx-v1` | [MSX](https://lospec.com/palette-list/msx) | 15 | 4 |
| 7 | `c64-v1` | [Commodore 64](https://lospec.com/palette-list/commodore64) | 16 | 4 |
| 8 | `pico-8-v1` | [PICO-8](https://lospec.com/palette-list/pico-8) | 16 | 4 |
| 9 | `sweetie-16-v1` | [Sweetie 16 (GrafxKid)](https://lospec.com/palette-list/sweetie-16) | 16 | 4 |
| 10 | `endesga-32-v1` | [ENDESGA 32](https://lospec.com/palette-list/endesga-32) | 32 | 5 |
| 11 | `aap-64-v1` | [AAP-64 (Adigun A. Polack)](https://lospec.com/palette-list/aap-64) | 64 | 6 |

The complete data lives in [registry.py](../src/pixelarter/palette/registry.py).
CMake generates the native tables from that module. Use `pixelarter palettes
--colors` to inspect the exact slot order offline. Adding an entry requires
a new codec build for Windows readers of that code.

`import-png -p ID` and `ingest-png --builtin-palette ID` require matching
visible RGB values. The default is an embedded palette. `restore --palette ID`
projects the prediction onto the chosen palette. With transparency these
operations use the highest unused slot and fail if all slots are visible.
Use an embedded palette when a separate transparent slot is needed.

## Legacy JSON v1

The UTF-8 document carries `format: "pixelart"`, `version: 1`,
`encoding: "rows"`, logical `width` and `height`, and a list of rows of
integer indices. `palette_mode: "builtin"` selects a string `palette_id`.
`palette_mode: "embedded"` carries a `palette` array of `#RRGGBB` strings.
`transparent_index` defaults to null and `metadata` to an empty object.
Legacy drawings have an implied display size of 2 px. The original
[builtin](../examples/small_builtin.pixelart) and
[embedded](../examples/small_embedded.pixelart) examples are retained.
Their binary counterparts are generated by `scripts/generate_examples.py`.
