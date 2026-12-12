# Viewing and previews

`pixelarter view`, `preview`, `preview-sidecar`, `--write-preview` and
`export-png` honor the artist's size in a v2 file. The default is 2 px
per cell, including when opening a legacy v1 drawing. A 16×24 sprite
with 5 px cells renders at 80×120. Preview generation never changes the grid.

```bash
pixelarter view sprite.pixelart
pixelarter preview sprite.pixelart -o magnified.png --scale 8 --grid --bg-mode checker
pixelarter preview-sidecar sprite.pixelart
pixelarter export-png -i sprite.pixelart -o native.png --scale 1
```

An explicit `--scale N` sets the absolute size of one logical cell for that
render only. It must be a positive integer. Both axes use nearest-neighbor
sampling. Use 1 for the original grid. The equivalent Python call is
`render_preview(image, scale=1)`. A plain `render_preview(image)` displays
the intended size. Optional grids and backgrounds affect the preview only.

`--pixel-size N` saves the intended size on import, ingestion, conversion or
restoration to `.pixelart`. It accepts integers from 2 to 65535. `convert`
also lets you change a drawing's setting in a new file. The source sampling
parameter `restore --cell-size` has no effect on the display setting.

`export-png` produces a rendered RGBA image. Direct `restore -o result.png`
keeps its indexed PNG at the native grid size for processing, unless you pass
`--pixel-size N` to enlarge it. PNG exports do not carry a PXAR palette ID.
Sidecars such as `sprite.preview.png` can be shared with ordinary viewers.

The [Windows imaging codec](../windows/README.md) supplies a nearest-neighbor
BGRA frame to WIC clients. The Python viewer opens a rendered preview with
the operating system. External viewers and the desktop can apply additional
scaling. Select 100% in the viewer to avoid fit-to-window interpolation.
