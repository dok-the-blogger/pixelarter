---
title: Pixelarter
emoji: 🎨
colorFrom: blue
colorTo: purple
sdk: static
app_file: index.html
pinned: false
license: mit
---

# Pixelarter — browser preview

Local, patch-based two-pass neural restoration of near-pixel-art in your browser. Not an image generator or photo stylizer.

The interface runs the owner-approved two-pass champion cascade **`stage7-plus-stage81-pass2`** inside a cancellable Web Worker (`64 → 16 px` tiled inference with full-canvas reflect padding between stages, `polish = 1.0`):

1. **Pass 1 (`model_pass1.onnx`, `stage7-attractor-gated128x16`)**: `PolishedGatedCNN` (128 channels, 16 blocks, 32 epochs, `pseudo_pixelart_v2`, `structural_v4`) reconstructs clean contours and flat regions across the full `W × H` float RGB canvas.
2. **Pass 2 (`model_pass2.onnx`, `stage81-pass2-refiner64x8`)**: `PaletteRefinerCNN` (64 channels, 8 blocks, 40 epochs, `pass2_palette_v2`, `structural_v5`, rectified identity `snap_gate`) refines the Pass-1 canvas using a deterministic client-side 48-color candidate palette (24 fine 6-bit flat-fill anchors + 24 OKLab FPS outliers) extracted per `64 × 64` tile.
3. **Palette projection**: accent-protected palette fitting (`rescueHighContrastAccents` for 1px highlights) and integer-scaled PNG export.

Both ONNX graphs are verified WebGPU-safe (`Concat` arity `<= 4`, zero `Einsum`/`Softplus`/`Scatter`/`BitwiseOr` ops). Use **Test backends** to run `A/B/A` WebGPU vs. WASM parity probes across both Pass 1 and Pass 2 graphs. **Auto (verify GPU)** enables WebGPU only when both graphs pass parity and falls back to WASM CPU otherwise.

Source: https://github.com/dok-the-blogger/pixelarter

Weights: https://huggingface.co/DOKtheblogger/Pixelarter
