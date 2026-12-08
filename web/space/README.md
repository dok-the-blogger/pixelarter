---
title: Pixelarter
emoji: 🎨
colorFrom: blue
colorTo: purple
sdk: static
app_file: index.html
pinned: false
---

# Pixelarter — private development preview

Local, patch-based neural restoration of near-pixel-art. Not an image generator or photo stylizer.

The interface uses an accent-protected palette (fitted from the cleaned neural output by default, or optionally from the sampled input), a medoid/mean baseline, and tiled ONNX RGB inference in the browser. The preview targets our Stage 5 champion **Gated Residual CNN (`gated_residual_cnn`, 128 channels, 16 blocks, 64-pixel context, `near_pixelart_v4`, `structural_v2`)**, exported from a local 100-epoch run with synthetic PyTorch/ONNX CPU parity checks.

`GatedResidualCNN` is natively WebGPU-compatible out of the box (maximum 4 inputs per `Concat`, 5 storage buffers per shader stage vs. WebGPU's 8-buffer limit); the exporter also keeps automatic 4-input `Concat` grouping for older `ContextResidualCNN` checkpoints. Use **Test backends** to inspect the active adapter and compare three raw RGB probes against WASM. **Auto (verify GPU)** selects WebGPU after parity passes and falls back to WASM otherwise.

Source: https://github.com/dok-the-blogger/pixelarter

Weights: https://huggingface.co/DOKtheblogger/Pixelarter
