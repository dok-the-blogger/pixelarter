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

The interface uses a source-derived palette, a medoid/mean baseline, and tiled ONNX RGB inference in the browser. The preview includes the Context Residual CNN (128 channels, 16 blocks, 64-pixel context), exported from a local run with 100 completed epochs. Synthetic PyTorch/ONNX CPU parity checks passed.

The browser export groups the 16 feature tensors in fours for WebGPU. Use **Test backends** to see the active adapter and compare three raw RGB predictions against WASM. **Auto (verify GPU)** selects WebGPU after the checks pass and uses WASM otherwise. Browser palette clustering is experimental and can differ from Python.

Source: https://github.com/dok-the-blogger/pixelarter

Weights: https://huggingface.co/DOKtheblogger/Pixelarter
