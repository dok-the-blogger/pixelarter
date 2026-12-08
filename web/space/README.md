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

Browser execution and full restoration parity remain to be tested. Experimental browser palette clustering is not guaranteed to match the Python implementation pixel for pixel. No server-side inference is used. Do not use this preview for public quality claims.

Source: https://github.com/dok-the-blogger/pixelarter

Weights: https://huggingface.co/DOKtheblogger/Pixelarter
