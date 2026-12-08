# Pixelarter browser preview

The canonical browser application source lives in this directory. Hugging Face Spaces is a deployment target, not a separate development branch.

Imported from the private preview Space revision `8c10f15e9c88058e1bb0cda83fa5fe7d024d1b81` and model tools revision `b351dbdcabc1034d6956ce60d4b5356d6df6851b`. Only source code is tracked here; no model weights, training data, browser logs, tokens or user images are included.

- `space/index.html`, `space/pixelarter-ui-v6.js` and `space/README.md` contain the static Space app.
- `tools/export_release.py`: local CPU export and numerical PyTorch/ONNX parity checks.
- `tools/publish_preview.py`: explicit upload of validated weights to the two private preview repositories; uses the authenticated local Hugging Face credential.
- `tools/deploy_space.py`: explicit code-only deployment; uses the local authenticated credential, requires a private target, and does not touch model assets.

## Development and deployment

Use a local HTTP server from `web/space` (for example `python -m http.server 8000`) and open localhost. Without `model.onnx` and `config.json`, the classical baseline is available. To run the model, place locally exported files next to index.html; these files are ignored by Git.

Install the Pixelarter source and export dependencies in a suitable isolated Python environment. Run `python web/tools/export_release.py --checkpoint <local checkpoint> --output <local output directory>`. Upload weights only after the exporter succeeds using `python web/tools/publish_preview.py <local output directory>`.

Deploy the application source explicitly with `python web/tools/deploy_space.py --apply`. The script uploads only the HTML, the referenced local JS file and the Space README, checks the target is private and uses an optimistic concurrency check. Without --apply it prints a plan. No CI secret or auto-deployment is configured.

## Browser GPU verification

The initial browser preview returned effectively identity restoration on a real input (0 final changed cells out of 36,864). Browser validation reported a Concat compute pipeline needing 17 storage buffers, exceeding the device's limit of 8. This matches 16 depth feature taps in ContextResidualCNN plus the Concat output. Subsequent invalid pipeline, binding and command-buffer messages show that successful-looking calls do not prove correct inference.

The exporter now groups adjacent Concat inputs in fours before running its PyTorch/ONNX parity checks. The 16-block checkpoint uses four intermediate concatenations and a final concatenation. Each kernel binds four input buffers and one output, and the channel order is preserved. Keep `tools/webgpu_graph.py` alongside `tools/export_release.py` when copying the exporter.

Select **Auto (verify GPU)** and run **Test backends** to inspect the WebGPU adapter, its per-stage buffer limit, and the raw RGB differences for probes A, B and A. Auto uses WebGPU after the two backends agree and the repeated input is stable. It selects WASM when WebGPU initialization or comparison fails.

**WebGPU (verified only)** runs the same checks. If they fail, the backend report explains why and restoration stops before producing a neural image.

The browser palette clustering is experimental and does not promise exact parity with scikit-learn.
