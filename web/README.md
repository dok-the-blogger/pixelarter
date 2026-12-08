# Pixelarter browser preview

The canonical browser application source lives in this directory. Hugging Face Spaces is a deployment target, not a separate development branch.

Imported from the private preview Space revision `8c10f15e9c88058e1bb0cda83fa5fe7d024d1b81` and model tools revision `b351dbdcabc1034d6956ce60d4b5356d6df6851b`. Only source code is tracked here; no model weights, training data, browser logs, tokens or user images are included.

- `space/index.html`, `space/pixelarter-ui-v5.js`, `space/README.md`: static Space app.
- `tools/export_release.py`: local CPU export and numerical PyTorch/ONNX parity checks.
- `tools/publish_preview.py`: explicit upload of validated weights to the two private preview repositories; uses the authenticated local Hugging Face credential.
- `tools/deploy_space.py`: explicit code-only deployment; uses the local authenticated credential, requires a private target, and does not touch model assets.

## Development and deployment

Use a local HTTP server from `web/space` (for example `python -m http.server 8000`) and open localhost. Without `model.onnx` and `config.json`, the classical baseline is available. To run the model, place locally exported files next to index.html; these files are ignored by Git.

Install the Pixelarter source and export dependencies in a suitable isolated Python environment. Run `python web/tools/export_release.py --checkpoint <local checkpoint> --output <local output directory>`. Upload weights only after the exporter succeeds using `python web/tools/publish_preview.py <local output directory>`.

Deploy the application source explicitly with `python web/tools/deploy_space.py --apply`. The script uploads only the HTML, the referenced local JS file and the Space README, checks the target is private and uses an optimistic concurrency check. Without --apply it prints a plan. No CI secret or auto-deployment is configured.

## Known WebGPU issue (2026-12-08)

The initial browser preview returned effectively identity restoration on a real input (0 final changed cells out of 36,864). Browser validation reported a Concat compute pipeline needing 17 storage buffers, exceeding the device's limit of 8. This matches 16 depth feature taps in ContextResidualCNN plus the Concat output. Subsequent invalid pipeline, binding and command-buffer messages show that successful-looking calls do not prove correct inference.

Use WASM CPU for the affected graph. Version 5 includes explicit backend selection, repeated A/B/A probes and automatic GPU-vs-WASM validation. Browser execution and full Python parity still need verification. The next graph-level fix is to replace high-arity Concat with a bounded fan-in tree (or equivalent fusion), then check PyTorch/ONNX CPU and WebGPU/WASM equivalence before selecting GPU by default. No retraining is needed for a mathematically equivalent graph transformation.

The browser palette clustering is experimental and does not promise exact parity with scikit-learn.
