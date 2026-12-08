# Pixelarter browser preview

The canonical browser application source lives in this directory. Hugging Face Spaces is a deployment target, not a separate development branch.

Imported from the private preview Space revision `8c10f15e9c88058e1bb0cda83fa5fe7d024d1b81` and model tools revision `b351dbdcabc1034d6956ce60d4b5356d6df6851b`. Only source code is tracked here; no model weights, training data, browser logs, tokens or user images are included.

- `space/index.html`, `space/pixelarter-ui-v6.js` and `space/README.md` contain the static Space app.
- `tools/export_release.py`: local CPU export (supports both full `latest_model.pth` checkpoints and flat `weights.pth` state dicts) and numerical PyTorch/ONNX parity checks.
- `tools/publish_preview.py`: explicit upload of validated weights to the two private preview repositories; uses the authenticated local Hugging Face credential.
- `tools/deploy_space.py`: explicit code-only deployment; uses the local authenticated credential, requires a private target, and does not touch model assets.

## Development and deployment

Use a local HTTP server from `web/space` (for example `python -m http.server 8000`) and open localhost. Without `model.onnx` and `config.json`, the classical baseline is available. To run the model, place locally exported files next to `index.html`; these files are ignored by Git.

Install the Pixelarter source and export dependencies in a suitable isolated Python environment. Export the Stage 5 champion checkpoint (`latest_model.pth` with embedded config, or `weights.pth` with `--model-name gated_residual_cnn --epochs-completed 100`):

```bash
python web/tools/export_release.py --checkpoint <local latest_model.pth> --output <local output directory>
```

Upload weights only after the exporter succeeds using `python web/tools/publish_preview.py <local output directory>`.

Deploy the application source explicitly with `python web/tools/deploy_space.py --apply`. The script uploads only the HTML, the referenced local JS file and the Space README, checks the target is private and uses an optimistic concurrency check. Without `--apply` it prints a plan. No CI secret or auto-deployment is configured.

## Browser GPU verification & 1px accent palette protection

The Stage 5 champion **`GatedResidualCNN` (`128×16`, 64px context)** uses at most 4 inputs per `Concat` (5 storage buffers per shader stage, well within WebGPU's 8-buffer limit) and exports natively for WebGPU without graph rewriting (`webgpu_graph_rewritten: false`). For backward compatibility with older `ContextResidualCNN` checkpoints (which had a 16-input `Concat` needing 17 buffers), `tools/webgpu_graph.py` automatically groups wide `Concat` nodes into 4-input trees before parity verification.

Select **Auto (verify GPU)** and run **Test backends** to inspect the WebGPU adapter, its per-stage buffer limit, and the raw RGB differences for probes A, B and A. Auto uses WebGPU after the two backends agree and the repeated input is stable. It selects WASM when WebGPU initialization or comparison fails. **WebGPU (verified only)** runs the same checks and stops if they fail.

The browser palette fitter (`paletteFor`) fits the palette on the cleaned neural RGB output by default (selectable between **Neural output** and **Sampled input**) and runs an outlier-preserving 1px accent rescue pass so rare, high-contrast author details (such as 1–2px eyes or specular highlights) are not drowned out by JPEG transition bins.
