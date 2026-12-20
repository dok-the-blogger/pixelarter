# Choosing a GPU for Stage 9

The offline planner compares the price of a complete training run across GPU and activation-checkpointing settings. It holds batch size, image dimensions, loss, precision and sampling constant. All data and controls stay in the generated HTML. Nothing contacts a provider, reserves a GPU or changes an active run.

## Build and use

Run from the repository root after installing the editable project. The profiler uses PyTorch's internal FakeTensor and dispatch APIs, tested on torch 2.8 CPU. No CUDA device, images, teacher or trained weights are needed.

```sh
python scripts/profile_refiner.py configs/selective_refiner_stage9e_train.yaml --output planner.html
```

Open the file in a browser. Under **Параметры расчёта и тарифы** enter a known GPU, recomputation mode, mean training seconds per epoch and current hourly prices. Add setup, closing, repeated overheads, storage and any fixed reserve. Prices may also come from a local JSON snapshot. Select a budget and deadline in rental hours, then minimize cost or time. A row shows cost per 1,000 samples, the break-even time per step and a JSON export with `launch=false`. The DOK filter is a board allowlist snapshot. It does not validate a particular manifest.

For a private report with history, pass one or more YAML files and structured JSON responses saved outside Git. For example, with a completed run of the first configuration, a second configuration can use it as an approximate baseline.

```sh
python scripts/profile_refiner.py configs/selective_refiner_stage9d_train.yaml configs/selective_refiner_stage9e_train.yaml --offers offers.json --status closed.json --output private.html
```

- `--offers` reads the structured response of `compute_offers` for RunPod, POD, SECURE. New snapshots can also be loaded in the browser. Only exact supported SKUs are priced. MIG slices and other unknown SKUs are ignored. Unavailable GPUs cannot win.
- Repeat `--status` newest first. The importer requires a closed single-arm `compute_matrix_status` with complete timings and a matching YAML hash. It rejects interruptions, resumes, command-line overrides and incomplete runs. It keeps aggregate timing fields and limits. The difference between rental time and total training time is a fixed allowance until a more detailed breakdown is available.
- `--history` accepts an array of curated references with `sha256` (raw YAML), `gpu` (exact provider ID), `mode` (full, partial or off) and `epochSeconds` (mean training time without extra allowance). Optional fields are `observed`, `fixedSeconds`, `overhead` in seconds per epoch, `disk` in USD/h, `fixedUSD`, `budget` in USD, `deadline` in hours and a plain text `note`. Keep notes free of sensitive data. Supply the most representative timing first. Include a cadence of cache refreshes and saves in overhead only if excluded from the training time.
- Use `--output profile.json` without history or prices to create portable graph metadata. Import it using **Добавить архитектуру** in an existing report. Only the profile is imported. A new config without a matching observation uses the closest available Stage 9 graph by relative work per epoch. Every resulting time remains an estimate. Inspect inherited overheads when changing datasets or epoch length.
- For automated comparisons, Node can load `web/gpu/planner.js`. Its `calibrate`, `indexOffers` and `plan` functions are shared with the UI. See `web/gpu/planner.test.cjs`.

Keep generated HTML, time references, status snapshots, prices and exports private.

## What is being estimated

The profiler traces BF16 forward and backward through the selective refiner. It counts convolution and matrix work, including actual replayed blocks, and logical tensor traffic. For each group of similar arithmetic intensity, take the larger of dense BF16 arithmetic time and memory transfer time at peak specifications. Scale an observed epoch by the ratio between candidate and reference sums. The last short batch counts as one step in the average. Device utilization, kernel choice, caches, input throughput, the loss and Adam can change this ratio. Use the slowdown selector to stress predictions.

Saved bytes are unique forward tensors retained by autograd excluding original parameter and buffer storage. The default 10 GiB allowance for other allocations is editable. Hardware memory figures are nominal. This is a fit screen, with no guarantee of peak CUDA consumption.

Paid seconds are fixed seconds plus epochs times the sum of compute and extra seconds per epoch, rounded up. The planning total adds the fixed reserve to the combined storage and GPU rate over that interval. The UI rounds the displayed total up to cents. The break-even column keeps the anchor duration and allowances fixed and solves for the competing GPU's step duration. It cannot establish a measured speedup. If there is no feasible candidate, the result is empty.

## Applying a setting

The `model.gradient_checkpointing` key applies to the selective refiner. Use YAML `true` for all segments, `partial` for curve-containing segments plus axial context and the multi-scale pyramid, or `false` for eager execution. Omitting the setting keeps the existing default, which enables recomputation from 24 blocks onward. The state dictionary and disk checkpoint schedule are unchanged. A pinned cloud experiment needs a new configuration and manifest to use a different setting.

## Hardware references

- [GeForce RTX Blackwell and comparison boards](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf) and [RTX PRO architecture](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1.0.pdf).
- [RTX PRO 6000 Server](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/), [A40](https://images.nvidia.com/content/Solutions/data-center/a40/nvidia-a40-datasheet.pdf), [L40S](https://www.nvidia.com/en-us/data-center/l40s/), [A100](https://www.nvidia.com/en-us/data-center/a100/).
- [Hopper](https://resources.nvidia.com/en-us-hopper-architecture), [H100](https://www.nvidia.com/en-us/data-center/h100/) and [H200](https://www.nvidia.com/en-us/data-center/h200/).

Use dense BF16 with FP32 accumulation. Sparsity figures are halved where appropriate. RTX PRO 6000 Server uses an approximate 500 TFLOP/s dense rate. The browser shows a snapshot, so confirm current availability, runtime limits and pricing before proposing a rental.

## Checks

```sh
python -m pytest -q tests/test_refiner_planner.py
node --test web/gpu/planner.test.cjs
```
