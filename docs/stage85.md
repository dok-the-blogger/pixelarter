# Unified Stage 8.5 experiment

The reference for this experiment is Unified 8.4 epoch 55. The goal is to preserve its dither and contour repair while reducing edits on intact areas. The recipe adds a training penalty to the existing 128 × 16 Unified model. The inference path, weight shapes, degradation mixture and frozen evaluators stay unchanged.

## Matched training runs

Start three independent runs from the **same full checkpoint**. Check its SHA-256 and the training manifest fingerprint once, record them with the code revision and keep the evaluation sets disjoint. The manifest path in the YAML is relative to the working directory. Set it to the local training manifest if needed. Keep all local works, weights and Lab exports outside Git.

Use the same device, precision, worker settings and patch count across runs. Each run uses 8 epochs of 5,000 samples, 16 per batch, seed 42, one warmup epoch, cosine decay from 2e-5 to 2e-6 and a stem multiplier of 0.25. Initialization loads weights only. The optimizer and schedule start fresh.

| Arm | Preservation coefficient | Ordinary intact | Intact next to damage | Intact isolated accent |
| --- | ---: | ---: | ---: | ---: |
| control | 0 | — | — | — |
| strong | 0.15 | 1 | 2 | 3 |
| soft | 0.15 | 1 | 0.3 | 3 |

The control measures continued training alone. Strong tests whether direct protection prevents spillover. Soft allows more movement near a broken contour or checkerboard seam. The arms write to separate directories ending in `_control`, `_strong` and `_soft`.

```sh
python scripts/train.py --config configs/unified_palette_stage85_train.yaml --init-weights "$PARENT" --preservation-arm control
python scripts/train.py --config configs/unified_palette_stage85_train.yaml --init-weights "$PARENT" --preservation-arm strong
python scripts/train.py --config configs/unified_palette_stage85_train.yaml --init-weights "$PARENT" --preservation-arm soft
```

A Python runner can use `load_config(path).with_preservation_arm(arm)` and pass the result to `train_loop` with `init_from=parent`. To recover an interrupted arm, keep its arm name and replace `--init-weights "$PARENT"` with `--resume`. Changing the active preservation settings during resume raises an error. Compare the same completed epoch across arms. Keep the final epoch as the primary comparison. A seed alone does not guarantee identical GPU results or worker state after a restart.

## Training signal

On each first pass compare the aligned input crop and clean target in rounded 8-bit RGB. Changed pixels receive zero additional penalty. The ring consists of intact pixels with at least one changed neighbor among the eight surrounding cells. An isolated accent differs from every neighbor in the reference and takes priority over the ring. A crop border lacks some neighbors and receives only ordinary or ring protection.

For each RGB prediction compute the mean over the entire crop of the pixel weight times Smooth L1 against the target, with beta 1/255. Add the preservation coefficient times the sum of the final penalty and 0.15 times the intermediate stem penalty. This keeps the gradient bounded on a nearly fully damaged crop. Structural v7 and the existing stem and contour objectives remain active. Self-refinement uses its existing settled-pixel loss, since the synthetic mask describes the original input.

The checkpoint and `training_metrics.json` record `preservation_weight` and `preservation_ring_mult`. The weighted `loss_components.preservation` is averaged over all steps, including zero on self-refinement. Compare gradient norms, skipped updates and evaluation results between arms. Their training losses include different terms.

## Fast Lab comparisons

For a new checkpoint, register its weights in the Lab that already contains the Paired suite. Run a small A/B screen before committing to a complete evaluation.

```sh
pixelarter lab screen --lab-dir "$LAB" --model-a "$REFERENCE" --model-b "$CANDIDATE" --device cuda > screen.json
```

The command selects five works at evenly spaced ranks after sorting by canvas area and work ID. It honors the manifest's work filter. Use `--works N` to change the count. One work selects the median. A small suite contributes at most its actual size. For `calib_art_quasi`, the screen takes the configured cases among `clean`, `dither_mush` and `contour_craft`. If none match, or for other suites, it keeps the configured cases. Only A, B and any required base models run.

The JSON has `scope: "screen"`, a separate subset hash, selected IDs, cache counters, elapsed time and the same selective metrics as the offline report. This sample can flag regressions early. Use the complete suite for decisions and absolute thresholds. The screen writes only prediction caches. It leaves the registry, published UI, crops and digest intact. The next full build in the same Lab reuses those raw and projected predictions.

```sh
pixelarter lab build --lab-dir "$LAB" --device cuda
```

Keep the same device and batch size for comparisons. The batch default of 16 preserves the legacy cache keys. Other batch sizes now use separate keys. Legacy entries carry no batch or device metadata. Use a fresh cache for strict comparisons when the previous settings are unknown. Lab uses a palette from the full intermediate canvas for Unified inference. Keep the frozen calibration evaluators and their results separate.

### Profile a registered Unified model

Run this when the GPU is idle. The script reads the median-area work, bypasses the Lab prediction cache and leaves all Lab files untouched. It accepts a standalone Unified alias and a case available in the screen. Each configuration gets a warm-up. Times cover canvas inference, including palette extraction. They exclude loading, final reference-palette projection and report generation.

```sh
python scripts/profile_lab.py --lab-dir "$LAB" --model "$CANDIDATE" --case dither_mush --device cuda --batch-sizes 16 32 64 --repeats 3
```

Compare the median time, peak allocated CUDA memory and maximum counts of changed raw and projected pixels against batch 16 with intermediate reuse disabled. Check both change counts across representative inputs before adopting a different batch. The script leaves all defaults unchanged.

Unified inference reuses the original precision and tile order within a single canvas. The transient feature budget defaults to the smaller of 2 GiB or a quarter of free CUDA memory, and to 128 MiB on CPU. Batches beyond the budget recompute the stem. A CUDA allocation failure with reuse enabled triggers one retry with reuse off. The Python method `infer_full_canvas(..., stem_cache_mib=0)` disables reuse for a reference run.

## Lab Metrics v2

Run the CPU report against an existing paired Lab export. It reads the JSON data and embedded PNGs from `lab-data.js`. No checkpoint or new inference is needed for any pair already present. Without alias overrides it uses the export's default A and B.

```sh
pixelarter lab selective --lab-dir "$LAB" --model-a "$REFERENCE" --model-b "$CANDIDATE" > comparison.json
```

Check the benchmark hash and the number of works before comparing reports. Positive `net_b_minus_a` favors B. All scores use visible reference pixels. The damage mask compares input RGB with truth **before** nearest-palette projection. The older `vs_nearest_palette` metric measures a different baseline.

- `all`, `restoration` and `preservation` score exact RGB on the complete image, changed pixels and unchanged pixels respectively. Net changes on the last two masks sum to the overall net change.
- `preservation_ring` and `preservation_1px` are overlapping subsets of preservation. `authorial_1px` also includes damaged isolated accents.
- Micro pools pixels. Macro gives each eligible work equal weight. Overall pools cases within a work first. Empty masks contribute to `excluded` and have no vote. An undefined percentage is JSON null.
- `dither_2x2` matches alternating two-color windows by position, independent of phase or the exact pair of colors. The false-positive count captures invented checkerboards.
- `boundary_4` counts horizontal and vertical RGB transitions. `boundary_4_tol1` locks exact matches, then greedily pairs remaining segments of the same orientation at most once within one cell. Search order is up, down, left, right, then NW, NE, SW, SE.
- `extra_l_corners_2x2` counts visible windows with a three-to-one color split absent at the same position in the reference. Treat this as a diagnostic. A new corner can be intentional.

## Proposed decision criteria

Use `calib_art_quasi` with the same 23 works, six cases and reference palette projection. Check the following before inspecting the preferred arm. Thresholds are experimental targets. The absolute checkerboard count depends on this exact suite.

| Measure | Initial screen | Target |
| --- | ---: | ---: |
| Dither repair, micro | ≥77% | Retain the 8.4 gain |
| Dither F1 | ≥84.5% | ≥85% with <8,000 extra checkerboards |
| Contour repair, micro | ≥58.5% | Retain repair and inspect tolerant F1 and extra corners |
| Preservation, micro in each of the two cases | ≥98.5% | ≥98.8% |
| Exact color on authorial 1px, overall micro | ≥79.5% | ≥80% |
| Clean, macro | ≥99.3% | ≥99.3% |

Compare each arm both to the parent and to the control. Inspect ring losses and per-work wins. Check the full `calib43` and `calib43_quasi` reports, especially compound (target ≥96.65%). Check raw palette bloat on the art suite (≤360) and Wild second-pass changes (≤0.15%) separately using the existing reports. Projected paired PNGs alone cannot recover these quantities.

For final review randomize left and right and conceal labels. Include difficult regressions, small works and real quasi-art at 1× and integer zoom. Record both the preferred result and fidelity to the reference when one exists. Keep the parent if gains only come from becoming less willing to repair.
