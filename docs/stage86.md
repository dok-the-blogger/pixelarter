# Unified Stage 8.6 • selective stroke restoration

Can a model recover missing portions of a thin line and keep deliberate breaks open? Use Unified Stage 8.5 strong, epoch 8, as the frozen reference and the **same full starting weights** for every arm. Keep the inference code and the registered champion unchanged. Never sample the held-out Lab or Wild works for training.

## Matched trials

| Arm | Input changes relative to the existing degradation profile |
| --- | --- |
| control | None |
| gaps | Attempt line breaks in 30% of samples |
| bidirectional | Repeat the exact gaps and attempt to close natural spaces in a separate 20% of samples |

Use a fixed corpus and record its digest, the parent SHA-256 and the source revision. Set the manifest path in the YAML for the local environment. With the project installed, set `PARENT` to the verified checkpoint and run each arm independently.

```sh
for arm in control gaps bidirectional
do
    python scripts/train.py --config configs/unified_palette_stage86_train.yaml --init-weights "$PARENT" --stroke-arm "$arm" || exit 1
done
```

All arms keep the strong loss (0.15, ring multiplier 2), 128 × 16 Unified architecture, 64 → 16 crop, batch 16, seed 42, 8 epochs of 5,000 samples, a fresh optimizer, cosine decay from 2e-5 to 2e-6 and stem multiplier 0.25. Keep precision, worker settings and device fixed. Checkpoints go to separate directories. A local resume requires the same arm. For matched comparisons restart a disrupted run if the data stream differs.

The collated CPU batch supplies a validity mask to the generator only. The model sees the usual RGB input. Edits affect intact visible parts of the supervised crop only. Labels stay unchanged. Slots and geometry use a separate RNG keyed by seed, zero-based epoch and sample position. The polish sampler draws the same number of values regardless of corruption. Check `timing.epoch_history[].strokes` for each checkpoint, or `epoch_history[].strokes` in training_metrics.json. Match `base_sha256` and `targets_sha256` across all arms, and `gaps_sha256` across both interventions. Check actual pixel counts, event types, gradients, clipping and skipped updates. Attempts may find no eligible run. Compare the eighth epoch across arms.

## Geometry

Detect one-cell-wide straight segments along the two axes and two diagonals. Require matching ink on both sides of the break and support beyond the anchors. Reject same-color branches, thick areas, invalid neighborhoods and mixed boundary types. Up to three separated edits are sampled per crop.

- 80% of gap attempts consider lengths 1–2 and the rest consider 3–5. When the two sides have distinct colors, replace the missing ink with pixels from one bank. On a shared background erase short spans and fade longer spans by mixing in 65–85% background in RGB. Skip a fade if rounding loses the trace.
- The reverse task fills a one- or two-cell interval in a regular dotted sequence or between two dashes on a common background. Also fill single-cell channels between parallel horizontal or vertical strands. The target still contains the original space.

These masks are geometric proxies. A row of dots in a texture can qualify. Bends and many multicolor strokes are outside this first trial.

## Lab

Register the requested aliases in each appropriate Lab. Use `--works 5` for an area-stratified paired screen. Omit it for the full paired suite. Add `--wild` only for a Lab with a Wild manifest. Wild always uses all its grids. The command warms the cache and prints JSON without publishing or changing the active pair.

```sh
pixelarter lab strokes --lab-dir "$ART_LAB" --models stage85-strong stage86-control stage86-gaps stage86-bidirectional --device cuda > art-strokes.json
pixelarter lab strokes --lab-dir "$LAB" --models stage85-strong stage86-control stage86-gaps stage86-bidirectional --device cuda --wild > calib43-strokes.json
```

For a batch Lab build (including `pixelarter lab build`), set `"strokes": true` in `paired_suite.json`. When `LabRunner.publish` loads the Paired suite automatically, it scores all registered models on those same works and writes the report to `ai_digest.json` under `strokes`. A build with a Wild digest also scores the Wild manifest. Explicit `--paired-suite` and `--wild-suite` paths are honored. Omit the flag to keep the standard build unchanged. The CLI option `--skip-paired` also skips stroke diagnostics.

Check the benchmark and suite fingerprint before comparing reports. Hold the palette fixed. For each work recreate two deterministic cases from its reference, each capped at 96 disjoint edits. Total percentages pool event counts. Per-work counts remain available, and an empty denominator yields null.

| Signal | Interpretation |
| --- | --- |
| gap_short, gap_long | Exact recovery of the entire segment including both anchors. Break down by boundary and interior. |
| bridge_removed | Exact recovery of the open interval and its anchors after a synthetic fill. |
| false_join | On pristine input, both anchors and every intervening cell have the original ink color in the prediction. Count all eligible intervals, including overlapping ones. |
| void_changed | At least one intervening cell changed on untouched input, including subtler changes of color. |
| dot_rhythm | Fraction of intact dotted intervals with exact endpoints and spacing on clean works. |
| thickening | Fraction of side samples painted in the stroke color after a break. |
| Wild observed_join | Same join detector using the nearest-palette input grid as a proxy. The model receives the unmodified RGB grid. Inspect medoid and mean separately. Wild has no ground truth. |

Compare gains against both the parent and control. Check whether bidirectional restores spaces better than gaps while retaining gap recovery. Review new clean joins and increases in changed gaps or thickening. Check clean damage, 1px recall, dither, contour, JPEG and overall results on the established suites alongside these diagnostics. Inspect Wild crops with thin hair, contours and intentional dots side by side. A synthetic score alone cannot promote a model.

## Stage 8.6b • targeted stroke-pixel loss

In Stage 8.6, synthetic gap and bridge edits touched only ~0.05% of supervised crop pixels over 8 epochs; our working hypothesis for Stage 8.6b is that unweighted full-crop gradients are too diluted to teach gap recovery. Stage 8.6b keeps the exact same matched data stream, `StrokeTrial` RNG, and model inputs (no mask is ever passed to the network), and adds a loss-only weight `training.stroke_loss_weight` (default `0.0` for backward compatibility, `0.03` in `configs/unified_palette_stage86b_train.yaml`) on the exact pixels modified by `StrokeTrial.apply()`.

The term combines RGB Smooth L1 (`beta=1/255`) and Oklab Charbonnier (`eps=1e-3`) on both the main RGB output and the unified stem (`UNIFIED_STEM_AUX_WEIGHT=0.15`), normalized over the count of edited pixels in the batch (`0.0` on empty masks) and applied on Pass-1 steps only. CPU gradient calibration against `base_loss` puts moderate weight around `0.03` (~35–40% of base grad L2 at ~2 edited px/batch) and stronger weight around `0.08` (~90–100%). Selecting `--stroke-arm control` always forces `stroke_loss_weight=0.0`. Use `--stroke-loss-weight <float>` and optional `--save-dir <dir>` to sweep matched arms from the Stage 8.6 Gaps parent (for example, `gaps` with `0.0`, `0.03`, `0.08` plus `bidirectional` with `0.03`). Inspect `stroke_loss_weight`, `last_loss_components.stroke`, `epoch_history[i].loss_components.stroke` (omitted when `stroke_loss_weight == 0.0`), and `epoch_history[i].strokes.stroke_loss` (Pass-1 weighted steps/pixels vs. skipped self-refine steps) in `training_metrics.json`.

```sh
python scripts/train.py --config configs/unified_palette_stage86b_train.yaml --init-weights "$PARENT" --stroke-arm gaps --stroke-loss-weight 0.0 --save-dir runs/stage86b_gaps_w0
python scripts/train.py --config configs/unified_palette_stage86b_train.yaml --init-weights "$PARENT" --stroke-arm gaps --stroke-loss-weight 0.03 --save-dir runs/stage86b_gaps_w003
python scripts/train.py --config configs/unified_palette_stage86b_train.yaml --init-weights "$PARENT" --stroke-arm gaps --stroke-loss-weight 0.08 --save-dir runs/stage86b_gaps_w008
python scripts/train.py --config configs/unified_palette_stage86b_train.yaml --init-weights "$PARENT" --stroke-arm bidirectional --stroke-loss-weight 0.03 --save-dir runs/stage86b_bi_w003
```
