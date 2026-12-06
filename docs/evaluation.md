# Evaluating RGB restoration

The benchmark measures how many logical cells recover their original color when the grid and the work's palette are known. Use an entire held-out work, including its contours and flat regions.

```console
pixelarter evaluate data/corpus-v1/manifest.json --report nearest.json
pixelarter evaluate data/corpus-v1/manifest.json --config configs/baseline_infer.yaml --checkpoint runs/baseline/latest_model.pth --report comparison.json
```

The second command scores both methods in one pass. Use `--device cpu` or `--device cuda` to select the inference device. Omitting `--report` prints the full JSON to stdout.

## References

Pass the corpus root or its version 1 `manifest.json`. Only `samples` with `split` equal to `holdout` enter the report. Their `id`, relative `.pixelart` path and `source_group` identify the work. The evaluator checks for duplicate holdout entries and for files or source groups shared with training. When an entry provides `sha256`, its file must match that digest.

You can also pass a single `.pixelart` file or a directory such as `holdout/pixelart`. With an explicitly selected directory, the caller supplies the split. When a corpus directory contains a `holdout` subdirectory, the evaluator selects that subdirectory.

## Protocol `pixelarter-rgb-v1`

For each work, both methods receive the same 8-bit RGB input at the native logical resolution. The evaluator renders transparent cells as black for the RGB input. It measures visible cells using the reference's binary transparency mask. Reconstructing transparency is outside this RGB experiment.

| Input | Operation at logical resolution |
| --- | --- |
| `clean` | Original RGB pixels |
| `blur_0.8` | Gaussian blur with radius 0.8 |
| `bilinear_half` | Bilinear downsampling to half the width and height, rounded down with a minimum of one, followed by bilinear resizing to the original dimensions |

`nearest_palette` selects the closest declared opaque color in squared 8-bit RGB distance. `rgb_model` applies the same projection to the output of the regular tiled RGB inference routine. Equal distances select the lexicographically smallest RGB triple. Two palette slots with the same visible color are equivalent. A transparent slot never replaces an opaque color.

## Reading the report

Each condition has per-work counts and a pooled summary. `accuracy` is the fraction of visible cells restored to the exact original color. `edge_accuracy` uses visible cells with at least one different in-bounds horizontal or vertical neighbor in the reference. This includes the visible side of a transparency boundary. `interior_accuracy` covers the remaining visible cells.

`changed_clean_cells` counts visible cells assigned a different color after a method processes the clean input. Fractions with a zero denominator are JSON `null`. The summary sums cell counts across works before calculating rates.

The report records each source file's SHA-256 and the hash of each actual RGB input's row-major bytes, together with image dimensions, protocol and Pillow version. A model comparison also records its device, PyTorch version and the hashes of its checkpoint and configuration. Match input hashes when comparing reports across machines.

## Frozen calib45 comparison

DOK Studio's `pixelarter_eval` runs `pixelarter.calib45.evaluator.evaluate` on a
frozen archive of 45 works with nine inputs each. It scores the two reference
checkpoints against 810 stored visible-RGB hashes, then evaluates any supplied
training checkpoints. The output files are `comparison.html`, `summary.csv`
and `checkpoints.json`. Each completed artwork can be reused after an interruption.

Workspace supplies the verified archive, model files, training receipts and a
private cache directory. It owns the GPU queue, publishes the three reports
together and records their hashes. The evaluator receives the request, its
working directory and a callback accepting progress fields as keyword arguments.

The Workspace v1 release is the Git tree of `src/pixelarter/calib45`. To promote
a compatible change, stage the package and update the release pointer in the same PR:

```sh
git add src/pixelarter/calib45
git write-tree --prefix=src/pixelarter/calib45/ > configs/calib45-evaluator-v1.tree
git add configs/calib45-evaluator-v1.tree
```

New jobs use the approved tree from Pixelarter's `main`. Queued and interrupted
jobs keep the tree recorded at submission. The model implementation and frozen
benchmark stay pinned independently of gallery updates.
