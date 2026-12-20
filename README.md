# pixelarter

**Status: Early Experimental MVP**

`pixelarter` is a localized restoration and discretization tool designed to bring almost-pixel-art (or degraded pixel-art) images to a pixel-perfect state.

**What this is NOT:**
- This is NOT an image generator.
- This is NOT a "photo to pixel-art" stylization filter.

**What this IS:**
- A restoration, cleanup, and discretization tool for images that are *already* very close to pixel art (e.g., scaled-up pixel art with bilinear artifacts, slight noise, or color drift).
- The primary focus is **local, patch-based restoration**. The model does not need to understand the global scene; it reconstructs the correct pixel structure and clean discrete colors within small patches.
- The ultimate goal is **pixel-perfect output**.
- Currently, the baseline model operates in RGB space, but the architecture is designed to be compatible with a future **palette-aware mode** (where the output is palette indices).

## Pixelarter Curator

[Curator in Pixelarter Lab](docs/curator.md) can collect new pixel art daily, check duplicates and protected sets, compare restoration opportunities across sources and present 24 candidates for review. Approved works with documented provenance can enter the training draft even if the artist is unknown. Independent evaluation requires verified authorship. It runs locally on CPU.

## Training hardware

The [offline GPU planner](docs/gpu-planner.md) compares Stage 9 configurations against memory, time and cost limits using previous runs and a local model graph.

## Project Setup

The project uses a standard `pyproject.toml` setup.

### Environment Installation

1. Create a virtual environment (e.g., using `venv` or `conda`). Recommended: Python 3.11+.
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```
2. Install the project in editable mode with dependencies:
   ```bash
   pip install -e .
   ```
3. (Optional) Install development dependencies (for testing and linting):
   ```bash
   pip install -e ".[dev]"
   ```

## Running the Baseline

### Training

See [Unified Stage 8.5](docs/stage85.md) for the matched restoration experiments and offline Lab Metrics v2.
See [Unified Stage 8.6](docs/stage86.md) for matched thin-stroke experiments and Lab diagnostics.

To run the baseline training on synthetic degraded pairs:
1. Put your clean pixel-art target images in a folder (e.g., `data/raw/`).
2. Update the config file at `configs/baseline_train.yaml` with the correct path to your data.
3. Run the training script:
   ```bash
   python scripts/train.py --config configs/baseline_train.yaml
   ```

For a canonical corpus, set `dataset.data_dir` to the directory for the training split
(for example, `data/corpus-v1/train/pixelart`) and
`dataset.source_format` to `pixelart`. This requires at least one `.pixelart` file.
The default `auto` uses canonical files if present under the selected directory and otherwise
uses raster images. Use `raster` to select PNG/JPEG explicitly. The RGB trainer accepts all three settings.
An empty or missing training directory stops the run before it writes a checkpoint.

The default `degradation.profile: baseline` uses the original pipeline. Set
`degradation.profile: clean_weak_mix` to sample a clean patch with probability 25%,
a single Gaussian blur (radius 0.5) with probability 12.5%, a single JPEG pass
(quality 95, 4:4:4) with probability 12.5%, and the original pipeline with probability
50%. The selected profile is recorded in the checkpoint configuration. A resumed run
uses the profile in its new training config.

For nearly clean artwork, set `degradation.profile` to `near_pixelart_v1`.
Each training patch stays on its native grid. The pipeline keeps the input clean
with probability 50%, applies one Gaussian blur with probability 25% (radius
sampled uniformly from 0.25 to 0.5 native pixels), or applies one JPEG pass
with probability 25% (quality 95, 4:4:4 chroma). The target is always clean.
For paired model runs, use the same training split, `training.seed`, patch count,
batch size, and loader settings. Resume each model from its own checkpoint.

For stronger native-grid artifacts without losing 1× pixel positions, set
`degradation.profile` to `near_pixelart_hard_v1`. It samples a clean patch with
probability 20%, a stronger Gaussian blur with probability 30% (radius 0.45 to
0.95 native pixels), a harsh JPEG pass with probability 30% (quality 50 to 80,
80% 4:2:0 / 20% 4:4:4 chroma), or a compound blur + JPEG pass with probability
20% (blur radius 0.35 to 0.75 followed by JPEG quality 55 to 85, 80% 4:2:0 /
20% 4:4:4 chroma).

`near_pixelart_rescale_v1` applies a mild resize to 30% of samples from eligible works.
It reduces the width, height, or both (equally likely when both are eligible), then
returns the work to its original dimensions using bilinear filtering in both passes.
Each selected axis independently loses a whole number of cells between 2% and 5%
of its length. Axes shorter than 20 cells keep their original length. The loader
crops the input after the round trip and takes the clean target at the same position.
The remaining samples, including all works smaller than 20 cells on both axes,
use the `near_pixelart_hard_v1` mix. See `configs/residual_near_pixelart_rescale_train.yaml`.

Use `--resume` to continue from the last completed epoch in `training.save_dir`.

```bash
python scripts/train.py --config configs/baseline_train.yaml --resume
```

To continue a checkpoint from another run, pass its path after `--resume` and choose
a new `training.save_dir`. The first new epoch writes `latest_model.pth` there.
Subsequent restarts use `--resume` alone. The saved weights and Adam state, including the
learning rate, carry over. `training.epochs` is the total target. For example, resuming
after epoch 7 with a target of 10 runs epochs 8 through 10. Repeating the command
after reaching the target leaves the checkpoint intact. Without `--resume`, training starts fresh.
A cosine fork keeps the Adam moments and patch stream. Set `training.lr_schedule: cosine`,
`lr: 0.0001`, `min_lr: 0.00001`, `lr_decay_start_epoch: 60`, and
`lr_decay_end_epoch: 100` in the training section. The starting checkpoint has 60
completed epochs. Keep these settings when saving at 80 and continuing to 100.
The checkpoint records the schedule, the base rate and `last_lr` used for its final epoch.

Set `training.loss: structural_v1` to train RGB models with perceptual Oklab + multi-step
neighbor-difference (`1 px` 8-connected and `2 px` axial) + isolation-safe local-palette
penalties (`L(T, T) = 0`, preserving authorial single-pixel details while suppressing blurry
intermediate colors and stray speckles; see `configs/residual_structural_v1_train.yaml`).
Every completed epoch also records wall-clock timing, throughput (`samples_per_second`),
resumable `cumulative_train_seconds`, peak CUDA memory, and per-epoch history in both
`latest_model.pth["timing"]` and `training_metrics.json`.

The trainer records one global L2 gradient norm per batch after AMP unscaling
and before clipping. Each row in `epoch_history` includes the following fields.

| Field | Meaning |
| --- | --- |
| `grad_norms` | Norms in batch order. A non-finite norm is stored as `null`. |
| `skipped_update_steps` | One-based batch numbers where Adam skipped the update, including AMP overflow. |
| `gradients` | Summary with `steps`, `grad_norm_mean`, `grad_norm_max`, `nonfinite_grad_norms`, `clipped_steps` and `skipped_updates`. |

The mean and maximum use finite norms only. Both are `null` when none are finite.
`clipped_steps` counts finite norms above `training.max_grad_norm` and is zero
when clipping is disabled. A clipped gradient can still produce an update.

For a compact progress report, read `last_gradients` after each epoch. The totals
`recorded_skipped_updates` and `recorded_gradient_steps` cover the epochs with
measurements, including those restored by `--resume`. Older rows retain their
original fields. Use the summary for remote status messages and keep the full
batch history in the training artifacts.

New checkpoints also preserve random state for sampling and degradation. Checkpoints from
older runs resume with fresh randomness, and those containing a `Config` object require
PyTorch 2.5 or later.

The indexed dataset and the RGB trainer reuse decoded `.pixelart` grids and palettes across random
patches. `dataset.pixelart_cache_mib` sets the cache budget per dataset in each loader process.
The default is 32 MiB (128 MiB of cache budget with four workers). Set it to `0` to disable caching.
The loader evicts the least recently used works first and reads oversized works on demand.
File changes invalidate the cached work. Cropping and degradation run on every draw.

#### Indexed training patches

```python
from torch.utils.data import DataLoader
from pixelarter.config import load_config
from pixelarter.data.dataset import IndexedPixelartDataset, collate_indexed_patches

cfg = load_config("configs/baseline_train.yaml")  # Set dataset.data_dir to train/pixelart.
data = IndexedPixelartDataset(cfg.dataset, cfg.degradation)
batch = next(iter(DataLoader(data, batch_size=8, collate_fn=collate_indexed_patches)))
```

Each draw samples a work uniformly and chooses a target on its logical grid. The default sample contains

| Field | Shape | Meaning |
| --- | --- | --- |
| `input_rgb` | 3 × 32 × 32 | Degraded RGB context, float32 in [0, 1] |
| `target_rgb` | 3 × 16 × 16 | Clean RGB center in the same range, with transparent cells rendered black |
| `target_indices` | 16 × 16 | int64 labels in the work's original palette order |
| `palette` | K × 3 | Complete builtin or embedded RGB palette in [0, 1], including unused entries |
| `transparent_mask` | 16 × 16 | True where the target index equals the work's transparent index |
| `transparent_index` | scalar | Original index, or −1 for a work without transparency |
| `valid_mask` | 16 × 16 | True for cells inside the source artwork |

Small works keep their logical cell size. Padding uses the transparent index when available and
repeats edge indices for opaque works. To select visible artwork cells, use
`batch["valid_mask"] & ~batch["transparent_mask"]`. Batching pads palettes to the longest in
the batch. `palette_mask[b, k]` is true for each real palette entry of work `b`.

### Restore near-pixel-art to finished pixel art

`pixelarter restore` samples the source on a logical grid, runs an RGB checkpoint,
and writes either an indexed PNG or a native `.pixelart` file. With a step of
5 source pixels, this command turns a 720×1280 portrait into a 144×256 image.

```bash
pixelarter restore portrait.jpg -o portrait.pixelart --cell-size 5 --config configs/residual_128x16_infer.yaml --checkpoint runs/my-run/weights.pth
```

The default **medoid** is an actual source pixel whose RGB color has the smallest
sum of Euclidean distances to the other samples in the cell. Ties favor the
sample closest to the cell center, then the first in raster order. Add
`--cell-method mean` for the arithmetic-average version using the same palette.
Change the output extension to `.png` for the indexed image.

- Choose `--cell-size` for the artwork. Its default of 1 uses the native grid.
  Cells start at the top left and include partial cells at the right and bottom.
- The palette holds up to `--colors 48` entries by default. Existing visible
  colors are retained if they fit. Larger palettes are estimated from the visible
  cell averages before model inference, identically for both sampling methods.
- RGB samples are weighted by alpha. Cells with at least half opacity coverage
  are visible, and transparent cells share a reserved palette index.
- Use the YAML that matches the weights. The example config uses 128 channels,
  16 residual blocks, 64×64 input tiles and 16×16 output centers.

### Raw RGB inference

To run inference on a single degraded image:
1. Training saves the last completed epoch to `latest_model.pth` in `training.save_dir`
   (by default `runs/baseline`). Checkpoints from earlier versions that stored a
   `Config` object can be opened with PyTorch 2.5 or later.
2. Run the inference script:
   ```bash
   python scripts/infer.py --config configs/baseline_infer.yaml \
       --input data/test_image.png \
       --output data/test_image_restored.png \
       --checkpoint runs/baseline/latest_model.pth
   ```

For raw model RGB on a smaller logical grid, pass `--cell-size N` to the script.
It uses the same medoid default and accepts `--cell-method mean`.

## The `.pixelart` Format

New saves use binary **PXAR v2**. Existing JSON v1 files remain readable.
Each file stores the logical grid, a palette, an optional transparent slot, metadata
and the artist's intended square pixel size (default 2 px). Indices use the minimum
whole number of bits per slot, with a one-bit floor. Automatic lossless compression
selects the smaller of raw rows, zlib rows or zlib 8×8 tiles with clipped edges.

Use `pixelarter palettes --colors` for the builtins, including DawnBringer, Game Boy
(BGB), ZX Spectrum, MSX, Commodore 64, PICO-8, Sweetie 16, ENDESGA 32 and AAP-64.
Choose a matching palette with `import-png -p ID` or project a model prediction with
`restore --palette ID`. By default the artwork embeds its own RGB table.

```bash
pixelarter convert examples/small_builtin.pixelart -o converted.pixelart --pixel-size 4
pixelarter inspect converted.pixelart
pixelarter import-png -i sprite.png -o sprite.pixelart --pixel-size 3 --compression auto
```

The original is preserved by `convert`. Existing corpora need no conversion.
See the [format specification](docs/pixelart_format.md) for wire layout and provenance.

### 1-bit Ink & Paper

A two-slot work can be recolored without changing a single index. **Paper** is
slot 0 and **Ink** is slot 1. The canonical black-and-white pair is still
`mono-v1`. Pick a preset, set either color, or use `transparent` for one slot.

```bash
pixelarter palettes --schemes
pixelarter import-png -i two-colors.png -o art.pixelart --mono
pixelarter convert art.pixelart -o amber.pixelart --scheme amber --add-scheme Night 101828 94e8ff
pixelarter preview amber.pixelart -o try-colors.html
pixelarter export-png -i amber.pixelart -o sprite.png --paper transparent --ink "#ffc060"
```

Open the standalone HTML preview locally to switch schemes, adjust both colors,
swap roles and download a PNG at an integer zoom. The [1-bit guide](docs/pixelart_format.md#1-bit-ink-and-paper)
covers import order, transparency, named variants and compatibility.

### Open .pixelart images in Windows

On Windows x64, install **Pixelarter-Windows-x64.msi** version 0.2.0 or newer to see Explorer thumbnails
and open the original files in Windows Imaging Component (WIC) viewers.
Download the installer from the artifact of a green
[Windows imaging codec build](https://github.com/dok-the-blogger/pixelarter/actions/workflows/windows-codec.yml).
See [Windows installation and compatibility](windows/README.md).

### CLI Usage

The project includes a unified CLI to interact with `.pixelart` files and PNG images.

1. **Importing from PNG**:
   ```bash
   pixelarter import-png -i input.png -o output.pixelart

   # Or, remap explicitly to a builtin palette:
   pixelarter import-png -i input.png -o output.pixelart -p pxa-16-v1
   ```

2. **Exporting to PNG**:
   ```bash
   pixelarter export-png -i input.pixelart -o output.png

   # Optional: override the file setting (use -s 1 for the logical grid)
   pixelarter export-png -i input.pixelart -o output.png -s 4
   ```

3. **Viewing a `.pixelart` file**:
   ```bash
   # Opens the file at the artist's pixel size in the default system viewer
   pixelarter view input.pixelart

   # With grid and custom background mode
   pixelarter view input.pixelart -s 16 --grid --bg-mode checker
   ```

4. **Generating Previews**:
   The `.pixelart` format is logical. For sharing or viewing in external tools (like IrfanView), you can generate a **Preview PNG**.
   ```bash
   # Generate a preview PNG with scale 4
   pixelarter preview input.pixelart -o output.png -s 4

   # Generate a sidecar preview (creates input.preview.png)
   pixelarter preview-sidecar input.pixelart -s 8
   ```
   You can also generate sidecars automatically during import or ingest by adding the `--write-preview` flag.

5. **Inspecting a `.pixelart` file**:
   ```bash
   pixelarter inspect input.pixelart
   ```

6. **Inspecting a PNG & Checking Pixel-Art Perfect Compliance**:
   ```bash
   # Analyzes the PNG and prints an inspection report
   pixelarter inspect-png input.png

   # Strict pixel-art perfect check (exit code 0 on pass, 1 on fail):
   pixelarter check-perfect input.png
   pixelarter check-perfect input.png --allow-upscale --palette pxa-16-v1 --json

   # Equivalent strict flags on inspect-png:
   pixelarter inspect-png input.png --strict --json
   ```

7. **Ingesting a PNG (Gatekeeper Pipeline)**:
   ```bash
   # Evaluates the PNG and creates a .pixelart file ONLY if it is a suitable pixel-art target.
   # Safe normalizations (like cropping transparent borders and collapsing strict upscales) are automatically applied.
   pixelarter ingest-png input.png -o output.pixelart --report ingest_report.json
   ```

   For detailed rules and heuristics about the ingest process, refer to the [Ingest Pipeline Documentation](docs/ingest_pipeline.md).
   For more on the viewing and preview philosophy, see the [Viewing and Previews Documentation](docs/viewing_and_preview.md).

## Measuring restoration quality

Run `pixelarter evaluate path/to/corpus/manifest.json --report nearest.json` for a nearest-palette baseline on held-out works. Supply `--config` and `--checkpoint` to compare the RGB model on identical inputs. The report includes contour accuracy and changes on clean inputs. [Evaluation protocol and examples](docs/evaluation.md)

## Roadmap

See [docs/roadmap.md](docs/roadmap.md) for the development stages and future plans.

### Калибровка calib43

`pixelarter.calib43` оценивает 43 исходные работы на тех же девяти вариантах
искажений, что и calib45. Порядок работ и контрольные суммы заданы в
`src/pixelarter/calib43/benchmark.json`. Исключены два дробно увеличенных
фона Cave Story, `cavestory-nx__startup` и `cavestory-nx__bg`. В сравнении
387 входов и 774 проверки двух опорных моделей. Исходный calib45 по-прежнему
доступен для сравнения на 405 входах.
