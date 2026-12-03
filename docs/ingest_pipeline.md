# Ingest & Pixel-Art Perfect Validation Pipeline

The ingest pipeline is a "gatekeeper" designed to verify whether raster images fed into `pixelarter` are clean, discrete pixel art, and optionally enforce strict **"pixel-art perfect"** validation.

Its primary job is NOT to restore or stylize a photograph into pixel art, nor is it to guess how a badly ruined image should look. Instead, its job is to:
1. Filter out inappropriate or degraded images (continuous textures, noise, RGB anti-aliasing, mixels, shifted/cropped grids, dirty alpha).
2. Accept clean pixel-art images and verify strict pixel-art-perfect compliance.
3. Automatically apply **Safe Normalizations** to mechanical issues during ingest.

## CLI Commands: `inspect-png`, `check-perfect`, and `ingest-png`

- `inspect-png`: Runs heuristic and structural analysis and prints a detailed report (`--json` supported). Does not modify files. Supports `--strict` (exit code `1` if not pixel-perfect), `--allow-upscale`, `--palette <id>`, and `--max-scale-candidate` (default: `16`).
- `check-perfect`: Strict shortcut for pixel-art-perfect validation. Exits with code `0` if the image is pixel-perfect and `1` otherwise. Supports `--json`, `--allow-upscale`, `--palette <id>`, and `--max-scale-candidate`.
- `ingest-png`: Analyzes the PNG and, if accepted, safely applies mechanical normalizations to convert it into `.pixelart`.

## Heuristic Score, `pixel_perfect`, and Verdict System

Every image is assigned a score (`0` to `100`), a boolean `pixel_perfect` flag, and one of three verdicts:
- `accepted`: Clean, discrete pixel art requiring no normalizations.
- `accepted_with_normalization`: Acceptable pixel art with minor mechanical issues (e.g., transparent borders or strict integer upscales) that can be safely normalized.
- `rejected`: Failed a hard rule, dropped below the acceptance score, or failed strict pixel-art-perfect validation.

### Validation Checks & Rejection Criteria

1. **Color Count & Rare-Color Noise (`analyze_colors`)**: Flags > 256 unique opaque colors or a high ratio of rare fringe colors.
2. **Alpha Cleanliness (`analyze_alpha`)**: Distinguishes `none`, `binary` (`0`/`255`), `dirty` edge anti-aliasing, and `semi-transparent`.
3. **Arbitrary Integer Scale & Shifted/Cropped Grid (`detect_integer_scale`, `detect_shifted_grid`)**: Detects strict or near-integer upscales up to `--max-scale-candidate` (default `16x`), as well as phase-shifted or edge-cropped grids (`grid_phase_offset`).
4. **Mixed Pixel Sizes / Mixels (`detect_mixels`)**: Detects images built on a dominant coarse pixel grid (`>= 2x`) that contain crisp off-grid finer pixel details.
5. **Opaque-Background RGB Anti-Aliasing / Blur (`analyze_rgb_antialiasing`)**: Detects intermediate linear-blend edge pixels along high-contrast opaque borders even when alpha is fully opaque and total colors remain `<= 256`.
6. **Discreteness (`analyze_discreteness`)**: Flags continuous textures (`flat_ratio < 0.2`).
7. **Structural Metrics (`analyze_orphans`, `analyze_doubles`)**: Tracks isolated 1px orphan pixels (and single-occurrence stray noise orphans) plus advisory 2x2 L-corner double counts.
8. **Target Builtin Palette Compliance (`--palette <id>`)**: Optionally enforces exact RGB compliance against a builtin palette (e.g. `pxa-16-v1`, `pxa-32-v1`).

In **strict mode** (`--strict` or `check-perfect`), any warning, defect, or required normalization fails validation (`pixel_perfect = false`, `verdict = rejected`, exit code `1`). Pass `--allow-upscale` if clean unshifted nearest-neighbor `Nx` upscales should be treated as pixel-perfect.

For an exact, aligned enlargement, inspection measures color frequencies, edges, isolated pixels and mixels on the recovered 1× grid. Their counts and ratios match those of the original sprite. The input grid's scale and phase are reported in source pixels. If a larger shifted or cropped grid also fits, it takes precedence over a smaller aligned scale. Strict validation rejects that crop, and ordinary ingest skips scale collapse.

## Safe Normalizations

The normalizations performed during `ingest-png` are strictly non-destructive:
1. **Crop Transparent Border**: Removes entirely empty transparent margins.
2. **Collapse Integer Upscale**: Collapses strict unshifted nearest-neighbor integer upscales back to their canonical `1x` logical grid.
3. **Optional Binarize Alpha (`--binarize-alpha`)**: Forces semi-transparent pixels to `0` or `255` when explicitly allowed.
4. **Optional Near-Color Merge (`--allow-near-color-merge`)**: Conservatively merges nearly identical colors prior to upscale checks when explicitly allowed.

Any changes applied are documented in the `--report` JSON.
