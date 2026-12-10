import assert from "node:assert/strict";
import test from "node:test";
import {
  createPaletteExtractor,
  extractCandidatePalette,
  roundHalfToEven,
} from "../space/palette-extractor.mjs";

test("roundHalfToEven matches IEEE 754 / PyTorch banker rounding", () => {
  assert.equal(roundHalfToEven(0.5), 0);
  assert.equal(roundHalfToEven(1.5), 2);
  assert.equal(roundHalfToEven(2.5), 2);
  assert.equal(roundHalfToEven(3.5), 4);
  assert.equal(roundHalfToEven(2.4999), 2);
  assert.equal(roundHalfToEven(2.5001), 3);
});

test("createPaletteExtractor clears usedBuckets cleanly with zero state leakage", () => {
  const extractor = createPaletteExtractor(64 * 64);

  const patchA = new Float32Array(3 * 64 * 64);
  for (let i = 0; i < 64 * 64; i++) {
    patchA[i] = 0.85;
    patchA[64 * 64 + i] = 0.15;
    patchA[2 * 64 * 64 + i] = 0.25;
  }
  const patchB = new Float32Array(3 * 64 * 64);
  for (let i = 0; i < 64 * 64; i++) {
    patchB[i] = ((i * 7) % 256) / 255;
    patchB[64 * 64 + i] = ((i * 13) % 256) / 255;
    patchB[2 * 64 * 64 + i] = ((i * 29) % 256) / 255;
  }

  const firstA = extractor.extract(patchA, 64, 64, 48, true);
  const firstB = extractor.extract(patchB, 64, 64, 48, true);
  const secondA = extractor.extract(patchA, 64, 64, 48, true);
  const secondB = extractor.extract(patchB, 64, 64, 48, true);

  assert.equal(firstA.length, 144);
  assert.deepEqual(Array.from(firstA), Array.from(secondA));
  assert.deepEqual(Array.from(firstB), Array.from(secondB));
});

test("extractCandidatePalette captures rare 1px high-contrast accent in FPS half", () => {
  const patch = new Float32Array(3 * 64 * 64);
  for (let i = 0; i < 64 * 64; i++) {
    patch[i] = 0.1;
    patch[64 * 64 + i] = 0.15;
    patch[2 * 64 * 64 + i] = 0.2;
  }
  // Place a single bright magenta 1px outlier at (32, 32).
  const accentIdx = 32 * 64 + 32;
  patch[accentIdx] = 1.0;
  patch[64 * 64 + accentIdx] = 0.0;
  patch[2 * 64 * 64 + accentIdx] = 1.0;

  const pal = extractCandidatePalette(patch, 64, 64, 48, true);
  let foundAccent = false;
  for (let k = 0; k < 48; k++) {
    if (Math.abs(pal[k * 3] - 1.0) < 1e-5 && Math.abs(pal[k * 3 + 1]) < 1e-5 && Math.abs(pal[k * 3 + 2] - 1.0) < 1e-5) {
      foundAccent = true;
      break;
    }
  }
  assert.ok(foundAccent, "Expected 1px magenta accent to be captured in 48-color candidate palette");
});
