import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

const uiPath = path.resolve(
  import.meta.dirname ?? path.dirname(new URL(import.meta.url).pathname),
  "../space/pixelarter-ui-v7.js"
);
const sourceCode = fs.readFileSync(uiPath, "utf-8");
const sandbox = {
  console,
  Math,
  Number,
  Set,
  Map,
  Array,
  Float64Array,
  Float32Array,
  Uint8ClampedArray,
  Error,
  Promise,
  setTimeout,
};
vm.runInNewContext(sourceCode, sandbox, { filename: uiPath });
const { paletteFor, floatToByte, validateModelConfig, formatModelSummary } = sandbox;

function makeRgba(width, height) {
  return { width, height, data: new Uint8ClampedArray(width * height * 4) };
}

function setPx(im, x, y, r, g, b, a = 255) {
  const idx = (y * im.width + x) * 4;
  im.data[idx] = r;
  im.data[idx + 1] = g;
  im.data[idx + 2] = b;
  im.data[idx + 3] = a;
}

function nearestRgbDistance(target, palette) {
  let best = Infinity;
  for (const c of palette) {
    const d = Math.hypot(c[0] - target[0], c[1] - target[1], c[2] - target[2]);
    if (d < best) best = d;
  }
  return best;
}

// 1. ALLOW test: 240x240 image with 50 distinct large base blocks + 2 red eye pixels [235, 20, 30], limit=45.
{
  const w = 240;
  const h = 240;
  const im = makeRgba(w, h);
  const baseColors = [];
  for (let ir = 0; ir < 5; ir++) {
    for (let ig = 0; ig < 5; ig++) {
      for (let ib = 0; ib < 2; ib++) {
        baseColors.push([16 + ir * 28, 24 + ig * 50, 32 + ib * 160]);
      }
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = Math.min(49, Math.floor((y / h) * 10) * 5 + Math.floor((x / w) * 5));
      const c = baseColors[idx];
      setPx(im, x, y, c[0], c[1], c[2]);
    }
  }
  const redEye = [235, 20, 30];
  setPx(im, 100, 100, ...redEye);
  setPx(im, 112, 100, ...redEye);

  const withoutProtection = paletteFor(im, im, 45, false);
  const withProtection = paletteFor(im, im, 45, true);

  const errOld = nearestRgbDistance(redEye, withoutProtection);
  const errNew = nearestRgbDistance(redEye, withProtection);
  assert.ok(errOld > 80, `Expected unprotected palette to drop red accent (got err=${errOld.toFixed(1)})`);
  assert.ok(errNew < 8, `Expected protected palette to preserve 2px red accent (got err=${errNew.toFixed(1)})`);
  assert.ok(withProtection.length <= 45, `Palette exceeded limit: ${withProtection.length}`);
  console.log(`PASS 1px accent rescue: unprotected ΔRGB=${errOld.toFixed(1)} -> protected ΔRGB=${errNew.toFixed(1)} (${withProtection.length} colors)`);
}

// 2. DENY / clean exact-palette fast path.
{
  const clean = makeRgba(16, 16);
  for (let y = 0; y < 16; y++) {
    for (let x = 0; x < 16; x++) {
      const v = (x + y) % 4 === 0 ? [10, 20, 30] : [200, 210, 220];
      setPx(clean, x, y, ...v);
    }
  }
  const pal = paletteFor(clean, clean, 16, true);
  assert.equal(pal.length, 2);
  console.log("PASS exact-palette fast path: 2 colors preserved verbatim");
}

// 3. floatToByte rounding eliminates -0.5 LSB bias.
{
  assert.equal(floatToByte(128 / 255 - 1e-6), 128);
  assert.equal(floatToByte(1.0), 255);
  assert.equal(floatToByte(0.0), 0);
  assert.equal(floatToByte(-0.1), 0);
  assert.equal(floatToByte(1.2), 255);
  console.log("PASS floatToByte rounding: zero -1 LSB bias");
}

// 4. Two-pass cascade config validation & summary formatting.
{
  const cascadeCfg = {
    pipeline: "two_pass_cascade",
    cascade_id: "stage7-plus-stage81-pass2",
    display_name: "Stage 7 → Stage 8.1 Two-Pass Cascade",
    passes: [
      { onnx_file: "model_pass1.onnx", input_size: 64, target_size: 16, epochs_completed: 32, model: { name: "polished_gated_cnn" } },
      { onnx_file: "model_pass2.onnx", input_size: 64, target_size: 16, epochs_completed: 40, model: { name: "palette_refiner_cnn" } },
    ],
  };
  assert.equal(validateModelConfig(cascadeCfg), true);
  const summary = formatModelSummary(cascadeCfg);
  assert.ok(summary.includes("polished_gated_cnn") && summary.includes("palette_refiner_cnn"));
  assert.equal(validateModelConfig({ pipeline: "two_pass_cascade", passes: [] }), false);
  console.log("PASS two-pass cascade config validation");
}
