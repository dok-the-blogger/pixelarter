import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { createPaletteExtractor as createModulePaletteExtractor } from "../space/palette-extractor.mjs";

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
  Object,
  Array,
  Int32Array,
  Float64Array,
  Float32Array,
  Uint8Array,
  Uint8ClampedArray,
  ArrayBuffer,
  Error,
  Promise,
  URL,
  setTimeout,
  AbortController,
};
vm.runInNewContext(sourceCode, sandbox, { filename: uiPath });
const {
  paletteFor,
  floatToByte,
  validateModelConfig,
  formatModelSummary,
  resolveSignedSpaceUrl,
  fetchSpaceAsset,
  createPaletteExtractor,
  buildWorkerSource,
  createCascadeDispatcher,
} = sandbox;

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
const cascadeCfg = {
  pipeline: "two_pass_cascade",
  cascade_id: "stage7-plus-stage81-pass2",
  display_name: "Stage 7 → Stage 8.1 Two-Pass Cascade",
  passes: [
    {
      id: "pass1",
      label: "stage7-attractor-gated128x16",
      onnx_file: "model_pass1.onnx",
      input_size: 64,
      target_size: 16,
      epochs_completed: 32,
      supports_polish: true,
      default_polish: 1.0,
      requires_palette: false,
      model: { name: "polished_gated_cnn" },
    },
    {
      id: "pass2",
      label: "stage81-pass2-refiner64x8",
      onnx_file: "model_pass2.onnx",
      input_size: 64,
      target_size: 16,
      epochs_completed: 40,
      supports_polish: true,
      default_polish: 1.0,
      requires_palette: true,
      palette_size: 48,
      palette_fine_buckets: true,
      model: { name: "palette_refiner_cnn" },
    },
  ],
};
{
  assert.equal(validateModelConfig(cascadeCfg), true);
  const summary = formatModelSummary(cascadeCfg);
  assert.ok(summary.includes("polished_gated_cnn") && summary.includes("palette_refiner_cnn"));
  assert.equal(validateModelConfig({ pipeline: "two_pass_cascade", passes: [] }), false);
  console.log("PASS two-pass cascade config validation");
}

// 5. Private HF Space __sign authorization: ALLOW same-origin retry on 401, DENY cross-origin leakage.
{
  const pageHref = "https://doktheblogger-pixelarter.static.hf.space/index.html?__sign=secret_jwt_token";
  assert.equal(
    resolveSignedSpaceUrl("./model_pass1.onnx", pageHref),
    "https://doktheblogger-pixelarter.static.hf.space/model_pass1.onnx?__sign=secret_jwt_token"
  );
  // DENY cross-origin token leakage.
  assert.equal(resolveSignedSpaceUrl("https://cdn.jsdelivr.net/npm/ort.mjs", pageHref), null);
  assert.equal(resolveSignedSpaceUrl("https://evil.example/model.onnx", pageHref), null);

  const seenUrls = [];
  const fakeFetch = async (u) => {
    seenUrls.push(String(u));
    if (String(u).includes("__sign=secret_jwt_token")) {
      return { ok: true, status: 200, arrayBuffer: async () => new Uint8Array([1, 2, 3, 4]).buffer };
    }
    return { ok: false, status: 401 };
  };
  const okRes = await fetchSpaceAsset("./model_pass1.onnx", { cache: "no-cache" }, fakeFetch, pageHref);
  assert.equal(okRes.status, 200);
  assert.equal(seenUrls.length, 2);

  const crossUrls = [];
  const crossRes = await fetchSpaceAsset(
    "https://evil.example/steal.onnx",
    { cache: "no-cache" },
    async (u) => {
      crossUrls.push(String(u));
      return { ok: false, status: 401 };
    },
    pageHref
  );
  assert.equal(crossRes.status, 401);
  assert.equal(crossUrls.length, 1);
  assert.ok(!crossUrls[0].includes("__sign"));
  console.log("PASS private HF Space __sign auth (ALLOW same-origin 401 retry, DENY cross-origin leakage)");
}

// 6. Bit-for-bit parity between embedded UI createPaletteExtractor and standalone palette-extractor.mjs.
{
  const uiExt = createPaletteExtractor(64 * 64);
  const modExt = createModulePaletteExtractor(64 * 64);
  const patch = new Float32Array(3 * 64 * 64);
  for (let i = 0; i < patch.length; i++) {
    patch[i] = ((i * 73 + 19) % 257) / 256;
  }
  const a = uiExt.extract(patch, 64, 64, 48, true);
  const b = modExt.extract(patch, 64, 64, 48, true);
  assert.deepEqual(Array.from(a), Array.from(b));
  console.log("PASS bit-for-bit parity between embedded UI extractor and palette-extractor.mjs");
}

// 7. Self-contained Blob Worker source evaluates in isolated VM and resiliently falls back on Worker crash.
{
  const workerCode = buildWorkerSource();
  const posted = [];
  const workerSelf = {
    postMessage(msg) {
      posted.push(msg);
    },
  };
  const isolated = {
    self: workerSelf,
    Math,
    Number,
    Object,
    Array,
    Map,
    Set,
    Int32Array,
    Float32Array,
    Float64Array,
    Uint8ClampedArray,
    Error,
    Promise,
    Date,
  };
  vm.runInNewContext(workerCode, isolated, { filename: "blob-worker.mjs" });
  assert.equal(typeof workerSelf.onmessage, "function");
  await workerSelf.onmessage({ data: { type: "init", id: 1, config: cascadeCfg, modelBuffers: {} } });
  assert.equal(posted[0].type, "ready");
  assert.equal(posted[0].id, 1);

  // Simulate exact HF private Space Worker crash (onerror firing plain Event with undefined message)
  // and verify seamless fallback to non-blocking main-thread two-pass cascade execution!
  function makeMockOrt() {
    class Tensor {
      constructor(type, data, dims) {
        this.type = type;
        this.data = Float32Array.from(data);
        this.dims = dims;
      }
      async getData() {
        return this.data;
      }
      dispose() {}
    }
    return {
      env: { wasm: {} },
      Tensor,
      InferenceSession: {
        async create(bytes) {
          const tag = new Uint8Array(bytes)[0];
          const isPass2 = tag === 2;
          return {
            inputNames: isPass2 ? ["input", "palette", "polish"] : ["input", "polish"],
            outputNames: ["output"],
            async run(feeds) {
              const x = feeds.input.data;
              const n = 64;
              const t = 16;
              const before = 24;
              const out = new Float32Array(3 * t * t);
              const shift = isPass2 ? (feeds.palette.data[0] * 0.0 + 2 / 255) : 4 / 255;
              for (let c = 0; c < 3; c++) {
                for (let y = 0; y < t; y++) {
                  for (let i = 0; i < t; i++) {
                    const v = x[c * n * n + (before + y) * n + before + i];
                    out[c * t * t + y * t + i] = Math.min(1, v + shift);
                  }
                }
              }
              return { output: new Tensor("float32", out, [1, 3, t, t]) };
            },
            async release() {},
          };
        },
      },
    };
  }

  let workerAttempts = 0;
  const dispatcher = createCascadeDispatcher({
    yieldStep: () => Promise.resolve(),
    fetchAsset: async (relPath) => {
      const tag = relPath.includes("pass2") ? 2 : 1;
      return { ok: true, status: 200, arrayBuffer: async () => new Uint8Array([tag, 0, 0, 0]).buffer };
    },
    createWorker: () => {
      workerAttempts++;
      const fakeWorker = {
        onmessage: null,
        onerror: null,
        postMessage() {
          // Simulate browser firing worker.onerror(Event) with no message (exact user bug report!)
          setTimeout(() => fakeWorker.onerror?.({ type: "error" }), 0);
        },
        terminate() {},
      };
      return fakeWorker;
    },
    importOrt: async () => makeMockOrt(),
  });

  const im = makeRgba(16, 16);
  for (let y = 0; y < 16; y++) {
    for (let x = 0; x < 16; x++) {
      setPx(im, x, y, 100, 120, 140, 255);
    }
  }
  const inferRes = await dispatcher.infer(cascadeCfg, {
    width: 16,
    height: 16,
    rgba: im.data,
    backendChoice: "auto",
  });
  assert.equal(workerAttempts, 1);
  assert.equal(dispatcher.isWorkerDisabled(), true);
  assert.equal(inferRes.stats.tiles, 2); // 1 tile in Pass 1 + 1 tile in Pass 2
  const outPx = new Uint8ClampedArray(inferRes.rgbaBuffer);
  // 100 + 4 (pass1) + 2 (pass2) = 106
  assert.equal(outPx[0], 106);
  assert.equal(outPx[1], 126);
  assert.equal(outPx[2], 146);
  console.log("PASS isolated Blob Worker source + seamless fallback when Worker fires onerror(Event)");
}


// Test 12: Cancel during model download aborts immediately and allows a clean retry
{
  const cascadeCfg = {
    pipeline: "two_pass_cascade",
    passes: [
      { id: "pass1", label: "Pass 1", onnx_file: "pass1.onnx", input_size: 16, target_size: 16, palette_size: 0, palette_version: 0 },
      { id: "pass2", label: "Pass 2", onnx_file: "pass2.onnx", input_size: 16, target_size: 16, palette_size: 0, palette_version: 0 },
    ],
  };

  let fetchCalls = 0;
  let abortedSignals = 0;
  let workerCreated = 0;
  let resolveSlowFetch = null;

  const dispatcher = createCascadeDispatcher({
    yieldStep: () => Promise.resolve(),
    fetchAsset: async (relPath, init) => {
      fetchCalls++;
      if (fetchCalls === 1) {
        return await new Promise((resolve, reject) => {
          resolveSlowFetch = () =>
            resolve({ ok: true, status: 200, arrayBuffer: async () => new Uint8Array([1, 0, 0, 0]).buffer });
          init?.signal?.addEventListener("abort", () => {
            abortedSignals++;
            const err = new Error("Aborted");
            err.name = "AbortError";
            reject(err);
          });
        });
      }
      const tag = relPath.includes("pass2") ? 2 : 1;
      return { ok: true, status: 200, arrayBuffer: async () => new Uint8Array([tag, 0, 0, 0]).buffer };
    },
    createWorker: () => {
      workerCreated++;
      return null;
    },
    importOrt: async () => ({
      env: { wasm: {} },
      Tensor: class Tensor {
        constructor(type, data, dims) {
          this.type = type;
          this.data = data;
          this.dims = dims;
        }
        async getData() {
          return this.data;
        }
      },
      InferenceSession: {
        async create() {
          return {
            inputNames: ["input"],
            outputNames: ["output"],
            async run(feeds) {
              return { output: feeds.input };
            },
            async release() {},
          };
        },
      },
    }),
  });

  const im = makeRgba(16, 16);
  setPx(im, 0, 0, 100, 120, 140, 255);

  const firstRun = dispatcher.infer(cascadeCfg, {
    width: 16,
    height: 16,
    rgba: im.data,
    backendChoice: "wasm",
  });
  await Promise.resolve();
  dispatcher.cancel();
  await assert.rejects(firstRun, (err) => err?.cancelled === true && err?.message === "Cancelled");
  assert.equal(abortedSignals, 1, "Expected AbortController signal to abort in-flight model download");
  assert.equal(workerCreated, 0, "Worker must not be created after cancellation during download");
  if (resolveSlowFetch) resolveSlowFetch();

  // Subsequent run must succeed cleanly without poisoned model cache
  const retryRes = await dispatcher.infer(cascadeCfg, {
    width: 16,
    height: 16,
    rgba: im.data,
    backendChoice: "wasm",
  });
  assert.equal(retryRes.stats.tiles, 2);
  console.log("PASS Cancel during model download aborts immediately and allows clean retry");
}

// Test 13: Cancel between Pass 1 and Pass 2 ONNX session creation aborts before inference starts
{
  const cascadeCfg = {
    pipeline: "two_pass_cascade",
    passes: [
      { id: "pass1", label: "Pass 1", onnx_file: "pass1.onnx", input_size: 16, target_size: 16, palette_size: 0, palette_version: 0 },
      { id: "pass2", label: "Pass 2", onnx_file: "pass2.onnx", input_size: 16, target_size: 16, palette_size: 0, palette_version: 0 },
    ],
  };

  let sessionsCreated = 0;
  let tilesExecuted = 0;
  let dispatcherRef = null;

  dispatcherRef = createCascadeDispatcher({
    yieldStep: () => Promise.resolve(),
    fetchAsset: async (relPath) => {
      const tag = relPath.includes("pass2") ? 2 : 1;
      return { ok: true, status: 200, arrayBuffer: async () => new Uint8Array([tag, 0, 0, 0]).buffer };
    },
    createWorker: () => null,
    importOrt: async () => ({
      env: { wasm: {} },
      Tensor: class Tensor {
        constructor(type, data, dims) {
          this.type = type;
          this.data = data;
          this.dims = dims;
        }
        async getData() {
          return this.data;
        }
      },
      InferenceSession: {
        async create() {
          sessionsCreated++;
          if (sessionsCreated === 1) {
            dispatcherRef.cancel();
          }
          return {
            inputNames: ["input"],
            outputNames: ["output"],
            async run(feeds) {
              tilesExecuted++;
              return { output: feeds.input };
            },
            async release() {},
          };
        },
      },
    }),
  });

  const im = makeRgba(16, 16);
  setPx(im, 0, 0, 100, 120, 140, 255);

  await assert.rejects(
    dispatcherRef.infer(cascadeCfg, { width: 16, height: 16, rgba: im.data, backendChoice: "wasm" }),
    (err) => err?.cancelled === true && err?.message === "Cancelled"
  );
  assert.equal(sessionsCreated, 1, "Pass 2 session creation must not start after cancellation");
  assert.equal(tilesExecuted, 0, "No tiles may execute after cancellation during session setup");
  console.log("PASS Cancel between Pass 1 and Pass 2 session creation stops cleanly");
}
