// Web Worker for non-blocking, cancellable two-pass Pixelarter ONNX inference (WebGPU / WASM).
import { createPaletteExtractor } from "./palette-extractor.mjs";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.webgpu.min.mjs";
const ORT_WASM_PATHS = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";

let ort = null;
let config = null;
let runtimePromise = null;
const modelBytesMap = new Map(); // passId -> ArrayBuffer
const backendSessions = new Map(); // `${kind}:${passId}` -> Promise<InferenceSession>
let verifiedBackend = null;
let activeRunId = 0;
let cancelledRunId = 0;

function clamp(n, a, b) {
  return Math.min(b, Math.max(a, n));
}

function floatToByte(v) {
  return Math.round(clamp(v, 0, 1) * 255);
}

function reflect(i, n) {
  if (n === 1) return 0;
  const p = 2 * (n - 1);
  i = ((i % p) + p) % p;
  return i < n ? i : p - i;
}

export function resolveSignedSpaceUrl(relPath, baseUrl) {
  const base = new URL(baseUrl);
  const target = new URL(relPath, base);
  if (target.origin === base.origin) {
    const sign = base.searchParams.get("__sign");
    if (sign && !target.searchParams.has("__sign")) {
      target.searchParams.set("__sign", sign);
    }
  }
  return target.toString();
}

function getPasses(cfg) {
  if (cfg.pipeline === "two_pass_cascade" && Array.isArray(cfg.passes) && cfg.passes.length === 2) {
    return cfg.passes;
  }
  return [
    {
      id: "pass1",
      label: cfg.model?.name || "model",
      onnx_file: cfg.onnx_file || "model.onnx",
      onnx_sha256: cfg.onnx_sha256 || null,
      model: cfg.model,
      input_size: cfg.input_size,
      target_size: cfg.target_size,
      supports_polish: Boolean(cfg.supports_polish),
      default_polish: typeof cfg.default_polish === "number" ? cfg.default_polish : 1.0,
      requires_palette: Boolean(cfg.requires_palette),
      palette_size: cfg.palette_size || 48,
      palette_fine_buckets: cfg.palette_fine_buckets !== false,
    },
  ];
}

function makeBackendProbe(n, kind) {
  const x = new Float32Array(3 * n * n);
  for (let c = 0; c < 3; c++) {
    for (let y = 0; y < n; y++) {
      for (let i = 0; i < n; i++) {
        const checker = (Math.floor(i / 4) + Math.floor(y / 4)) % 2;
        const base = kind === 0 ? (checker ? 0.78 : 0.18) : (i + 2 * y + c * 13) % 31 < 15 ? 0.22 : 0.68;
        const noise = (((i * 17 + y * 37 + c * 11 + kind * 23) % 19) - 9) / 255;
        x[c * n * n + y * n + i] = Math.max(0, Math.min(1, base + (c - 1) * 0.07 + noise));
      }
    }
  }
  return x;
}

function compareFloats(a, b) {
  if (a.length !== b.length) throw new Error("Tensor lengths differ");
  let sum = 0;
  let max = 0;
  let changed = 0;
  for (let i = 0; i < a.length; i++) {
    if (!Number.isFinite(a[i]) || !Number.isFinite(b[i])) {
      throw new Error("Non-finite inference result");
    }
    const d = Math.abs(a[i] - b[i]) * 255;
    sum += d;
    if (d > max) max = d;
    if (d >= 1) changed++;
  }
  return { mae: sum / a.length, max, changed };
}

function centerInput(x, n, t) {
  const out = new Float32Array(3 * t * t);
  const before = Math.floor((n - t) / 2);
  for (let c = 0; c < 3; c++) {
    for (let y = 0; y < t; y++) {
      for (let i = 0; i < t; i++) {
        out[c * t * t + y * t + i] = x[c * n * n + (before + y) * n + before + i];
      }
    }
  }
  return out;
}

function formatDelta(d) {
  return `MAE ${d.mae.toFixed(4)} /255; max ${d.max.toFixed(4)} /255`;
}

function gpuAdapterName() {
  const info = ort?.env?.webgpu?.adapter?.info;
  return info?.description || [info?.vendor, info?.architecture].filter(Boolean).join(" ") || "browser adapter";
}

async function fetchAndVerifyModel(pass, baseUrl) {
  const plainUrl = new URL(pass.onnx_file, baseUrl).toString();
  let response = await fetch(plainUrl, { cache: "no-cache" });
  if (response.status === 401 || response.status === 403) {
    const signedUrl = resolveSignedSpaceUrl(pass.onnx_file, baseUrl);
    if (signedUrl !== plainUrl) {
      response = await fetch(signedUrl, { cache: "no-cache" });
    }
  }
  if (!response.ok) {
    throw new Error(`Exported model ${pass.onnx_file} not available (${response.status})`);
  }
  const bytes = await response.arrayBuffer();
  if (pass.onnx_sha256 && globalThis.crypto?.subtle) {
    const hash = Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)))
      .map((v) => v.toString(16).padStart(2, "0"))
      .join("");
    if (hash !== pass.onnx_sha256) {
      throw new Error(`Downloaded ONNX checksum for ${pass.onnx_file} does not match config`);
    }
  }
  return bytes;
}

async function loadRuntime(baseUrl) {
  if (!runtimePromise) {
    runtimePromise = (async () => {
      ort = await import(ORT_URL);
      ort.env.wasm.wasmPaths = ORT_WASM_PATHS;
      ort.env.wasm.numThreads = 1;
      const passes = getPasses(config);
      for (let i = 0; i < passes.length; i++) {
        const pass = passes[i];
        if (modelBytesMap.has(pass.id)) continue;
        self.postMessage({
          type: "status",
          text: `Downloading ${pass.onnx_file} (${i + 1} / ${passes.length})…`,
        });
        const bytes = await fetchAndVerifyModel(pass, baseUrl);
        modelBytesMap.set(pass.id, bytes);
      }
    })().catch((e) => {
      runtimePromise = null;
      throw e;
    });
  }
  await runtimePromise;
}

async function createBackendSession(kind, passId) {
  const bytes = modelBytesMap.get(passId);
  if (!bytes) throw new Error(`Model bytes missing for ${passId}`);
  const candidate = await ort.InferenceSession.create(bytes.slice(0), {
    executionProviders: [kind],
  });
  if (kind === "webgpu" && !ort.env.webgpu.device) {
    await candidate.release();
    throw new Error("ONNX Runtime did not initialize a WebGPU device");
  }
  return candidate;
}

async function getBackend(kind, passId, baseUrl) {
  await loadRuntime(baseUrl);
  const key = `${kind}:${passId}`;
  if (!backendSessions.has(key)) {
    const promise = createBackendSession(kind, passId);
    backendSessions.set(key, promise);
    try {
      await promise;
    } catch (e) {
      backendSessions.delete(key);
      throw e;
    }
  }
  return await backendSessions.get(key);
}

async function runSinglePassTensor(session, pass, inputPatch, extractor) {
  const n = pass.input_size;
  const t = pass.target_size;
  const feeds = {};
  const disposables = [];
  let result = null;
  try {
    const inputName = session.inputNames.includes("input") ? "input" : session.inputNames[0];
    const inTensor = new ort.Tensor("float32", inputPatch, [1, 3, n, n]);
    feeds[inputName] = inTensor;
    disposables.push(inTensor);

    if (pass.requires_palette || session.inputNames.includes("palette")) {
      const k = pass.palette_size || 48;
      const fine = pass.palette_fine_buckets !== false;
      const pal = extractor.extract(inputPatch, n, n, k, fine);
      const palTensor = new ort.Tensor("float32", pal, [1, k, 3]);
      feeds.palette = palTensor;
      disposables.push(palTensor);
    }

    if (session.inputNames.includes("polish")) {
      const polishVal = typeof pass.default_polish === "number" ? pass.default_polish : 1.0;
      const polishTensor = new ort.Tensor("float32", Float32Array.of(polishVal), [1, 1, 1, 1]);
      feeds.polish = polishTensor;
      disposables.push(polishTensor);
    }

    result = await session.run(feeds);
    const output = result[session.outputNames[0]];
    if (output.dims.join(",") !== [1, 3, t, t].join(",")) {
      throw new Error(`Unexpected ${pass.id} output shape: ${output.dims.join(",")}`);
    }
    return Float32Array.from(await output.getData());
  } finally {
    for (const d of disposables) d.dispose();
    if (result) {
      for (const v of Object.values(result)) v.dispose();
    }
  }
}

async function verifyBackends(force, baseUrl) {
  if (verifiedBackend && !force) {
    return { selected: verifiedBackend, provider: verifiedBackend === "webgpu" ? `WebGPU · ${gpuAdapterName()}` : "WASM CPU" };
  }
  const passes = getPasses(config);
  const extractor = createPaletteExtractor(Math.max(...passes.map((p) => p.input_size * p.input_size)));
  const sequence = [0, 1, 0];
  const lines = [];
  function log(line) {
    lines.push(line);
    self.postMessage({ type: "backend_log", lines: lines.slice() });
  }

  const cpuReferences = new Map();
  for (const pass of passes) {
    const n = pass.input_size;
    const t = pass.target_size;
    const probes = [makeBackendProbe(n, 0), makeBackendProbe(n, 1)];
    const cpu = await getBackend("wasm", pass.id, baseUrl);
    const ref = [];
    for (const idx of sequence) {
      self.postMessage({
        type: "status",
        text: `Checking WASM CPU · ${pass.id} (${ref.length + 1} / 3)`,
      });
      const out = await runSinglePassTensor(cpu, pass, probes[idx].slice(), extractor);
      ref.push(out);
      log(
        `[${pass.id}] WASM CPU ${ref.length} (input ${idx ? "B" : "A"}) vs input: ${formatDelta(
          compareFloats(out, centerInput(probes[idx], n, t))
        )}`
      );
    }
    const cpuRepeat = compareFloats(ref[0], ref[2]);
    log(`[${pass.id}] WASM A/A repeat: ${formatDelta(cpuRepeat)}`);
    if (cpuRepeat.max > 0.1) throw new Error(`WASM CPU output not repeatable on ${pass.id}`);
    cpuReferences.set(pass.id, { probes, ref });
  }

  if (!globalThis.navigator?.gpu) {
    log("WebGPU unavailable in worker. Selected WASM CPU.");
    verifiedBackend = "wasm";
    return { selected: "wasm", provider: "WASM CPU" };
  }

  let allPassed = true;
  try {
    let adapterLogged = false;
    for (const pass of passes) {
      const n = pass.input_size;
      const t = pass.target_size;
      const { probes, ref } = cpuReferences.get(pass.id);
      const gpu = await getBackend("webgpu", pass.id, baseUrl);
      if (!adapterLogged) {
        log(
          `WebGPU adapter: ${gpuAdapterName()} · storage buffers per shader stage: ${
            ort.env.webgpu.device.limits.maxStorageBuffersPerShaderStage
          }`
        );
        adapterLogged = true;
      }
      const outputs = [];
      for (let k = 0; k < sequence.length; k++) {
        const idx = sequence[k];
        self.postMessage({
          type: "status",
          text: `Checking WebGPU · ${pass.id} (${k + 1} / 3)`,
        });
        const out = await runSinglePassTensor(gpu, pass, probes[idx].slice(), extractor);
        outputs.push(out);
        const delta = compareFloats(out, ref[k]);
        log(
          `[${pass.id}] WebGPU ${k + 1} (input ${idx ? "B" : "A"}) vs input: ${formatDelta(
            compareFloats(out, centerInput(probes[idx], n, t))
          )}`
        );
        log(`  [${pass.id}] WebGPU vs WASM: ${formatDelta(delta)}`);
        if (delta.max > 0.5 || delta.mae > 0.05) allPassed = false;
      }
      const repeat = compareFloats(outputs[0], outputs[2]);
      log(`[${pass.id}] WebGPU A/A repeat: ${formatDelta(repeat)}`);
      if (repeat.max > 0.1) allPassed = false;
    }
    verifiedBackend = allPassed ? "webgpu" : "wasm";
    log(
      allPassed
        ? `PASS · WebGPU agrees with WASM on all ${passes.length} pass graph(s).`
        : "MISMATCH · WebGPU rejected, using WASM CPU instead."
    );
  } catch (e) {
    log(`WebGPU test failed: ${e.message || String(e)}`);
    verifiedBackend = "wasm";
    log("Selected WASM CPU.");
  }

  return {
    selected: verifiedBackend,
    provider: verifiedBackend === "webgpu" ? `WebGPU · ${gpuAdapterName()}` : "WASM CPU",
  };
}

function tileHasVisiblePixels(rgba, w, h, x, y, t) {
  const bh = Math.min(t, h - y);
  const bw = Math.min(t, w - x);
  for (let j = 0; j < bh; j++) {
    for (let i = 0; i < bw; i++) {
      if (rgba[((y + j) * w + x + i) * 4 + 3]) return true;
    }
  }
  return false;
}

function recordFloatDelta(stats, inputRgba, pos, r, g, b) {
  if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) {
    throw new Error("Neural output contains non-finite values");
  }
  if (inputRgba[pos + 3]) {
    const dr = Math.abs(r * 255 - inputRgba[pos]);
    const dg = Math.abs(g * 255 - inputRgba[pos + 1]);
    const db = Math.abs(b * 255 - inputRgba[pos + 2]);
    const max = Math.max(dr, dg, db);
    stats.absSum += dr + dg + db;
    stats.visible++;
    if (max > stats.maxDelta) stats.maxDelta = max;
    if (max > 1e-3) stats.changed++;
    if (max >= 1) stats.changedByOne++;
  }
}

async function runInference({ runId, width, height, rgba, backendChoice, baseUrl }) {
  const passes = getPasses(config);
  const selectedInfo =
    backendChoice === "wasm"
      ? (await loadRuntime(baseUrl), { selected: "wasm", provider: "WASM CPU" })
      : await verifyBackends(false, baseUrl);
  if (backendChoice === "webgpu" && selectedInfo.selected !== "webgpu") {
    throw new Error("WebGPU verification failed. See Backend verification, or choose Auto to restore on CPU.");
  }
  if (cancelledRunId === runId) throw new Error("Cancelled");

  const selected = selectedInfo.selected;
  const provider = selectedInfo.provider;
  const sessions = [];
  for (const pass of passes) {
    if (cancelledRunId === runId) throw new Error("Cancelled");
    sessions.push(await getBackend(selected, pass.id, baseUrl));
  }
  if (cancelledRunId === runId) throw new Error("Cancelled");

  const extractor = createPaletteExtractor(Math.max(...passes.map((p) => p.input_size * p.input_size)));
  const stats = {
    visible: 0,
    changed: 0,
    changedByOne: 0,
    absSum: 0,
    maxDelta: 0,
    tiles: 0,
    milliseconds: 0,
    activeTiles: 0,
  };

  let currentCanvas = new Float32Array(width * height * 3);
  for (let idx = 0; idx < width * height; idx++) {
    const p4 = idx * 4;
    const p3 = idx * 3;
    currentCanvas[p3] = rgba[p4] / 255;
    currentCanvas[p3 + 1] = rgba[p4 + 1] / 255;
    currentCanvas[p3 + 2] = rgba[p4 + 2] / 255;
  }

  const totalPasses = passes.length;
  for (let passIdx = 0; passIdx < totalPasses; passIdx++) {
    const pass = passes[passIdx];
    const session = sessions[passIdx];
    const n = pass.input_size;
    const t = pass.target_size;
    const before = Math.floor((n - t) / 2);
    const totalTiles = Math.ceil(width / t) * Math.ceil(height / t);
    const isFinalPass = passIdx === totalPasses - 1;

    const nextCanvas = currentCanvas.slice();
    const patch = new Float32Array(3 * n * n);
    let done = 0;

    for (let y = 0; y < height; y += t) {
      for (let x = 0; x < width; x += t) {
        if (cancelledRunId === runId) throw new Error("Cancelled");
        if (!tileHasVisiblePixels(rgba, width, height, x, y, t)) {
          done++;
          continue;
        }

        const plane = n * n;
        for (let j = 0; j < n; j++) {
          const ry = reflect(y + j - before, height);
          const rowOff = ry * width;
          const jOff = j * n;
          for (let i = 0; i < n; i++) {
            const rx = reflect(x + i - before, width);
            const src = (rowOff + rx) * 3;
            const dst = jOff + i;
            patch[dst] = currentCanvas[src];
            patch[plane + dst] = currentCanvas[src + 1];
            patch[2 * plane + dst] = currentCanvas[src + 2];
          }
        }

        const activeBefore = stats.changedByOne;
        const started = performance.now();
        const outTile = await runSinglePassTensor(session, pass, patch, extractor);
        stats.tiles++;
        stats.milliseconds += performance.now() - started;

        const bh = Math.min(t, height - y);
        const bw = Math.min(t, width - x);
        const tPlane = t * t;
        for (let j = 0; j < bh; j++) {
          for (let i = 0; i < bw; i++) {
            const tileIdx = j * t + i;
            const r = clamp(outTile[tileIdx], 0, 1);
            const g = clamp(outTile[tPlane + tileIdx], 0, 1);
            const b = clamp(outTile[2 * tPlane + tileIdx], 0, 1);
            const pxIdx = (y + j) * width + (x + i);
            const dst3 = pxIdx * 3;
            nextCanvas[dst3] = r;
            nextCanvas[dst3 + 1] = g;
            nextCanvas[dst3 + 2] = b;
            if (isFinalPass) {
              recordFloatDelta(stats, rgba, pxIdx * 4, r, g, b);
            }
          }
        }
        if (isFinalPass && stats.changedByOne > activeBefore) {
          stats.activeTiles++;
        }

        done++;
        const overallPct = Math.round(((passIdx + done / totalTiles) / totalPasses) * 100);
        const stageTag =
          totalPasses > 1
            ? `Pass ${passIdx + 1}/${totalPasses} (${pass.label}) · ${done}/${totalTiles} tiles · ${overallPct}%`
            : `Neural restoration · ${done} / ${totalTiles} tiles`;
        self.postMessage({
          type: "status",
          text: `${stageTag} · ${provider}`,
        });
      }
    }

    currentCanvas = nextCanvas;
  }

  const outRgba = new Uint8ClampedArray(width * height * 4);
  for (let idx = 0; idx < width * height; idx++) {
    const p4 = idx * 4;
    const p3 = idx * 3;
    outRgba[p4] = floatToByte(currentCanvas[p3]);
    outRgba[p4 + 1] = floatToByte(currentCanvas[p3 + 1]);
    outRgba[p4 + 2] = floatToByte(currentCanvas[p3 + 2]);
    outRgba[p4 + 3] = rgba[p4 + 3];
  }

  return { outRgba, stats, provider };
}

if (typeof self !== "undefined") {
  self.onmessage = async (event) => {
    const msg = event.data;
    try {
      if (msg.type === "init") {
        config = msg.config;
        modelBytesMap.clear();
        backendSessions.clear();
        verifiedBackend = null;
        if (msg.modelBuffers) {
          for (const [k, buf] of Object.entries(msg.modelBuffers)) {
            if (buf) modelBytesMap.set(k, buf);
          }
        }
        self.postMessage({ type: "ready", id: msg.id });
        return;
      }
      if (msg.type === "cancel") {
        cancelledRunId = msg.runId || activeRunId;
        return;
      }
      if (msg.type === "verify_backends") {
        const res = await verifyBackends(Boolean(msg.force), msg.baseUrl);
        self.postMessage({ type: "verify_result", id: msg.id, ...res });
        return;
      }
      if (msg.type === "infer") {
        activeRunId = msg.id;
        const rgba = new Uint8ClampedArray(msg.rgbaBuffer);
        const res = await runInference({
          runId: msg.id,
          width: msg.width,
          height: msg.height,
          rgba,
          backendChoice: msg.backendChoice,
          baseUrl: msg.baseUrl,
        });
        self.postMessage(
          {
            type: "infer_result",
            id: msg.id,
            width: msg.width,
            height: msg.height,
            rgbaBuffer: res.outRgba.buffer,
            stats: res.stats,
            provider: res.provider,
          },
          [res.outRgba.buffer]
        );
        return;
      }
    } catch (e) {
      self.postMessage({
        type: "error",
        id: msg.id,
        cancelled: e?.message === "Cancelled",
        message: e?.message || String(e),
      });
    }
  };
}
