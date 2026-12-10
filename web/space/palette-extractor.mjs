// Deterministic JS port of src/pixelarter/models/palette_refiner.py::extract_candidate_palette.
// Uses preallocated typed buffers and clears only touched buckets for zero-GC tile processing.

const NUM_FINE_BUCKETS = 262144; // 64^3 (6-bit per channel)
const NUM_COARSE_BUCKETS = 32768; // 32^3 (5-bit per channel)

export function roundHalfToEven(v) {
  const f = Math.floor(v);
  const d = v - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return (f & 1) === 0 ? f : f + 1;
}

function srgbToLinearScalar(c) {
  const clamped = c <= 0 ? 0 : c >= 1 ? 1 : c;
  if (clamped <= 0.04045) return clamped / 12.92;
  const base = (clamped + 0.055) / 1.055;
  return Math.pow(base > 1e-8 ? base : 1e-8, 2.4);
}

export function rgbToOklabTriple(r, g, b, out, offset) {
  const lr = srgbToLinearScalar(r);
  const lg = srgbToLinearScalar(g);
  const lb = srgbToLinearScalar(b);

  const lIn = 0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb;
  const mIn = 0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb;
  const sIn = 0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb;

  const lCh = Math.pow(lIn > 1e-8 ? lIn : 1e-8, 1.0 / 3.0);
  const mCh = Math.pow(mIn > 1e-8 ? mIn : 1e-8, 1.0 / 3.0);
  const sCh = Math.pow(sIn > 1e-8 ? sIn : 1e-8, 1.0 / 3.0);

  out[offset] = 0.2104542553 * lCh + 0.7936177850 * mCh - 0.0040720468 * sCh;
  out[offset + 1] = 1.9779984951 * lCh - 2.4285922050 * mCh + 0.4505937099 * sCh;
  out[offset + 2] = 0.0259040371 * lCh + 0.7827717662 * mCh - 0.8086757660 * sCh;
}

export function createPaletteExtractor(maxPixels = 64 * 64) {
  const weightAcc = new Float64Array(NUM_FINE_BUCKETS);
  const sumR = new Float64Array(NUM_FINE_BUCKETS);
  const sumG = new Float64Array(NUM_FINE_BUCKETS);
  const sumB = new Float64Array(NUM_FINE_BUCKETS);

  let capPixels = Math.max(1, maxPixels);
  let usedBuckets = new Int32Array(capPixels);
  let pixelsR = new Float32Array(capPixels);
  let pixelsG = new Float32Array(capPixels);
  let pixelsB = new Float32Array(capPixels);
  let pixelsLab = new Float32Array(capPixels * 3);
  let minDist = new Float32Array(capPixels);

  function ensureCapacity(nPixels) {
    if (nPixels <= capPixels) return;
    capPixels = nPixels;
    usedBuckets = new Int32Array(capPixels);
    pixelsR = new Float32Array(capPixels);
    pixelsG = new Float32Array(capPixels);
    pixelsB = new Float32Array(capPixels);
    pixelsLab = new Float32Array(capPixels * 3);
    minDist = new Float32Array(capPixels);
  }

  /**
   * Extract a deterministic [paletteSize, 3] candidate RGB palette (Float32Array of length 3*K)
   * from a CHW float32 RGB tile in [0, 1].
   */
  function extract(patchCHW, h = 64, w = 64, paletteSize = 48, fineBuckets = true) {
    if (!Number.isInteger(paletteSize) || paletteSize < 2) {
      throw new Error(`paletteSize must be an integer >= 2, got ${paletteSize}`);
    }
    const nPixels = h * w;
    if (patchCHW.length < 3 * nPixels) {
      throw new Error(`Expected CHW buffer of at least ${3 * nPixels} floats, got ${patchCHW.length}`);
    }
    ensureCapacity(nPixels);

    const gOff = nPixels;
    const bOff = 2 * nPixels;

    // 1. Clamp input RGB to [0, 1] and precompute per-pixel OKLab.
    for (let idx = 0; idx < nPixels; idx++) {
      let r = patchCHW[idx];
      let g = patchCHW[gOff + idx];
      let b = patchCHW[bOff + idx];
      r = r <= 0 ? 0 : r >= 1 ? 1 : r;
      g = g <= 0 ? 0 : g >= 1 ? 1 : g;
      b = b <= 0 ? 0 : b >= 1 ? 1 : b;
      pixelsR[idx] = r;
      pixelsG[idx] = g;
      pixelsB[idx] = b;
      rgbToOklabTriple(r, g, b, pixelsLab, idx * 3);
    }

    // 2. Replicate-padded 4-neighbor max diff -> flatness weight -> bucket accumulation.
    const quantMax = fineBuckets ? 63.0 : 31.0;
    const shiftR = fineBuckets ? 12 : 10;
    const shiftG = fineBuckets ? 6 : 5;
    const maxBucket = fineBuckets ? NUM_FINE_BUCKETS - 1 : NUM_COARSE_BUCKETS - 1;
    let usedCount = 0;

    for (let y = 0; y < h; y++) {
      const yu = y > 0 ? y - 1 : 0;
      const yd = y + 1 < h ? y + 1 : h - 1;
      const row = y * w;
      const rowU = yu * w;
      const rowD = yd * w;
      for (let x = 0; x < w; x++) {
        const idx = row + x;
        const r = pixelsR[idx];
        const g = pixelsG[idx];
        const b = pixelsB[idx];

        const iu = rowU + x;
        const id = rowD + x;
        const il = row + (x > 0 ? x - 1 : 0);
        const ir = row + (x + 1 < w ? x + 1 : w - 1);

        const du = Math.max(
          Math.abs(r - pixelsR[iu]),
          Math.abs(g - pixelsG[iu]),
          Math.abs(b - pixelsB[iu])
        );
        const dd = Math.max(
          Math.abs(r - pixelsR[id]),
          Math.abs(g - pixelsG[id]),
          Math.abs(b - pixelsB[id])
        );
        const dl = Math.max(
          Math.abs(r - pixelsR[il]),
          Math.abs(g - pixelsG[il]),
          Math.abs(b - pixelsB[il])
        );
        const dr = Math.max(
          Math.abs(r - pixelsR[ir]),
          Math.abs(g - pixelsG[ir]),
          Math.abs(b - pixelsB[ir])
        );

        const maxNbr = Math.max(Math.max(du, dd), Math.max(dl, dr));
        const flatW = Math.fround(Math.exp(-12.0 * maxNbr));
        const pixelW = fineBuckets
          ? Math.fround(flatW * flatW + 1e-4)
          : Math.fround(flatW + 1e-4);

        let qr = roundHalfToEven(Math.fround(r * quantMax));
        let qg = roundHalfToEven(Math.fround(g * quantMax));
        let qb = roundHalfToEven(Math.fround(b * quantMax));
        qr = qr < 0 ? 0 : qr > quantMax ? quantMax : qr;
        qg = qg < 0 ? 0 : qg > quantMax ? quantMax : qg;
        qb = qb < 0 ? 0 : qb > quantMax ? quantMax : qb;

        const bucket = (qr << shiftR) | (qg << shiftG) | qb;
        if (bucket <= maxBucket) {
          if (weightAcc[bucket] === 0) {
            usedBuckets[usedCount++] = bucket;
          }
          weightAcc[bucket] += pixelW;
          sumR[bucket] += pixelW * r;
          sumG[bucket] += pixelW * g;
          sumB[bucket] += pixelW * b;
        }
      }
    }

    // 3. Select top kFlat buckets matching torch.topk(largest=True, sorted=True) tie-break:
    //    higher weight first; exact ties break by smaller bucket index.
    const kFlat = Math.floor(paletteSize / 2);
    const kFps = paletteSize - kFlat;
    const topBuckets = new Int32Array(kFlat);
    const topWeights = new Float64Array(kFlat);
    const topCount = Math.min(kFlat, usedCount);

    // Partial selection / insertion into sorted top-k list (kFlat = 24, usedCount <= 4096).
    let filled = 0;
    for (let u = 0; u < usedCount; u++) {
      const b = usedBuckets[u];
      const wVal = weightAcc[b];
      if (filled < kFlat) {
        let pos = filled;
        while (
          pos > 0 &&
          (wVal > topWeights[pos - 1] || (wVal === topWeights[pos - 1] && b < topBuckets[pos - 1]))
        ) {
          topWeights[pos] = topWeights[pos - 1];
          topBuckets[pos] = topBuckets[pos - 1];
          pos--;
        }
        topWeights[pos] = wVal;
        topBuckets[pos] = b;
        filled++;
      } else {
        const lastW = topWeights[kFlat - 1];
        const lastB = topBuckets[kFlat - 1];
        if (wVal > lastW || (wVal === lastW && b < lastB)) {
          let pos = kFlat - 1;
          while (
            pos > 0 &&
            (wVal > topWeights[pos - 1] || (wVal === topWeights[pos - 1] && b < topBuckets[pos - 1]))
          ) {
            topWeights[pos] = topWeights[pos - 1];
            topBuckets[pos] = topBuckets[pos - 1];
            pos--;
          }
          topWeights[pos] = wVal;
          topBuckets[pos] = b;
        }
      }
    }

    // 4. Compute flat anchors and reset touched buckets immediately.
    const out = new Float32Array(paletteSize * 3);
    const anchorsLab = new Float32Array(kFlat * 3);

    let fallbackR = 0;
    let fallbackG = 0;
    let fallbackB = 0;
    if (topCount > 0) {
      const b0 = topBuckets[0];
      const d0 = weightAcc[b0] > 1e-8 ? weightAcc[b0] : 1e-8;
      fallbackR = sumR[b0] / d0;
      fallbackG = sumG[b0] / d0;
      fallbackB = sumB[b0] / d0;
    }

    for (let k = 0; k < kFlat; k++) {
      let ar;
      let ag;
      let ab;
      if (k < topCount && topWeights[k] > 0) {
        const b = topBuckets[k];
        const denom = weightAcc[b] > 1e-8 ? weightAcc[b] : 1e-8;
        ar = sumR[b] / denom;
        ag = sumG[b] / denom;
        ab = sumB[b] / denom;
      } else {
        ar = fallbackR;
        ag = fallbackG;
        ab = fallbackB;
      }
      const off = k * 3;
      out[off] = ar <= 0 ? 0 : ar >= 1 ? 1 : ar;
      out[off + 1] = ag <= 0 ? 0 : ag >= 1 ? 1 : ag;
      out[off + 2] = ab <= 0 ? 0 : ab >= 1 ? 1 : ab;
      rgbToOklabTriple(ar, ag, ab, anchorsLab, off);
    }

    // Clear ONLY touched buckets (O(usedCount) instead of O(262144)).
    for (let u = 0; u < usedCount; u++) {
      const b = usedBuckets[u];
      weightAcc[b] = 0;
      sumR[b] = 0;
      sumG[b] = 0;
      sumB[b] = 0;
    }

    // 5. Initial minimum Euclidean distance in OKLab from each pixel to flat anchors.
    const uniqueFlat = Math.max(1, topCount);
    for (let idx = 0; idx < nPixels; idx++) {
      const pOff = idx * 3;
      const pL = pixelsLab[pOff];
      const pa = pixelsLab[pOff + 1];
      const pb = pixelsLab[pOff + 2];
      let bestSq = Infinity;
      for (let k = 0; k < uniqueFlat; k++) {
        const aOff = k * 3;
        const dL = pL - anchorsLab[aOff];
        const da = pa - anchorsLab[aOff + 1];
        const db = pb - anchorsLab[aOff + 2];
        const sq = dL * dL + da * da + db * db;
        if (sq < bestSq) bestSq = sq;
      }
      const d0 = Math.sqrt(bestSq);
      minDist[idx] = d0 < 1e-5 ? 0 : d0;
    }

    // 6. Iterative OKLab Farthest-Point Sampling (kFps = 24 steps).
    for (let step = 0; step < kFps; step++) {
      let farthestIdx = 0;
      let farthestDist = minDist[0];
      for (let idx = 1; idx < nPixels; idx++) {
        const d = minDist[idx];
        if (d > farthestDist) {
          farthestDist = d;
          farthestIdx = idx;
        }
      }
      const outOff = (kFlat + step) * 3;
      const r = pixelsR[farthestIdx];
      const g = pixelsG[farthestIdx];
      const b = pixelsB[farthestIdx];
      out[outOff] = r <= 0 ? 0 : r >= 1 ? 1 : r;
      out[outOff + 1] = g <= 0 ? 0 : g >= 1 ? 1 : g;
      out[outOff + 2] = b <= 0 ? 0 : b >= 1 ? 1 : b;

      if (step + 1 < kFps) {
        const cOff = farthestIdx * 3;
        const cL = pixelsLab[cOff];
        const ca = pixelsLab[cOff + 1];
        const cb = pixelsLab[cOff + 2];
        for (let idx = 0; idx < nPixels; idx++) {
          const pOff = idx * 3;
          const dL = pixelsLab[pOff] - cL;
          const da = pixelsLab[pOff + 1] - ca;
          const db = pixelsLab[pOff + 2] - cb;
          const dNew = Math.sqrt(dL * dL + da * da + db * db);
          if (dNew < minDist[idx]) minDist[idx] = dNew;
        }
      }
    }

    return out;
  }

  return { extract };
}

const defaultExtractor = createPaletteExtractor(64 * 64);

export function extractCandidatePalette(patchCHW, h = 64, w = 64, paletteSize = 48, fineBuckets = true) {
  return defaultExtractor.extract(patchCHW, h, w, paletteSize, fineBuckets);
}
