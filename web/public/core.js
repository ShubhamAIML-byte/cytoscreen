// CytoScreen inference core — pure functions, no DOM (unit-tested in Node against PyTorch).
// Pipeline (identical to the Streamlit/PyTorch app):
//   PIL-style bilinear resize -> /255 -> ImageNet normalise -> ResNet-50 backbone (ONNX, layer4 map)
//   -> global average pool -> linear head.  TTA = mean logits of {orig, h-flip, v-flip}.
//   MC dropout = dropout(p) on pooled features of the original view (timm head dropout).
//   Grad-CAM for a GAP+linear head is exactly ReLU(sum_k W_ck A_k) (alpha_k = W_ck / HW).

// ---------- PIL-compatible bilinear resize (antialiased, like torchvision Resize on PIL images)
function coeffs(inSize, outSize) {
  const scale = inSize / outSize, filterscale = Math.max(scale, 1), support = filterscale, ss = 1 / filterscale;
  const bounds = [], weights = [];
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
    const xmax = Math.min(Math.trunc(center + support + 0.5), inSize) - xmin;
    const w = new Float64Array(xmax);
    let total = 0;
    for (let x = 0; x < xmax; x++) {
      const t = Math.abs((x + xmin - center + 0.5) * ss);
      w[x] = t < 1 ? 1 - t : 0;
      total += w[x];
    }
    if (total) for (let x = 0; x < xmax; x++) w[x] /= total;
    bounds.push([xmin, xmax]);
    weights.push(w);
  }
  return { bounds, weights };
}
const clip8 = v => (v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v));

/** rgba: Uint8ClampedArray (w*h*4) -> Uint8ClampedArray RGB (dw*dh*3). Horizontal pass, then vertical. */
export function resizeBilinear(rgba, w, h, dw, dh) {
  const H = coeffs(w, dw), V = coeffs(h, dh);
  const tmp = new Uint8ClampedArray(dw * h * 3);
  for (let y = 0; y < h; y++)
    for (let xx = 0; xx < dw; xx++) {
      const [xmin, n] = H.bounds[xx], k = H.weights[xx];
      let r = 0, g = 0, b = 0;
      for (let x = 0; x < n; x++) {
        const i = (y * w + xmin + x) * 4;
        r += rgba[i] * k[x]; g += rgba[i + 1] * k[x]; b += rgba[i + 2] * k[x];
      }
      const o = (y * dw + xx) * 3;
      tmp[o] = clip8(r); tmp[o + 1] = clip8(g); tmp[o + 2] = clip8(b);
    }
  const out = new Uint8ClampedArray(dw * dh * 3);
  for (let yy = 0; yy < dh; yy++) {
    const [ymin, n] = V.bounds[yy], k = V.weights[yy];
    for (let x = 0; x < dw; x++) {
      let r = 0, g = 0, b = 0;
      for (let y = 0; y < n; y++) {
        const i = ((ymin + y) * dw + x) * 3;
        r += tmp[i] * k[y]; g += tmp[i + 1] * k[y]; b += tmp[i + 2] * k[y];
      }
      const o = (yy * dw + x) * 3;
      out[o] = clip8(r); out[o + 1] = clip8(g); out[o + 2] = clip8(b);
    }
  }
  return out;
}

/** RGB uint8 (s*s*3) -> Float32Array batch [orig, h-flip, v-flip] in NCHW, ImageNet-normalised. */
export function makeBatch(rgb, s, mean, std) {
  const plane = s * s, out = new Float32Array(3 * 3 * plane);
  for (let v = 0; v < 3; v++)
    for (let y = 0; y < s; y++)
      for (let x = 0; x < s; x++) {
        const sx = v === 1 ? s - 1 - x : x, sy = v === 2 ? s - 1 - y : y;
        const i = (sy * s + sx) * 3;
        for (let c = 0; c < 3; c++) out[v * 3 * plane + c * plane + y * s + x] = (rgb[i + c] / 255 - mean[c]) / std[c];
      }
  return out;
}

// ---------- head, probabilities, uncertainty
export function pool(features, view, D, HW) {
  const p = new Float32Array(D), base = view * D * HW;
  for (let k = 0; k < D; k++) {
    let s = 0;
    for (let j = 0; j < HW; j++) s += features[base + k * HW + j];
    p[k] = s / HW;
  }
  return p;
}

export function logits(pooled, W, b, K, D, mask = null, scale = 1) {
  const z = new Float64Array(K);
  for (let c = 0; c < K; c++) {
    let s = b[c];
    const off = c * D;
    if (mask) { for (let k = 0; k < D; k++) if (mask[k]) s += W[off + k] * pooled[k] * scale; }
    else for (let k = 0; k < D; k++) s += W[off + k] * pooled[k];
    z[c] = s;
  }
  return z;
}

export function softmax(z) {
  const m = Math.max(...z), e = Array.from(z, v => Math.exp(v - m)), s = e.reduce((a, c) => a + c, 0);
  return e.map(v => v / s);
}
export const entropy = p => -p.reduce((a, v) => a + v * Math.log(v + 1e-12), 0);

/** Seeded PRNG so MC results are reproducible for a given image + settings. */
export function mulberry32(seed) {
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Full analysis from cached backbone features (3 views). */
export function analyzeFeatures(features, W, b, { K, D, HW, p, mc, tta, seed = 1 }) {
  const pooled = [0, 1, 2].map(v => pool(features, v, D, HW));
  const z0 = logits(pooled[0], W, b, K, D);
  let z = z0;
  if (tta) {
    const z1 = logits(pooled[1], W, b, K, D), z2 = logits(pooled[2], W, b, K, D);
    z = z0.map((v, i) => (v + z1[i] + z2[i]) / 3);
  }
  const probs = softmax(z);
  if (mc <= 1) return { probs, samples: null, entropy: entropy(probs), mi: null };
  const rng = mulberry32(seed), samples = [], mask = new Uint8Array(D), scale = 1 / (1 - p);
  for (let t = 0; t < mc; t++) {
    for (let k = 0; k < D; k++) mask[k] = rng() >= p ? 1 : 0;
    samples.push(softmax(logits(pooled[0], W, b, K, D, mask, scale)));
  }
  const mean = probs.map((_, c) => samples.reduce((a, s) => a + s[c], 0) / mc);
  const H = entropy(mean), aleatoric = samples.reduce((a, s) => a + entropy(s), 0) / mc;
  return { probs, samples, entropy: H, mi: Math.max(H - aleatoric, 0) };
}

/** Exact Grad-CAM for class c on the original view: ReLU(sum_k W_ck A_k), min-max normalised (7x7). */
export function cam(features, W, c, D, HW) {
  const out = new Float32Array(HW);
  for (let k = 0; k < D; k++) {
    const w = W[c * D + k], base = k * HW;
    if (w) for (let j = 0; j < HW; j++) out[j] += w * features[base + j];
  }
  let mn = Infinity, mx = -Infinity;
  for (let j = 0; j < HW; j++) { out[j] = Math.max(out[j], 0); mn = Math.min(mn, out[j]); mx = Math.max(mx, out[j]); }
  for (let j = 0; j < HW; j++) out[j] = (out[j] - mn) / (mx - mn + 1e-8);
  return out;
}
