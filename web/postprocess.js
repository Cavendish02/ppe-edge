// Mirrors ppe_edge/core.py (letterbox + class-aware NMS). Pure functions, testable in Node.
export const CLASSES = ["helmet", "head", "person"];

export function letterboxParams(w, h, size = 640) {
  const r = Math.min(size / h, size / w);
  const nw = Math.round(w * r), nh = Math.round(h * r);
  return { r, nw, nh, px: Math.floor((size - nw) / 2), py: Math.floor((size - nh) / 2) };
}

// rgba: Uint8ClampedArray of a size x size canvas already letterboxed -> Float32 NCHW
export function toTensorData(rgba, size = 640) {
  const n = size * size, out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    out[i] = rgba[4 * i] / 255; out[n + i] = rgba[4 * i + 1] / 255; out[2 * n + i] = rgba[4 * i + 2] / 255;
  }
  return out;
}

function iou(a, b) {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]), x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9);
}

// data: Float32Array of shape (1, 4+nc, N)
export function postprocess(data, nc, N, { r, px, py }, conf = 0.25, iouThr = 0.45) {
  const cand = [];
  for (let j = 0; j < N; j++) {
    let c = 0, s = data[4 * N + j];
    for (let k = 1; k < nc; k++) { const v = data[(4 + k) * N + j]; if (v > s) { s = v; c = k; } }
    if (s < conf) continue;
    const cx = data[j], cy = data[N + j], w = data[2 * N + j], h = data[3 * N + j];
    cand.push({ box: [(cx - w / 2 - px) / r, (cy - h / 2 - py) / r, (cx + w / 2 - px) / r, (cy + h / 2 - py) / r], score: s, cls: c });
  }
  cand.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const d of cand) if (!keep.some(k => k.cls === d.cls && iou(k.box, d.box) >= iouThr)) keep.push(d);
  return keep;
}

// Plain-language summary: a "head" detection = a visible head without a helmet.
export function summarise(dets) {
  const helmets = dets.filter(d => d.cls === 0).length, heads = dets.filter(d => d.cls === 1).length;
  return { helmets, heads, workers: helmets + heads, compliant: heads === 0 };
}
