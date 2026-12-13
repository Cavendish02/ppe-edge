import test from "node:test";
import assert from "node:assert/strict";
import { letterboxParams, postprocess, summarise } from "./postprocess.js";

test("letterbox params match python", () => {
  assert.deepEqual(letterboxParams(640, 320), { r: 1, nw: 640, nh: 320, px: 0, py: 160 });
});

test("postprocess: same fixture as tests/test_core.py", () => {
  const N = 3, d = new Float32Array(7 * N);
  const cols = [[320, 320, 100, 50, 0.9, 0.1, 0], [322, 321, 100, 50, 0.8, 0, 0], [100, 400, 20, 20, 0, 0.1, 0]];
  cols.forEach((c, j) => c.forEach((v, k) => (d[k * N + j] = v)));
  const out = postprocess(d, 3, N, { r: 0.5, px: 0, py: 160 });
  assert.equal(out.length, 1);
  assert.deepEqual(out[0].box.map(Math.round), [540, 270, 740, 370]);
});

test("summarise counts heads without helmets", () => {
  assert.deepEqual(summarise([{ cls: 0 }, { cls: 1 }, { cls: 2 }]), { helmets: 1, heads: 1, workers: 2, compliant: false });
});
