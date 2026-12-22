import { CLASSES, letterboxParams, toTensorData, postprocess, summarise } from "./postprocess.js?v=5";

const SIZE = 640;
const CONF = 0.4; // demo threshold: fewer, surer boxes than the 0.25 used for mAP
const $ = (id) => document.getElementById(id);
const canvas = $("canvas"), ctx = canvas.getContext("2d"), video = $("video");
const sessions = {};
let current = null, stream = null, busy = false;

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const model = () => document.querySelector('input[name="model"]:checked').value;

async function session(name) {
  if (!sessions[name]) {
    $("timing").textContent = "Loading the model (one time)…";
    $("loading").textContent = `Loading the model (one time, about ${name === "int8" ? 3 : 11} MB)…`;
    $("loading").hidden = false;
    try { sessions[name] = await ort.InferenceSession.create(`models/ppe_${name}.onnx`, { executionProviders: ["wasm"] }); }
    finally { $("loading").hidden = true; }
  }
  return sessions[name];
}

function letterboxCanvas(src, w, h) {
  const p = letterboxParams(w, h, SIZE);
  const off = new OffscreenCanvas(SIZE, SIZE), o = off.getContext("2d");
  o.fillStyle = "rgb(114,114,114)"; o.fillRect(0, 0, SIZE, SIZE);
  o.drawImage(src, p.px, p.py, p.nw, p.nh);
  return { p, data: toTensorData(o.getImageData(0, 0, SIZE, SIZE).data, SIZE) };
}

async function detect(src, w, h) {
  const s = await session(model());
  const { p, data } = letterboxCanvas(src, w, h);
  const t0 = performance.now();
  const out = await s.run({ [s.inputNames[0]]: new ort.Tensor("float32", data, [1, 3, SIZE, SIZE]) });
  const ms = performance.now() - t0;
  const o = out[s.outputNames[0]];
  return { dets: postprocess(o.data, o.dims[1] - 4, o.dims[2], p, CONF), ms };
}

function draw(src, w, h, dets) {
  canvas.width = w; canvas.height = h; canvas.hidden = false; $("drop").hidden = true; $("another").hidden = false;
  ctx.drawImage(src, 0, 0, w, h);
  const lw = Math.max(2, Math.round(w / 300));
  ctx.lineWidth = lw; ctx.font = `600 ${Math.max(11, lw * 5)}px Barlow, sans-serif`;
  const placed = [];
  for (const d of dets) {
    if (d.cls === 2) continue; // person boxes add clutter; verdict is per head
    const color = d.cls === 0 ? "#FFC400" : "#D7263D";
    const [x1, y1, x2, y2] = d.box;
    ctx.strokeStyle = color; ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const label = `${Math.round(d.score * 100)}%`; // colour carries the class; see legend
    const tw = ctx.measureText(label).width + lw * 3, th = Math.max(14, lw * 7);
    const ly = Math.max(0, y1 - th), box = [x1, ly, x1 + tw, ly + th];
    if (placed.some((b) => box[0] < b[2] && box[2] > b[0] && box[1] < b[3] && box[3] > b[1])) continue; // keep the box, skip a clashing label
    placed.push(box);
    ctx.fillStyle = color; ctx.fillRect(x1 - lw / 2, ly, tw, th);
    ctx.fillStyle = d.cls === 0 ? "#1B2230" : "#fff"; ctx.fillText(label, x1 + lw * 1.5, ly + th - lw * 1.5);
  }
}

function report(dets, ms) {
  const s = summarise(dets), sign = $("sign");
  if (!s.workers) { sign.dataset.state = "none"; $("verdict").textContent = "No heads found"; $("counts").textContent = "Try a closer or brighter photo."; }
  else if (s.compliant) { sign.dataset.state = "ok"; $("verdict").textContent = "Everyone has a hard hat"; $("counts").textContent = `${s.workers} ${s.workers === 1 ? "person" : "people"} checked`; }
  else { sign.dataset.state = "bad"; $("verdict").textContent = `${s.heads} without a hard hat`; $("counts").textContent = `out of ${s.workers} ${s.workers === 1 ? "person" : "people"} found`; }
  $("timing").textContent = `Checked on this device in ${Math.round(ms)} ms (${model() === "int8" ? "small model" : "full model"}).`;
}

async function runImage(img) {
  if (busy) return; busy = true;
  try { const { dets, ms } = await detect(img, img.naturalWidth, img.naturalHeight); draw(img, img.naturalWidth, img.naturalHeight, dets); report(dets, ms); current = img; }
  catch (e) { $("timing").textContent = `Couldn't run the model: ${e.message}. Reload the page and try again.`; }
  finally { busy = false; }
}

function loadUrl(url) { stopCam(); const img = new Image(); img.onload = () => runImage(img); img.src = url; }

$("file").addEventListener("change", (e) => { const f = e.target.files[0]; if (f) loadUrl(URL.createObjectURL(f)); });
const drop = $("drop");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); const f = e.dataTransfer.files[0]; if (f && f.type.startsWith("image/")) loadUrl(URL.createObjectURL(f)); });
$("another").addEventListener("click", () => $("file").click());
$("sample").addEventListener("click", () => loadUrl(`samples/sample${1 + Math.floor(Math.random() * 3)}.png`));
document.querySelectorAll('input[name="model"]').forEach((r) => r.addEventListener("change", () => current && !stream && runImage(current)));

function stopCam() { if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; $("cam").textContent = "Use my camera"; } }
$("cam").addEventListener("click", async () => {
  if (stream) return stopCam();
  try { stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } }); }
  catch { $("timing").textContent = "Camera access was blocked. Allow it in the browser's address bar, or choose a photo instead."; return; }
  video.srcObject = stream; await video.play(); $("cam").textContent = "Stop camera"; current = null;
  const loop = async () => {
    if (!stream) return;
    if (!busy) { busy = true; try { const { dets, ms } = await detect(video, video.videoWidth, video.videoHeight); draw(video, video.videoWidth, video.videoHeight, dets); report(dets, ms); } finally { busy = false; } }
    requestAnimationFrame(loop);
  };
  loop();
});

// results table from the same JSON the README is generated from
fetch("results.json").then((r) => r.json()).then((j) => {
  const names = { pytorch_fp32: "PyTorch (original)", onnx_fp32: "ONNX FP32", onnx_fp16: "ONNX FP16", onnx_int8: "ONNX INT8, static", onnx_int8_dynamic: "ONNX INT8, dynamic" };
  const tb = document.querySelector("#results tbody");
  for (const [k, r] of Object.entries(j.results)) {
    const tr = document.createElement("tr");
    if (r.failed) { tr.innerHTML = `<th scope="row">${names[k] || k}</th><td colspan="4">Did not load in onnxruntime (see the repo)</td>`; tb.appendChild(tr); continue; }
    tr.innerHTML = `<th scope="row">${names[k] || k}</th><td>${(r.map50 * 100).toFixed(1)}</td><td>${(r.ap50_per_class.head * 100).toFixed(1)}</td><td>${r.cpu_ms_median ? Math.round(r.cpu_ms_median) + " ms" : "not timed"}</td><td>${r.size_mb.toFixed(1)} MB</td>`;
    tb.appendChild(tr);
    const el = document.querySelector(`[data-size="${k}"]`); if (el) el.textContent = `${r.size_mb.toFixed(1)} MB`;
  }
  $("hw").textContent = `Timed on ${j.cpu}, onnxruntime ${j.ort}, median of 200 runs. The PyTorch row is accuracy only.`;
}).catch(() => { $("hw").textContent = "Benchmark table unavailable."; });
