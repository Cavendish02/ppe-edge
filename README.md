# PPE Edge: a hard-hat check that runs on the device

[![CI](https://github.com/Cavendish02/ppe-edge/actions/workflows/ci.yml/badge.svg)](https://github.com/Cavendish02/ppe-edge/actions/workflows/ci.yml)

**Live demo: [ppe-edge.vercel.app](https://ppe-edge.vercel.app)**. Upload a site photo; the model runs in your browser and the photo never leaves your device.

![The demo checking a sample photo from the test split](docs/demo-desktop.jpg)

## The problem
Safety teams on construction sites want to know, from cameras they already have, who is not wearing a hard hat. Most computer-vision projects stop at an accuracy number in a notebook. On a site, the model has to run on a cheap box or in a browser with no GPU, so the real question is: **how much accuracy do you give up to make it small and fast enough?** This project measures exactly that.

## What I built
- A YOLO11n detector for three classes: `helmet`, `head` (a head with no hard hat), `person`.
- The same model in five formats: PyTorch, ONNX FP32, ONNX FP16, ONNX INT8 static and ONNX INT8 dynamic.
- One benchmark script that scores every format on the same held-out test photos, once.
- A browser demo (onnxruntime-web, WebAssembly) that shows the boxes and a plain verdict.

## Results
<!-- results:start -->
| Format | mAP50 | mAP50-95 | AP50 no-helmet (head) | CPU ms/img, median (p90) | Size MB |
| --- | --- | --- | --- | --- | --- |
| PyTorch FP32 (.pt) | 0.638 | 0.422 | 0.932 | n/a | 5.5 |
| ONNX FP32 | 0.639 | 0.422 | 0.932 | 91.0 (93.1) | 10.7 |
| ONNX FP16 | 0.639 | 0.422 | 0.932 | 78.6 (81.5) | 5.4 |
| ONNX INT8 static (QDQ, head FP32) | 0.623 | 0.400 | 0.923 | 94.8 (97.2) | 3.2 |
| ONNX INT8 dynamic | 0.638 | 0.420 | 0.931 | 145.7 (149.6) | 3.0 |

**In the browser** (onnxruntime-web 1.20.1, WASM, 1 thread, Intel(R) Core(TM) i5-1035G1 CPU @ 1.00GHz (laptop), median of 30): INT8 236.6 ms, FP32 330.8 ms per image. Measured with `web/bench.html`.

Test split: 750 images, evaluated once per format. CPU: Intel(R) Xeon(R) CPU @ 2.20GHz, 4 threads, onnxruntime 1.32.0, batch 1, 640 px, model inference only.
<!-- results:end -->

### What the table says
- **Size:** INT8 static is 3.2 MB against 10.7 MB for FP32 (3.3× smaller) and costs 1.6 points of mAP50 (0.639 → 0.623). On the class that matters, a head with no hard hat, it drops from 0.932 to 0.923.
- **Speed depends on where it runs.** On the Kaggle Xeon, INT8 static was *not* faster than FP32 (94.8 vs 91.0 ms) and FP16 was the fastest (78.6 ms). In the browser on a 2019 laptop CPU, INT8 was 1.4× faster than FP32 (237 vs 331 ms). So "INT8 is faster" is something to measure on the target, not assume.
- **Dynamic INT8** keeps FP32 accuracy (0.638) at 3.0 MB but is the slowest on the server CPU (145.7 ms).
- The demo ships INT8 static: it is the smallest file people have to download and the fastest in the browser.

Server latency moves by about 5% between Kaggle runs (FP32 was 86.7 ms in an earlier run of the same script); accuracy numbers were identical across runs.

Everything above is produced by one Kaggle run of `kaggle/pipeline.py` (re-measuring the saved trained weights) and rendered by `tools/make_results.py`; CI fails if this table and [`eval/results.md`](eval/results.md) drift apart.

## How the numbers were made
| Step | Detail |
| --- | --- |
| Data | [Hard Hat Workers / Safety Helmet Detection](https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection), 5,000 images, **CC0-1.0**. Seeded split 70/15/15 (`ppe_edge.core.split_ids`, seed 42). |
| Training | Free Kaggle GPU (T4), YOLO11n from COCO weights, 640 px, 60 epochs, best epoch chosen on val. |
| FP16 | `onnxruntime.transformers.float16`, inputs/outputs kept FP32, `Resize` kept FP32. |
| INT8 | onnxruntime static QDQ, per-channel INT8 weights, UINT8 activations, calibrated on 128 **training** images. Three static variants (MinMax; MinMax with the detection head in FP32; the same with moving-average ranges) were compared on the **validation** split, and the best one is the INT8 static row. Dynamic INT8 has its own row. |
| Test | Each format scored once on the test split with the same evaluator (Ultralytics `val`). |
| Latency | Server: Kaggle CPU (named under the table), 4 threads, batch 1, 20 warm-up then median of 200 runs, model inference only. Browser: `web/bench.html`, 5 warm-up then median of 30 runs; raw numbers in `eval/browser_bench.json`. The demo also shows the time for your own device. |

## What didn't work
- **Full INT8 broke the detector.** Quantising every layer, including the detection head, gave mAP50 **0.000** on validation. Keeping the head's box-decoding nodes in FP32 brought it back to 0.586–0.590.
- **Percentile calibration ran out of memory** on Kaggle's 30 GB machine (onnxruntime keeps a histogram per layer), so it is not in the comparison. MinMax calibration was also OOM-killed with 200–300 images until the activation buffer was flushed every few images and the set cut to 128 training images.
- **The first FP16 file would not load.** `onnxconverter_common` left a float/float16 type mismatch after the `Resize` node, even with `Resize` blocked; onnxruntime's own FP16 converter fixed it.
- **The `person` class is useless** (AP50 ≈ 0.02). The dataset labels very few full bodies (93 in the test split against 2,945 helmets), which drags the all-class mAP50 down to about 0.64. The demo ignores `person` and judges by heads only.
- A Kaggle re-measure run silently retrained on CPU for 12 hours when the saved weights were not mounted. The script now refuses to train without a GPU.

## Run it yourself
```powershell
python -m venv .venv; .venv\Scripts\pip install numpy pytest
.venv\Scripts\pytest -q                         # unit tests (no model needed)
cd web; python -m http.server 8000              # demo at http://localhost:8000
```
Retrain and re-measure on Kaggle (free GPU):
```powershell
python tools/build_kernel.py <kaggle-user>                                         # full run: train + export + measure
python tools/build_kernel.py <kaggle-user> ppe-edge-quantize <user>/<weights-dataset>  # re-measure from a saved best.pt, CPU only
kaggle kernels push -p kaggle/build
```
Then copy the kernel's `out/results.json` to `web/results.json` and run `python tools/make_results.py`.

## Licence
Copyright (C) 2026 Mohammed Abdullah. The code and the trained weights (`web/models/*.onnx`) are under **AGPL-3.0**; see [LICENSE](LICENSE). The weights are derived from Ultralytics YOLO11, which is AGPL-3.0 too; see [MODEL_LICENSE.md](MODEL_LICENSE.md). Dataset: CC0-1.0.

## Limits
Mostly daylight, close-range photos. Night CCTV and distant workers are weaker. It detects heads and hard hats only, not vests or harnesses. Use it to help a safety officer, not to replace one.
