# PPE Edge: a hard-hat check that runs on the device

[![CI](https://github.com/Cavendish02/ppe-edge/actions/workflows/ci.yml/badge.svg)](https://github.com/Cavendish02/ppe-edge/actions/workflows/ci.yml)

**Live demo:** _(link added after deploy)_. Upload a site photo; the model runs in your browser and the photo never leaves your device.

## The problem
Safety teams on construction sites want to know, from cameras they already have, who is not wearing a hard hat. Most computer-vision projects stop at an accuracy number in a notebook. On a site, the model has to run on a cheap box or in a browser with no GPU, so the real question is: **how much accuracy do you give up to make it small and fast enough?** This project measures exactly that.

## What I built
- A YOLO11n detector for three classes: `helmet`, `head` (a head with no hard hat), `person`.
- The same model in four formats: PyTorch, ONNX FP32, ONNX FP16 and ONNX INT8 (static quantisation).
- One benchmark script that scores every format on the same held-out test photos, once.
- A browser demo (onnxruntime-web, WebAssembly) that shows the boxes and a plain verdict.

## Results
<!-- results:start -->
<!-- results:end -->

Everything above is produced by one Kaggle run (`kaggle/pipeline.py`) and rendered by `tools/make_results.py`; CI fails if this table and [`eval/results.md`](eval/results.md) drift apart.

## How the numbers were made
| Step | Detail |
| --- | --- |
| Data | [Hard Hat Workers / Safety Helmet Detection](https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection), 5,000 images, **CC0-1.0**. Seeded split 70/15/15 (`ppe_edge.core.split_ids`, seed 42). |
| Training | Free Kaggle GPU, YOLO11n from COCO weights, 640 px, up to 60 epochs, early stop on val. |
| FP16 | `onnxconverter_common.float16`, inputs/outputs kept FP32. |
| INT8 | onnxruntime static QDQ, per-channel INT8 weights, UINT8 activations, calibrated on 300 **training** images. Three variants (MinMax, MinMax with the detection head left in FP32, Percentile with head in FP32) were compared on the **validation** split; the best one is the INT8 row. Dynamic INT8 is listed as a baseline. |
| Test | Each format scored once on the test split with the same evaluator (Ultralytics `val`). |
| Latency | Kaggle CPU (model name in the table note), 4 threads, batch 1, 20 warm-up then median of 200 runs, model inference only. Browser timing is shown live in the demo for your own device. |

## What didn't work
_(filled from the run: see `eval/results.md`)_

## Run it yourself
```powershell
python -m venv .venv; .venv\Scripts\pip install numpy pytest
.venv\Scripts\pytest -q                         # unit tests (no model needed)
cd web; python -m http.server 8000              # demo at http://localhost:8000
```
Retrain and re-measure: `python tools/build_kernel.py <kaggle-user>` then `kaggle kernels push -p kaggle/build`.

## Licences
Code: MIT. Dataset: CC0-1.0. The trained weights (`web/models/*.onnx`) are derived from Ultralytics YOLO11 and are under **AGPL-3.0**; see [MODEL_LICENSE.md](MODEL_LICENSE.md).

## Limits
Mostly daylight, close-range photos. Night CCTV and distant workers are weaker. It detects heads and hard hats only, not vests or harnesses. Use it to help a safety officer, not to replace one.
