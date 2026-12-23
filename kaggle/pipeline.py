# --- pipeline (appended after ppe_edge/core.py by tools/build_kernel.py) ---
# Runs on Kaggle: prepare data -> train on GPU (or reuse a saved best.pt from an attached dataset)
# -> export FP32/FP16/INT8 -> evaluate each format ONCE on the held-out test split -> CPU latency -> results.json
import json, os, platform, shutil, subprocess, sys, time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "-q", "install", "ultralytics>=8.3.200",
                "onnx", "onnxruntime", "onnxslim"], check=True)
import numpy as np
from PIL import Image

SRC = next(Path("/kaggle/input").rglob("annotations")).parent  # mount path differs between Kaggle versions
WORK = Path("/kaggle/working"); DATA = Path("/kaggle/tmp/data")  # keep data out of the kernel output
EPOCHS = int(os.environ.get("EPOCHS", 60))
OUT = WORK / "out"; OUT.mkdir(exist_ok=True)

# 1. data
ids = [p.stem for p in (SRC / "annotations").glob("*.xml")]
assert len(ids) > 4000, f"dataset not found under {SRC}: {len(ids)} ids"
splits = split_ids(ids)
for name, part in splits.items():
    (DATA / name / "images").mkdir(parents=True, exist_ok=True); (DATA / name / "labels").mkdir(parents=True, exist_ok=True)
    (OUT / f"split_{name}.txt").write_text("\n".join(part))
    for i in part:
        os.symlink(SRC / "images" / f"{i}.png", DATA / name / "images" / f"{i}.png")
        (DATA / name / "labels" / f"{i}.txt").write_text("\n".join(voc_to_yolo((SRC / "annotations" / f"{i}.xml").read_text())))
yaml = DATA / "data.yaml"
yaml.write_text(f"path: {DATA}\ntrain: train/images\nval: val/images\ntest: test/images\nnames: {dict(enumerate(CLASSES))}\n")
counts = {n: np.bincount([int(l.split()[0]) for f in (DATA / n / 'labels').glob('*.txt') for l in f.read_text().splitlines() if l], minlength=3).tolist() for n in splits}
json.dump({"images": {n: len(v) for n, v in splits.items()}, "boxes": counts}, open(OUT / "data_card.json", "w"), indent=1)

# 2. train
from ultralytics import YOLO
prev = [p for p in Path("/kaggle/input").rglob("best.pt")]
if prev:  # reuse weights from the earlier training run (same seed/split), see README
    best = prev[0]; print("reusing", best)
    for f in ["results.csv", "results.png", "confusion_matrix.png"]:
        for q in Path("/kaggle/input").rglob(f): shutil.copy(q, OUT / f); break
else:
    import torch
    assert torch.cuda.is_available(), "no saved best.pt found and no GPU: refusing to train on CPU"
    YOLO("yolo11n.pt").train(data=str(yaml), epochs=EPOCHS, imgsz=640, batch=32, seed=0, deterministic=True,
                             patience=15, project=str(WORK / "runs"), name="train", exist_ok=True, plots=True)
    best = WORK / "runs/train/weights/best.pt"
shutil.copy(best, OUT / "best.pt")
for f in ["results.csv", "results.png", "confusion_matrix.png"]:
    if (WORK / "runs/train" / f).exists(): shutil.copy(WORK / "runs/train" / f, OUT / f)
shutil.rmtree(WORK / "runs", ignore_errors=True)

# 3. export + quantise
fp32 = Path(YOLO(str(OUT / "best.pt")).export(format="onnx", opset=17, simplify=True, imgsz=640, dynamic=False))
shutil.move(fp32, OUT / "ppe_fp32.onnx")
import onnx
# onnxconverter_common's FP16 pass left a float/float16 mismatch after Resize that ORT refuses to load
# (two Kaggle runs, even with Resize blocked); onnxruntime's own converter handles it.
from onnxruntime.transformers.float16 import convert_float_to_float16
m16 = convert_float_to_float16(onnx.load(OUT / "ppe_fp32.onnx"), keep_io_types=True, op_block_list=["Resize"])
onnx.save(m16, OUT / "ppe_fp16.onnx")

from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                      QuantType, quantize_dynamic, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
quant_pre_process(str(OUT / "ppe_fp32.onnx"), str(WORK / "fp32_pre.onnx"))

N_CALIB = 128  # 200 was OOM-killed on Kaggle (all intermediate activations are kept per image)
# ORT's CalibMaxIntermediateOutputs flushes the activation buffer every k images to cap RAM (the first run was
# OOM-killed). If k divides the image count the buffer is empty at the end and ORT raises "No data is collected",
# so pick k from the image count instead of hard-coding it.
FLUSH = next(k for k in range(8, 64) if N_CALIB % k)
calib_ids = splits["train"][:N_CALIB]  # calibration from TRAIN only
class Reader(CalibrationDataReader):
    def __init__(self): self.it = iter(calib_ids)
    def get_next(self):
        i = next(self.it, None)
        if i is None: return None
        x, _, _ = letterbox(np.asarray(Image.open(SRC / "images" / f"{i}.png").convert("RGB")))
        return {"images": x}

# exclude the head's final box-decode nodes (DFL + concat) from INT8: commonly where YOLO INT8 loses accuracy
g = onnx.load(WORK / "fp32_pre.onnx").graph
head_nodes = [n.name for n in g.node if "/model.23/" in n.name and any(k in n.name for k in ("dfl", "Concat", "Sigmoid", "Mul", "Add", "Sub", "Div", "Split", "Slice"))]
variants = {}
for tag, method, excl in [("int8_minmax", CalibrationMethod.MinMax, []),
                         ("int8_minmax_headfp32", CalibrationMethod.MinMax, head_nodes),
                         # Percentile (histogram) calibration was OOM-killed on Kaggle's 30 GB, replaced by moving-average MinMax
                         ("int8_minmax_movavg_headfp32", CalibrationMethod.MinMax, head_nodes)]:
    p = WORK / f"ppe_{tag}.onnx"
    print(f"[quant] {tag} start, calib={N_CALIB} flush={FLUSH}", flush=True)
    quantize_static(str(WORK / "fp32_pre.onnx"), str(p), Reader(), quant_format=QuantFormat.QDQ,
                    per_channel=True, weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8,
                    calibrate_method=method, nodes_to_exclude=excl,
                    extra_options={"CalibMaxIntermediateOutputs": FLUSH, "CalibMovingAverage": "movavg" in tag})
    import gc; gc.collect()
    variants[tag] = p
quantize_dynamic(str(WORK / "fp32_pre.onnx"), str(WORK / "ppe_int8_dynamic.onnx"), weight_type=QuantType.QUInt8)
variants["int8_dynamic"] = WORK / "ppe_int8_dynamic.onnx"

# choose the INT8 variant on VAL (not test), then copy it as ppe_int8.onnx
val_scores = {}
for tag, p in variants.items():
    try:
        r = YOLO(str(p), task="detect").val(data=str(yaml), split="val", imgsz=640, batch=1, device="cpu", plots=False, verbose=False)
        val_scores[tag] = float(r.box.map50)
    except Exception as e:  # record what failed instead of hiding it
        val_scores[tag] = f"failed: {type(e).__name__}: {e}"[:200]
json.dump(val_scores, open(OUT / "int8_val_selection.json", "w"), indent=1)
ok = {k: v for k, v in val_scores.items() if isinstance(v, float) and k != "int8_dynamic"}
chosen = max(ok, key=ok.get)
shutil.copy(variants[chosen], OUT / "ppe_int8.onnx")
shutil.copy(variants["int8_dynamic"], OUT / "ppe_int8_dynamic.onnx")

# 4. test once per format
import onnxruntime as ort
cpu = subprocess.run("lscpu | grep 'Model name' | head -1", shell=True, capture_output=True, text=True).stdout.split(":")[-1].strip()
test_imgs = [np.asarray(Image.open(SRC / "images" / f"{i}.png").convert("RGB")) for i in splits["test"][:20]]
rows = {}
formats = {"pytorch_fp32": OUT / "best.pt", "onnx_fp32": OUT / "ppe_fp32.onnx",
           "onnx_fp16": OUT / "ppe_fp16.onnx", "onnx_int8": OUT / "ppe_int8.onnx",
           "onnx_int8_dynamic": OUT / "ppe_int8_dynamic.onnx"}
for tag, p in formats.items():
    try:
        r = YOLO(str(p), task="detect").val(data=str(yaml), split="test", imgsz=640, batch=1, device="cpu", plots=False, verbose=False)
        row = {"map50": float(r.box.map50), "map50_95": float(r.box.map),
               "ap50_per_class": dict(zip(CLASSES, [float(x) for x in r.box.ap50])),
               "size_mb": p.stat().st_size / 1e6}
        if p.suffix == ".onnx":
            so = ort.SessionOptions(); so.intra_op_num_threads = 4
            s = ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])
            xs = [letterbox(im)[0] for im in test_imgs]
            for x in xs[:5] * 4: s.run(None, {"images": x})  # warm-up 20
            t = []
            for k in range(200):
                x = xs[k % len(xs)]; t0 = time.perf_counter(); s.run(None, {"images": x}); t.append((time.perf_counter() - t0) * 1000)
            row["cpu_ms_median"] = float(np.median(t)); row["cpu_ms_p90"] = float(np.percentile(t, 90))
        rows[tag] = row
    except Exception as e:  # keep the other rows; record the failure
        rows[tag] = {"failed": f"{type(e).__name__}: {e}"[:300]}
json.dump({"cpu": cpu, "threads": 4, "ort": ort.__version__, "versions": {m: __import__(m).__version__ for m in ("ultralytics", "onnx", "torch")}, "epochs_run": EPOCHS, "calibration_images": N_CALIB, "reused_weights": bool(prev), "int8_variant": chosen,
           "int8_val_selection": val_scores, "int8_not_run": {"percentile_headfp32": "OOM-killed during histogram calibration (Kaggle CPU, 30 GB)"}, "test_images": len(splits["test"]), "results": rows},
          open(OUT / "results.json", "w"), indent=1)
print(json.dumps(rows, indent=1))
shutil.rmtree(WORK / "runs", ignore_errors=True)
