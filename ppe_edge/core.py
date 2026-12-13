"""Shared, dependency-light pieces: VOC->YOLO conversion, seeded split,
letterbox pre-processing and YOLO11 post-processing (NMS).

Only numpy + stdlib, so the same code runs in tests, on Kaggle and locally.
"""
from __future__ import annotations

import random
import xml.etree.ElementTree as ET

import numpy as np

CLASSES = ["helmet", "head", "person"]


# ---------- data ----------
def voc_to_yolo(xml_text: str, classes: list[str] = CLASSES) -> list[str]:
    """Convert one Pascal-VOC annotation to YOLO label lines (cls cx cy w h, normalised)."""
    root = ET.fromstring(xml_text)
    w = float(root.findtext("size/width"))
    h = float(root.findtext("size/height"))
    lines = []
    for obj in root.iter("object"):
        name = obj.findtext("name").strip().lower()
        if name not in classes:
            continue
        b = obj.find("bndbox")
        x1, y1, x2, y2 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = max(0.0, min(x1, x2)), min(w, max(x1, x2))
        y1, y2 = max(0.0, min(y1, y2)), min(h, max(y1, y2))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        lines.append(f"{classes.index(name)} {cx:.6f} {cy:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return lines


def split_ids(ids: list[str], seed: int = 42, val: float = 0.15, test: float = 0.15) -> dict[str, list[str]]:
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    n_test, n_val = round(len(ids) * test), round(len(ids) * val)
    return {"test": sorted(ids[:n_test]), "val": sorted(ids[n_test:n_test + n_val]),
            "train": sorted(ids[n_test + n_val:])}


# ---------- inference ----------
def letterbox(img: np.ndarray, size: int = 640) -> tuple[np.ndarray, float, tuple[int, int]]:
    """HWC uint8 RGB -> NCHW float32 [0,1], plus scale and (pad_x, pad_y)."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    ys = (np.arange(nh) / r).astype(int).clip(0, h - 1)
    xs = (np.arange(nw) / r).astype(int).clip(0, w - 1)
    resized = img[ys][:, xs]  # nearest; good enough and identical to the JS demo
    out = np.full((size, size, 3), 114, np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    out[py:py + nh, px:px + nw] = resized
    return out.transpose(2, 0, 1)[None].astype(np.float32) / 255.0, r, (px, py)


def iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2]); y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (box[2] - box[0]) * (box[3] - box[1])
    b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (a + b - inter + 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, thr: float = 0.45) -> list[int]:
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        order = order[1:][iou(boxes[i], boxes[order[1:]]) < thr]
    return keep


def postprocess(out: np.ndarray, r: float, pad: tuple[int, int], conf: float = 0.25, iou_thr: float = 0.45):
    """YOLO11 output (1, 4+nc, N) -> list of (x1,y1,x2,y2,score,cls) in original-image pixels.
    Class-aware NMS."""
    p = out[0].T  # (N, 4+nc)
    cls = p[:, 4:].argmax(1)
    score = p[np.arange(len(p)), 4 + cls]
    m = score >= conf
    p, cls, score = p[m], cls[m], score[m]
    if not len(p):
        return []
    xy = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2,
                   p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], 1)
    xy[:, [0, 2]] = (xy[:, [0, 2]] - pad[0]) / r
    xy[:, [1, 3]] = (xy[:, [1, 3]] - pad[1]) / r
    dets = []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        for k in nms(xy[idx], score[idx], iou_thr):
            j = idx[k]
            dets.append((*xy[j].tolist(), float(score[j]), int(c)))
    return sorted(dets, key=lambda d: -d[4])
