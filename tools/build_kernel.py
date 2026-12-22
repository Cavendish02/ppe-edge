"""Concatenate ppe_edge/core.py + kaggle/pipeline.py into one Kaggle script kernel."""
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]; B = R / "kaggle" / "build"; B.mkdir(parents=True, exist_ok=True)
(B / "ppe_edge_pipeline.py").write_text((R / "ppe_edge/core.py").read_text() + "\n\n" + (R / "kaggle/pipeline.py").read_text(), encoding="utf-8")
user = sys.argv[1]
name = sys.argv[2] if len(sys.argv) > 2 else "ppe-edge-pipeline"
sources = sys.argv[3:]  # Kaggle datasets holding a best.pt to reuse (e.g. <user>/ppe-edge-weights)
json.dump({"id": f"{user}/{name}", "title": name, "code_file": "ppe_edge_pipeline.py",
           "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": not sources,  # GPU only for training; re-measuring saved weights runs on CPU
           "enable_internet": True, "dataset_sources": ["andrewmvd/hard-hat-detection", *sources],
           "competition_sources": [], "kernel_sources": []}, (B / "kernel-metadata.json").open("w"), indent=1)
