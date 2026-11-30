"""Rebuild ONNX packages and independent Ultralytics reference outputs (run from project root)."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import sys

import cv2
import numpy as np

root = Path(__file__).resolve().parents[1]
os.environ["YOLO_CONFIG_DIR"] = str(root / "obj/reference/config")
from ultralytics import YOLO, __version__
from ultralytics.utils import ASSETS

samples = root / "Samples"
models = root / "ReferencePlugin/models"
samples.mkdir(exist_ok=True)
models.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(samples / "bus.png"), cv2.imread(str(ASSETS / "bus.jpg")))
cv2.imwrite(str(samples / "empty.png"), np.full((300, 500, 3), 114, np.uint8))
gold = {}
for name, size in [("yolov8n", 640), ("yolov8n-seg", 640), ("yolov8n-cls", 224)]:
    pt = Path(sys.argv[1]) / (name + ".pt")
    model = YOLO(str(pt))
    exported = model.export(format="onnx", opset=17, dynamic=False, simplify=False, imgsz=size, device="cpu")
    target = models / (name + ".onnx")
    shutil.copyfile(exported, target)
    labels = [model.names[i] for i in range(len(model.names))]
    (models / (name + ".labels.json")).write_text(json.dumps(labels, ensure_ascii=False), encoding="utf8")
    gold[name] = {"sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "ultralytics": __version__}
    for photo in ["bus", "empty"]:
        pred = model.predict(str(samples / (photo + ".png")), imgsz=size, device="cpu", rect=False,
                             conf=0.25, iou=0.45, retina_masks=True, verbose=False)[0]
        if pred.probs is not None:
            gold[name][photo] = [[i, float(pred.probs.data[i])] for i in pred.probs.top5]
        else:
            gold[name][photo] = pred.boxes.data.tolist()
            if pred.masks is not None:
                for i, mask in enumerate(pred.masks.data.numpy()):
                    cv2.imwrite(str(samples / f"{photo}-mask-{i}.png"), mask * 255)
    (samples / "reference.json").write_text(json.dumps(gold, indent=2), encoding="utf8")
