# -*- coding: utf-8 -*-
"""逐段診斷：模型載入 → YOLO → SAM 摳圖 → LaMa 補景，每步明確報錯"""
import io
import sys
import traceback

sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from PIL import Image
import os
from pathlib import Path

# 1) LaMa init
print("== 1) LaMa init ==")
lama_path = Path.home() / ".venvs" / "photography-eye-ai" / "models" / "big-lama.pt"
print("權重:", lama_path, "| 存在:", lama_path.exists(), "| ASCII:", str(lama_path).isascii())
os.environ["LAMA_MODEL"] = str(lama_path)
try:
    from simple_lama_inpainting import SimpleLama
    lama = SimpleLama()
    print("LaMa OK")
except Exception:
    traceback.print_exc()
    sys.exit(1)

# 2) YOLO 偵測
print("== 2) YOLO ==")
from ultralytics import YOLO, SAM
yolo = YOLO("yolo11n.pt")
raw = open("declutter_test_photo.jpg", "rb").read()
bgr = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))[:, :, ::-1].copy()
results = yolo.predict(bgr, classes=[0], conf=0.35, verbose=False)
boxes = results[0].boxes.xyxy.tolist()
print("偵測:", len(boxes), "個框")

# 3) SAM 摳圖
print("== 3) SAM ==")
try:
    sam = SAM("mobile_sam.pt")
    r = sam.predict(bgr, bboxes=[boxes], verbose=False)
    print("masks:", r[0].masks.data.shape if r[0].masks is not None else None)
except Exception:
    traceback.print_exc()

# 4) LaMa 補景（小 mask 測試）
print("== 4) LaMa 補景 ==")
try:
    pil = Image.fromarray(bgr[:, :, ::-1])
    m = np.zeros(bgr.shape[:2], dtype=np.uint8)
    for bx in boxes:
        x1, y1, x2, y2 = [int(v) for v in bx]
        m[max(0, y1):y2, max(0, x1):x2] = 255
    out = lama(pil, Image.fromarray(m))
    print("補景 OK:", out.size)
    Image.fromarray(np.asarray(out)).save("lama_diag_result.jpg", quality=90)
except Exception:
    traceback.print_exc()
