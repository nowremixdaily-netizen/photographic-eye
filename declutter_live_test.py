# -*- coding: utf-8 -*-
"""declutter 實測：教堂前的遊客照 → 場景判定 → 偵測 → 摳圖 → 補景"""
import io
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
from PIL import Image

import scoring
import declutter

raw = open("declutter_test_photo.jpg", "rb").read()
print(f"測試照: {len(raw)} bytes")

# 1) 場景判定（VLM）
t0 = time.time()
scene = scoring.analyze_scene(raw)
print(f"場景判定 [{time.time()-t0:.1f}s]: {scene}")

# 2) 偵測
bgr = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))[:, :, ::-1].copy()
t0 = time.time()
found = declutter.find_clutter(bgr, scene["clutter_classes"] or ["person"])
print(f"偵測 [{time.time()-t0:.1f}s]: {len(found)} 項")
for f in found:
    print("  -", f["label"], f"conf={f['conf']:.2f}", [round(v) for v in f["box"]])

# 3) 摳圖 + 補景
t0 = time.time()
cleaned, removed = declutter.declutter(bgr, scene["clutter_classes"] or ["person"])
if cleaned is not None:
    print(f"補景 [{time.time()-t0:.1f}s]: 移除 {len(removed)} 項")
    Image.fromarray(cleaned[:, :, ::-1]).save(
        "declutter_test_result.jpg", "JPEG", quality=92)
    print("已存 declutter_test_result.jpg")
else:
    print("補景失敗（LaMa 不可用或無 mask）")
