# -*- coding: utf-8 -*-
"""多人場景多輪清掃實測：yolo11s + 低門檻 + imgsz1280 + 兩輪 + VLM 複查"""
import io
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
from PIL import Image

import scoring
import declutter

raw = open("crowd_test_photo.jpg", "rb").read()
bgr = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))[:, :, ::-1].copy()

# 場景判定
t0 = time.time()
scene = scoring.analyze_scene(raw)
print(f"場景判定 [{time.time()-t0:.1f}s]: {scene}")

types = scene["clutter_classes"] if scene else ["person"]
print("\n== 偵測設定：yolo11s / conf 0.22 / imgsz 1280 ==")
t0 = time.time()
found = declutter.find_clutter(bgr, types)
print(f"第一輪偵測 [{time.time()-t0:.1f}s]: {len(found)} 項")
for f in found[:30]:
    print(f"  - {f['label']} conf={f['conf']:.2f} {[round(v) for v in f['box']]}")

# 多輪清掃
t0 = time.time()
cleaned, removed = declutter.declutter_full(bgr, types, passes=2)
print(f"\n多輪清掃 [{time.time()-t0:.1f}s]: 共移除 {len(removed)} 項")
if cleaned is not None:
    Image.fromarray(cleaned[:, :, ::-1]).save("crowd_test_result.jpg", "JPEG", quality=92)
    # 清完還剩多少人？
    left = declutter.find_clutter(cleaned, types)
    print(f"清完後殘留偵測: {len(left)} 項")
    for f in left[:10]:
        print(f"  - {f['label']} conf={f['conf']:.2f}")
    Image.fromarray(bgr[:, :, ::-1]).save("crowd_before.jpg", quality=92)
    print("已存 crowd_test_result.jpg / crowd_before.jpg")
