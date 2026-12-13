# -*- coding: utf-8 -*-
"""調正功能驗證：合成 ±4° 歪斜 → estimate/straighten → 殘餘角度量測"""
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
import cv2
import numpy as np

import undistort

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE, "batch_test", "raw")

files = sorted(f for f in os.listdir(SRC) if f.endswith(".jpg"))
# 各類取 3 張測
picks = []
for c in ["風景", "人物", "動物", "城市"]:
    picks += [f for f in files if f.startswith(c + "_")][:3]

for i, fn in enumerate(picks):
    bgr = cv2.imdecode(np.frombuffer(
        open(os.path.join(SRC, fn), "rb").read(), np.uint8), cv2.IMREAD_COLOR)
    h, w = bgr.shape[:2]
    # 合成已知歪斜
    true_tilt = 4.0 if i % 2 == 0 else -4.0
    M = cv2.getRotationMatrix2D((w / 2, h / 2), -true_tilt, 1.0)
    tilted = cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
    est = undistort.estimate_tilt(tilted)
    fixed, ang_used = undistort.straighten(tilted)
    residual = undistort.estimate_tilt(fixed) if fixed is not None else None
    ok = est is not None and abs(est - true_tilt) < 1.5
    print(f"{fn[:28]:30s} 施加{true_tilt:+.0f}° → 估測{est if est is None else format(est, '+.1f')}°"
          f" → 修正後殘餘{residual if residual is None else format(residual, '+.1f')}°"
          f" {'✅' if ok else '⚠️'}")
