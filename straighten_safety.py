# -*- coding: utf-8 -*-
"""安全測試：未歪斜的原圖不應被自動調正動到"""
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
import cv2
import numpy as np

import undistort

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "batch_test", "raw")

files = sorted(f for f in os.listdir(SRC) if f.endswith(".jpg"))[:60]
moved = 0
for fn in files:
    bgr = cv2.imdecode(np.frombuffer(
        open(os.path.join(SRC, fn), "rb").read(), np.uint8), cv2.IMREAD_COLOR)
    fixed, ang = undistort.straighten(bgr)
    if fixed is not None:
        moved += 1
        print(f"  ⚠ {fn[:44]} 被調正 {ang:+.1f}°")
print(f"60 張未歪斜原圖：被動 {moved} 張（0 最理想，輕微1-2°可接受）")
