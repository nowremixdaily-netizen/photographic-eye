# -*- coding: utf-8 -*-
"""搶救保真度統計：損壞 → 修復 → 淨版 的亮度/飽和恢復率"""
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
import cv2
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE, "batch_test", "raw")
DAM = os.path.join(BASE, "batch_bad", "damaged")
RES = os.path.join(BASE, "batch_bad", "rescued")

TYPES = ["dark", "overexp", "shake", "noisy"]


def stats(path):
    bgr = cv2.imdecode(np.frombuffer(open(path, "rb").read(), np.uint8),
                       cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    sat = float(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 1].mean())
    lum = float(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0].mean()) / 255
    return lum, sat


for t in TYPES:
    fns = sorted(f for f in os.listdir(DAM)
                 if f.startswith(t + "_") and f.endswith(".jpg"))
    rec_l, rec_s, rows = [], [], 0
    for fn in fns:
        try:
            base_fn = open(os.path.join(DAM, fn[:-4] + ".base"),
                           encoding="utf-8").read().strip()
            d = stats(os.path.join(DAM, fn))
            r = stats(os.path.join(RES, fn))
            p = stats(os.path.join(SRC, base_fn))
            if not (d and r and p):
                continue
            # 恢復率：0=沒救 1=完全救回（誤差距離比例）
            dl = abs(r[0] - p[0]) / max(abs(d[0] - p[0]), 1e-6)
            ds = abs(r[1] - p[1]) / max(abs(d[1] - p[1]), 1e-6)
            rec_l.append(max(0.0, 1.0 - min(dl, 2.0)))
            rec_s.append(max(0.0, 1.0 - min(ds, 2.0)))
            rows += 1
        except Exception:
            continue
    print(f"{t:8s} n={rows} | 亮度恢復 {np.mean(rec_l)*100:.0f}% "
          f"| 飽和恢復 {np.mean(rec_s)*100:.0f}%")
