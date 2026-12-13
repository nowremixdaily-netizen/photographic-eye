# -*- coding: utf-8 -*-
"""搶救評估 v2：直接量損壞/修復/淨版的亮度、銳利度、噪聲（不做比值）"""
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


def metrics(path):
    bgr = cv2.imdecode(np.frombuffer(open(path, "rb").read(), np.uint8),
                       cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lum = float(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0].mean()) / 255
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # 噪聲估計：中值濾波後的高頻殘差標準差
    den = cv2.medianBlur(gray, 3).astype(np.float64)
    noise = float((gray.astype(np.float64) - den).std())
    return lum, sharp, noise


print(f"{'類型':8s} {'':2s} 亮度    銳利度(LapVar)  噪聲σ")
for t in TYPES:
    fns = sorted(f for f in os.listdir(DAM)
                 if f.startswith(t + "_") and f.endswith(".jpg"))
    acc = {"d": [], "r": [], "p": []}
    for fn in fns:
        try:
            base_fn = open(os.path.join(DAM, fn[:-4] + ".base"),
                           encoding="utf-8").read().strip()
            for tag, path in (("d", os.path.join(DAM, fn)),
                              ("r", os.path.join(RES, fn)),
                              ("p", os.path.join(SRC, base_fn))):
                m = metrics(path)
                if m:
                    acc[tag].append(m)
        except Exception:
            continue
    if not acc["d"]:
        continue
    n = len(acc["d"])
    for tag, label in (("d", "損壞"), ("r", "修復"), ("p", "淨版")):
        arr = acc[tag]
        lum = np.mean([a[0] for a in arr])
        shp = np.mean([a[1] for a in arr])
        noi = np.mean([a[2] for a in arr])
        print(f"{t:8s} {label:2s} {lum:.3f}    {shp:8.0f}          {noi:5.1f}"
              + ("  ←—" if tag == "r" else ""))
    print()
