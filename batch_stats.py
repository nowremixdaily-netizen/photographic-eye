# -*- coding: utf-8 -*-
"""夜測成品統計掃描：每類抽樣量測修圖前後飽和/亮度變化，確認無翻車"""
import io
import os
import random
import sys

sys.stdout.reconfigure(encoding="utf-8")
import cv2
import numpy as np
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "batch_test", "raw")
FIX = os.path.join(BASE, "batch_test", "polished")

random.seed(42)
stats = {}
for cat in ["風景", "人物", "動物", "城市"]:
    files = [f for f in os.listdir(RAW)
             if f.startswith(cat + "_") and f.endswith(".jpg")]
    sample = random.sample(files, min(20, len(files)))
    ds, dl = [], []
    for fn in sample:
        try:
            a = cv2.imdecode(np.frombuffer(
                open(os.path.join(RAW, fn), "rb").read(), np.uint8),
                cv2.IMREAD_COLOR)
            b = cv2.imdecode(np.frombuffer(
                open(os.path.join(FIX, fn), "rb").read(), np.uint8),
                cv2.IMREAD_COLOR)
            ha = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)[:, :, 1].mean()
            hb = cv2.cvtColor(b, cv2.COLOR_BGR2HSV)[:, :, 1].mean()
            la = cv2.cvtColor(a, cv2.COLOR_BGR2LAB)[:, :, 0].mean() / 255
            lb = cv2.cvtColor(b, cv2.COLOR_BGR2LAB)[:, :, 0].mean() / 255
            ds.append(hb - ha)
            dl.append(lb - la)
        except Exception:
            continue
    stats[cat] = {
        "n": len(ds),
        "sat_delta_avg": float(np.mean(ds)),
        "sat_delta_min": float(np.min(ds)),
        "sat_delta_max": float(np.max(ds)),
        "lum_delta_avg": float(np.mean(dl)),
        "gray_count": int(sum(1 for d in ds if d < -8)),  # 灰化樣本數
    }
    s = stats[cat]
    print(f"{cat}: n={s['n']} | 飽和Δ {s['sat_delta_avg']:+.1f}"
          f"（{s['sat_delta_min']:+.1f}~{s['sat_delta_max']:+.1f}）"
          f" | 亮度Δ {s['lum_delta_avg']:+.3f} | 灰化樣本 {s['gray_count']}")
