# -*- coding: utf-8 -*-
"""夜景灰化診斷：量測 healthy polish 前後的飽和度/亮度變化"""
import sys

sys.stdout.reconfigure(encoding="utf-8")
import cv2
import numpy as np

import scoring
import polish


def stats(bgr, tag):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    sat = float(hsv[:, :, 1].mean())
    lum = float(lab[:, :, 0].mean()) / 255
    print(f"  {tag}: 飽和度均值 {sat:.1f} | 亮度 {lum:.3f}")
    return sat, lum


raw = open("crowd_test_photo.jpg", "rb").read()  # 夜間濱海大道（同類場景）
bgr = np.asarray(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR))
stats(bgr, "原圖")

s0 = scoring.analyze_photo(raw)
print(f"  評分: {s0['total']} 弱項={s0['weak']}（夜景被評 healthy → 觸發灰化路徑）")

fixed = polish.polish_image(raw, feedback=s0, strength=2)
bgr2 = np.asarray(cv2.imdecode(np.frombuffer(fixed, np.uint8), cv2.IMREAD_COLOR))
stats(bgr2, "修圖後（現行碼）")
