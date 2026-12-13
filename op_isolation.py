# -*- coding: utf-8 -*-
"""逐Op隔離：找出健康路徑裡仍在灰化的兇手"""
import sys

sys.stdout.reconfigure(encoding="utf-8")
import cv2
import numpy as np

import polish


def sat(bgr, tag):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    s = float(hsv[:, :, 1].mean())
    l = float(lab[:, :, 0].mean()) / 255
    print(f"  {tag:<28} 飽和 {s:6.1f} | 亮度 {l:.3f}")
    return s


raw = open("crowd_test_photo.jpg", "rb").read()
bgr = np.asarray(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR))
sat(bgr, "原圖")

# 逐步套用健康路徑的每個 op
b = polish._load_bgr(raw)
sat(b, "_load_bgr(EXIF)")
b = polish._gray_world_wb(b, gain=0.0)
sat(b, "WB gain=0（應不變）")
b = polish._vibrance(b, scale=1.075)
sat(b, "vibrance 1.075（應上升）")
b = polish._unsharp(b, amount=0.3625)
sat(b, "unsharp 0.36")
b = polish._clahe_l(b, clip=0.85)
sat(b, "CLAHE 0.85（現已跳過）")

# 對照：jpeg 編碼回圈
ok, buf = cv2.imencode(".jpg", b, [cv2.IMWRITE_JPEG_QUALITY, 92])
b2 = cv2.imdecode(buf, cv2.IMREAD_COLOR)
sat(b2, "JPEG q92 編碼")
