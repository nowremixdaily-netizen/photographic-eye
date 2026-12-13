# -*- coding: utf-8 -*-
"""undistort 與場景判定測試（不需 CUDA torch）"""
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")

import cv2
import numpy as np

import undistort
import scoring

# --- 1) 合成一張「廣角失真」圖：先畫直線網格，再施加桶狀變形 ---
w, h = 800, 600
grid = np.full((h, w, 3), 220, dtype=np.uint8)
for x in range(0, w, 100):
    cv2.line(grid, (x, 0), (x, h), (60, 60, 60), 2)
for y in range(0, h, 100):
    cv2.line(grid, (0, y), (w, y), (60, 60, 60), 2)
cv2.rectangle(grid, (250, 180), (550, 420), (40, 120, 60), -1)

fx = fy = float(max(h, w))
K = np.array([[fx, 0, w / 2], [0, fy, h / 2], [0, 0, 1]], dtype=np.float64)
dist = np.array([[0.30, 0, 0, 0, 0]], dtype=np.float64)  # 產生桶狀外凸（真實廣角方向）
newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 1)
warped = cv2.undistort(grid, K, dist, None, newK)

t0 = time.time()
k_detected = undistort.estimate_k1(warped)
print(f"施加桶狀變形 → 偵測到 k1={k_detected:.3f}  [{time.time()-t0:.1f}s]")
assert k_detected < -0.10, "偵測不到桶狀失真！"

t0 = time.time()
fixed, k_used = undistort.correct_barrel(warped)
print(f"校正：k_used={k_used}  [{time.time()-t0:.1f}s]" if fixed is not None
      else "校正：判定不明顯（不該發生）")
assert fixed is not None

# 直線還原度：校正後的直線偵測長度應明顯高於失真圖
def line_score(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return undistort._straightness_score(g)

s_warp, s_fix = line_score(warped), line_score(fixed)
print(f"直線得分：失真 {s_warp:.0f} → 校正後 {s_fix:.0f}")
assert s_fix > s_warp, "校正後直線沒有變多！"
print("✅ 桶狀失真校正通過")

# 一般直線圖不應被誤動
k_flat = undistort.estimate_k1(grid)
print(f"無失真圖 → 偵測 k1={k_flat:.3f}（應接近 0，不觸發校正）")

# --- 2) 場景判定 ---
raw = open("out/recovered_user_photo.jpg", "rb").read()
scene = scoring.analyze_scene(raw)
print(f"\n場景判定: {scene}")
assert scene is not None and "is_about_people" in scene
print("✅ 場景判定通過")
