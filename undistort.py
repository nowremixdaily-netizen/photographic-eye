# -*- coding: utf-8 -*-
"""攝影眼 — 廣角失真校正模組（undistort）

原理（無相機參數時的實用解法）：
  1. 對多個候選 k1（桶狀變形係數）做反變換
  2. 每個候選算「直線總長度」——失真會把長直線（牆沿、地平線）壓成彎的、
     偵測到的直線段會變短變碎；校正正確時長直線會接起來
  3. 取直線總長最大的 k1；不夠顯著就不動照片

不需 EXIF（LINE 傳圖會剝光 EXIF），靠內容自估。
"""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


def _straightness_score(gray: np.ndarray) -> float:
    """偵測長直線，回傳（長度加權）總分。優先 FLD，退回核心版 HoughP。"""
    min_len = int(gray.shape[1] * 0.06)
    lines = None
    try:
        fld = cv2.ximgproc.createFastLineDetector(
            length_threshold=min_len, distance_threshold=1.41,
            canny_th1=8, canny_th2=50)
        lines = fld.detect(gray)
        if lines is not None:
            lines = lines[:, 0]
    except Exception:
        lines = None
    if lines is None or len(lines) == 0:
        edges = cv2.Canny(gray, 40, 120)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=60,
                                minLineLength=min_len, maxLineGap=12)
        if lines is None:
            return 0.0
        lines = lines[:, 0]
    total = 0.0
    for ln in lines:
        length = float(np.hypot(ln[2] - ln[0], ln[3] - ln[1]))
        total += length ** 1.5  # 長線加權：越長越代表結構性直線
    return total


def estimate_k1(bgr: np.ndarray, max_side: int = 640) -> float:
    """掃描候選 k1，回傳「直線總長」最大的 k1（負值=桶狀）。

    只有在最佳分數明顯高於 k=0 基準（>1.2 倍）才採信，避免線條少的照片亂猜。
    """
    h, w = bgr.shape[:2]
    scale = max_side / max(h, w)
    small = cv2.resize(bgr, (int(w * scale), int(h * scale))) if scale < 1 else bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    fx = fy = max(small.shape[:2])
    cx, cy = small.shape[1] / 2, small.shape[0] / 2
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

    scores = {}
    for k1 in np.linspace(-0.45, 0.05, 21):
        dist = np.array([[k1, 0, 0, 0, 0]], dtype=np.float64)
        newK, _ = cv2.getOptimalNewCameraMatrix(
            K, dist, (small.shape[1], small.shape[0]), 0)
        try:
            fixed = cv2.undistort(small, K, dist, None, newK)
        except cv2.error:
            continue
        scores[round(float(k1), 3)] = _straightness_score(
            cv2.cvtColor(fixed, cv2.COLOR_BGR2GRAY))

    baseline = scores.get(0.0, 0.0)
    best_k = max(scores, key=scores.get)
    best = scores[best_k]
    if best <= baseline * 1.2 or best <= 0:
        return 0.0  # 沒有足夠證據，不動照片
    return float(best_k)


def correct_barrel(bgr: np.ndarray, min_k: float = -0.10) -> Tuple[Optional[np.ndarray], Optional[float]]:
    """估測並校正桶狀失真。回傳 (校正後BGR 或 None, 使用的k1 或 None)。

    |k1| < min_k 視為不明顯，不動照片。
    """
    k1 = estimate_k1(bgr)
    if k1 > min_k:  # 不夠彎，別亂動
        return None, None

    h, w = bgr.shape[:2]
    fx = fy = float(max(h, w))
    cx, cy = w / 2, h / 2
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    dist = np.array([[k1, 0, 0, 0, 0]], dtype=np.float64)
    # alpha=1 保留全視角 → 有黑角 → 再裁切
    newK, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 1)
    fixed = cv2.undistort(bgr, K, dist, None, newK)
    x, y, rw, rh = roi
    if rw > w * 0.35 and rh > h * 0.35 and rw > 0 and rh > 0:
        fixed = fixed[int(y):int(y + rh), int(x):int(x + rw)]
    return fixed, k1


# ---------------------------------------------------------------- 轉動調正
def estimate_tilt(bgr: np.ndarray, max_side: int = 800) -> Optional[float]:
    """水平線歪斜估測：長直線（近水平/近垂直）的長度加權中位數角度。

    一致性門檻（2026-12-11 實測教訓）：
      - 線角度分散（加權 std > 2°）→ 拒判（動物/畫作/雜訊場景）
      - 證據不足（總長 < 0.8×寬 or < 4 條）→ 拒判
    寧可不轉，不要轉錯。
    """
    h, w = bgr.shape[:2]
    scale = max_side / max(h, w)
    small = cv2.resize(bgr, (int(w * scale), int(h * scale))) if scale < 1 else bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80,
                            minLineLength=int(small.shape[1] * 0.12),
                            maxLineGap=8)
    if lines is None:
        return None
    pool = []
    for ln in lines[:, 0]:
        x1, y1, x2, y2 = ln
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length < int(small.shape[1] * 0.12):
            continue
        ang = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if ang < -90:
            ang += 180
        if ang > 90:
            ang -= 180
        if abs(ang) <= 22:                     # 近水平線
            pool.append((ang, length))
        elif abs(abs(ang) - 90) <= 22:        # 近垂直線
            pool.append((ang - 90 if ang > 0 else ang + 90, length))

    # 證據量門檻
    sw = small.shape[1]
    if len(pool) < 4 or sum(l for _, l in pool) < sw * 0.8:
        return None

    # 加權中位數 → 離群過濾 → 一致性檢查
    pool.sort(key=lambda t: t[0])
    total = sum(l for _, l in pool)
    acc, med = 0.0, pool[0][0]
    for a, l in pool:
        acc += l
        if acc >= total / 2:
            med = a
            break
    keep = [(a, l) for a, l in pool if abs(a - med) <= 3.0]
    if len(keep) < 4:
        return None
    ktotal = sum(l for _, l in keep)
    wmean = sum(a * l for a, l in keep) / ktotal
    wvar = sum(l * (a - wmean) ** 2 for a, l in keep) / ktotal
    if wvar ** 0.5 > 2.0:  # 角度不一致 → 場景沒有可靠的地平線
        return None
    if abs(wmean) > 7.0:   # 硬上限：真照片很少歪超過7°，多半是誤判
        return None
    return float(wmean)


def straighten(bgr: np.ndarray, min_tilt: float = 1.2) -> Tuple[Optional[np.ndarray], Optional[float]]:
    """自動調正：旋轉 -tilt 度（含邊緣補值與 3% 內縮裁切藏邊）。"""
    ang = estimate_tilt(bgr)
    if ang is None or abs(ang) < min_tilt:
        return None, ang
    h, w = bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    rotated = cv2.warpAffine(bgr, M, (w, h),
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
    # 3% 內縮，藏掉旋轉補邊
    ix, iy = int(w * 0.03), int(h * 0.03)
    if ix > 2 and iy > 2:
        rotated = rotated[iy:h - iy, ix:w - ix]
    return rotated, ang
