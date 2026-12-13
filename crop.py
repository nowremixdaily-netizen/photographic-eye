# -*- coding: utf-8 -*-
"""攝影眼 — 智慧裁切模組（crop）

想法：原圖邊緣常有雜散空間/干擾，收緊構圖常能提升大眾評分。
策略：
  1. OpenCV 頻譜殘差顯著性 → 找出視覺重心
  2. 以重心為中心產生兩種緊湊裁切（0.85 / 0.72）
  3. 是否採用交給評分競賽決定（bot 端：贏 ≥2 分才用）

不裁：太小張（<800px 短邊，裁了會傷解析度）
"""
from __future__ import annotations

import cv2
import numpy as np
from typing import Optional


def saliency_center(bgr: np.ndarray) -> Optional[tuple[float, float]]:
    """視覺顯著性重心 (cx, cy)；失敗回 None。"""
    try:
        sal = cv2.saliency.StaticSaliencySpectralResidual_create()
        ok, salmap = sal.computeSaliency(bgr)
        if not ok:
            return None
        m = salmap.astype(np.float64)
        total = m.sum()
        if total < 1e-9:
            return None
        h, w = m.shape
        ys, xs = np.mgrid[0:h, 0:w]
        return float((m * xs).sum() / total), float((m * ys).sum() / total)
    except Exception:
        return None


def saliency_region(bgr: "np.ndarray", thresh: float = 1.8) -> Optional["np.ndarray"]:
    """主體保護用：回傳顯著區域的布林 mask（True=主體所在）。失敗回 None。"""
    try:
        sal = cv2.saliency.StaticSaliencySpectralResidual_create()
        ok, m = sal.computeSaliency(bgr)
        if not ok:
            return None
        m = m.astype(np.float64)
        mean = m.mean()
        if mean < 1e-9:
            return None
        hot = (m > mean * thresh).astype(np.uint8) * 255
        hot = cv2.morphologyEx(hot, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
        return hot > 0
    except Exception:
        return None


def crop_candidates(bgr: np.ndarray,
                    min_side: int = 800) -> list[tuple[str, np.ndarray]]:
    """產生裁切候選 [(名稱, BGR), …]；不適合裁切回空list。

    候選：
      緊湊/特寫 — 顯著性置中的對稱收緊
      去前景   — 砍掉下面 28%（道路/雜亂前景）
      去天空   — 砍掉上面 20%（過多天空）
    """
    h, w = bgr.shape[:2]
    if min(h, w) < min_side:
        return []

    c = saliency_center(bgr)
    out: list[tuple[str, np.ndarray]] = []
    for name, scale in (("緊湊", 0.85), ("特寫", 0.72)):
        ch, cw = max(1, int(h * scale)), max(1, int(w * scale))
        if c is not None:
            cx, cy = c
            x0 = int(np.clip(cx - cw / 2, 0, w - cw))
            y0 = int(np.clip(cy - ch / 2, 0, h - ch))
        else:
            x0, y0 = (w - cw) // 2, (h - ch) // 2
        out.append((name, bgr[y0:y0 + ch, x0:x0 + cw].copy()))

    # 方向感知：砍前景（道路）/砍天空，結果短邊 ≥640 才出候選
    if int(h * 0.72) >= 640:
        out.append(("去前景", bgr[:int(h * 0.72), :].copy()))
    if int(h * 0.80) >= 640:
        out.append(("去天空", bgr[int(h * 0.20):, :].copy()))
    return out
