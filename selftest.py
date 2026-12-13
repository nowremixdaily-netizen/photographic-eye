# -*- coding: utf-8 -*-
"""本地自測 v3：模擬 bot 完整新流程
分析 → (必要時) AI超解析 → 對症修圖 → 三風格競賽 → 勝出者
"""
import io
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
from PIL import Image

import scoring
import polish


def _fmt(s):
    if s is None:
        return "None"
    return (f"{s['total']}分 維度(曝{s['exposure']} 色{s['color']} 構{s['composition']} "
            f"清{s['sharpness']} 睛{s['appeal']} 噪{s['noise']})｜{s['reasons']}")


def make_dim_hazy() -> bytes:
    w, h = 640, 480
    yy, xx = np.mgrid[0:h, 0:w]
    r = 90 + 30 * np.sin(xx / 40.0) + 10
    g = 115 + 25 * np.cos(yy / 60.0) + 10
    b = 95 + 20 * np.sin((xx + yy) / 50.0) + 10
    img = np.stack([r, g, b], axis=2).astype(np.uint8)
    img = (img * 0.7 + 70).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=85)
    return buf.getvalue()


def make_dark_noisy() -> bytes:
    rng = np.random.default_rng(7)
    w, h = 640, 480
    base = np.full((h, w, 3), 22.0, dtype=np.float64)
    base[:, :, 2] += 18
    for _ in range(30):
        cx, cy = int(rng.integers(20, w - 20)), int(rng.integers(20, h - 20))
        rr = int(rng.integers(3, 14))
        yy, xx = np.mgrid[cy - 14:cy + 14, cx - 14:cx + 14]
        d = np.clip((xx - cx) ** 2 + (yy - cy) ** 2, 0, rr * rr)
        base[cy - 14:cy + 14, cx - 14:cx + 14, :] += (40 * (1 - d / (rr * rr + 1e-9)))[..., None]
    base += rng.normal(0, 14, base.shape)
    img = np.clip(base, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=70)
    return buf.getvalue()


def make_small_blurry() -> bytes:
    """小尺寸＋輕微模糊（觸發超解析）。"""
    w, h = 320, 240
    yy, xx = np.mgrid[0:h, 0:w]
    r = 120 + 60 * np.sin(xx / 30.0)
    g = 140 + 40 * np.cos(yy / 45.0)
    b = 110 + 50 * np.sin((xx + yy) / 38.0)
    img = np.stack([r, g, b], axis=2)
    img = cv2_blur(img, 3.0)
    buf = io.BytesIO()
    Image.fromarray(img.astype(np.uint8)).save(buf, "JPEG", quality=75)
    return buf.getvalue()


def cv2_blur(arr, sigma):
    import cv2
    return cv2.GaussianBlur(arr.astype(np.uint8), (0, 0), sigma)


samples = [
    ("昏暗霧灰照", make_dim_hazy()),
    ("暗夜雜訊照", make_dark_noisy()),
    ("小張模糊照", make_small_blurry()),
]
try:
    samples.append(("用戶真實照片", open("out/recovered_user_photo.jpg", "rb").read()))
except FileNotFoundError:
    pass

out_dir = r"C:\Users\V\AppData\Local\Temp\opencode"
all_ok = True
for name, raw in samples:
    print(f"\n===== {name} ({len(raw)} bytes) =====")
    t_all = time.time()
    t0 = time.time()
    s0 = scoring.analyze_photo(raw)
    print(f"原圖  {_fmt(s0)}  [{time.time()-t0:.1f}s]")
    if s0 is None:
        all_ok = False
        continue

    work = raw
    if s0["sharpness"] < 55 or s0["noise"] < 45:
        t0 = time.time()
        sr = polish.sr_restore(raw)
        if sr:
            work = sr
            print(f"AI超解析  {len(raw)} → {len(sr)} bytes  [{time.time()-t0:.1f}s]")
        else:
            print("AI超解析  失敗/跳過")

    t0 = time.time()
    base = polish.polish_image(work, feedback=s0, strength=2)
    print(f"對症修圖  {'OK %d bytes' % len(base) if base else 'FAIL'}  [{time.time()-t0:.1f}s]")
    if base is None:
        all_ok = False
        continue

    best_name, best_cand, best_bytes, best_s1 = "", -1, None, None
    for style_name in polish.STYLES:
        t0 = time.time()
        fixed = polish.apply_style(base, style_name)
        s1 = scoring.analyze_photo(fixed) if fixed else None
        cand = s1["total"] if s1 else -1
        print(f"  [{style_name}] {cand}分  [{time.time()-t0:.1f}s]  {_fmt(s1) if s1 else ''}")
        if fixed and cand >= 0 and (best_bytes is None or cand > best_cand):
            best_name, best_cand, best_bytes, best_s1 = style_name, cand, fixed, s1

    if best_bytes:
        d = best_cand - s0["total"]
        print(f"===> 勝出 [{best_name}] {best_cand} 分，總分變化 {'+' if d > 0 else ''}{d}，"
              f"全程 {time.time()-t_all:.1f}s")
        if d <= 0 and s0["total"] < 75:
            all_ok = False
        open(rf"{out_dir}\pe3_{name}_winner.jpg", "wb").write(best_bytes)

print("\n全部通過 ✅" if all_ok else "\n有樣本未提升 ⚠")
