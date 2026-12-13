# -*- coding: utf-8 -*-
"""評審模型 A/B 測試：qwen2.5vl:7b vs qwen3-vl:8b

同一組照片跑雙評審，比較：
1. 維度分數的鑑別度（分數散布範圍）
2. 回應速度
3. reasons 品質
"""
import io
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
from PIL import Image

import scoring

def make_dim_hazy() -> bytes:
    w, h = 640, 480
    yy, xx = np.mgrid[0:h, 0:w]
    r = 90 + 30 * np.sin(xx / 40.0) + 10
    g = 115 + 25 * np.cos(yy / 60.0) + 10
    b = 95 + 20 * np.sin((xx + yy) / 50.0) + 10
    img = np.stack([r, g, b], axis=2).astype(np.uint8)
    img = (img * 0.7 + 70).astype(np.uint8)
    buf = io.BytesIO(); Image.fromarray(img).save(buf, "JPEG", quality=85)
    return buf.getvalue()

def make_good() -> bytes:
    """構圖正常的漸層風景照。"""
    w, h = 640, 480
    yy, xx = np.mgrid[0:h, 0:w]
    sky = np.clip(255 - yy / h * 160, 0, 255)
    r = sky * 0.55 + 60; g = sky * 0.6 + 40; b = sky * 0.95 + 30
    img = np.stack([r, g, b], axis=2)
    # 地平線上「太陽」
    mask = (xx - w * 0.62) ** 2 + (yy - h * 0.35) ** 2 < 40 ** 2
    img[mask] = [255, 245, 225]
    img = np.clip(img + np.random.default_rng(3).normal(0, 3, img.shape), 0, 255)
    buf = io.BytesIO(); Image.fromarray(img.astype(np.uint8)).save(buf, "JPEG", quality=92)
    return buf.getvalue()

samples = [
    ("爛照(霧灰)", make_dim_hazy()),
    ("好照(漸層)", make_good()),
]
try:
    samples.append(("真實照片", open("out/recovered_user_photo.jpg", "rb").read()))
except FileNotFoundError:
    pass

for model in ["qwen2.5vl:7b", "qwen3-vl:8b"]:
    print(f"\n======== {model} ========")
    for name, raw in samples:
        t0 = time.time()
        s = scoring.analyze_photo(raw, model=model)
        dt = time.time() - t0
        if s is None:
            print(f"  {name}: 分析失敗/模型不存在")
            continue
        print(f"  {name}: {s['total']}分 "
              f"(曝{s['exposure']} 色{s['color']} 構{s['composition']} "
              f"清{s['sharpness']} 睛{s['appeal']}) [{dt:.1f}s] {s['reasons']}")
