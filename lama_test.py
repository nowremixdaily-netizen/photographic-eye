# -*- coding: utf-8 -*-
"""LaMa 補景單元測試（Python 內部設路徑，避免 shell 編碼搗亂）"""
import sys
import traceback

sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import os

lama_path = Path(__file__).resolve().parent / "big-lama.pt"
print("權重存在:", lama_path.exists(), lama_path.name)
os.environ["LAMA_MODEL"] = str(lama_path)

try:
    from simple_lama_inpainting import SimpleLama
    lama = SimpleLama()
    print("LaMa init OK")

    # 小圖補景測試
    from PIL import Image
    import numpy as np
    img = Image.new("RGB", (256, 256), (100, 150, 200))
    mask = Image.new("L", (256, 256), 0)
    m = np.zeros((256, 256), dtype=np.uint8)
    m[100:150, 100:150] = 255
    mask = Image.fromarray(m)
    out = lama(img, mask)
    print("補景呼叫 OK:", out.size, out.getpixel((128, 128)))
except Exception:
    traceback.print_exc()
