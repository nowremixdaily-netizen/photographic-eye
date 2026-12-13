# -*- coding: utf-8 -*-
"""實測：VLM 定位掃描 → 區域強攻移除殘留的右邊藍車"""
import io
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from PIL import Image

import scoring
import declutter

raw = open("out/line_644386657344159876_fixed.jpg", "rb").read()
bgr = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))[:, :, ::-1].copy()
print(f"輸入: {bgr.shape}")

t0 = time.time()
verify = scoring.verify_clutter(raw)
print(f"VLM 殘留複查 [{time.time()-t0:.1f}s]: {verify}")

if verify and verify["remaining"]:
    t0 = time.time()
    swept, found = declutter.region_sweep(
        bgr, verify["remaining"], verify["location"])
    if swept is not None and found:
        print(f"區域強攻 [{time.time()-t0:.1f}s]: 移除 {len(found)} 項")
        for f in found:
            print(f"  - {f['label']} conf={f['conf']:.2f} {[round(v) for v in f['box']]}")
        Image.fromarray(swept[:, :, ::-1]).save("region_sweep_result.jpg", "JPEG", quality=92)
        print("已存 region_sweep_result.jpg")
        # 再驗一次
        import io as _io
        buf = _io.BytesIO()
        Image.fromarray(swept[:, :, ::-1]).save(buf, "JPEG", quality=95)
        again = scoring.verify_clutter(buf.getvalue())
        print(f"移除後再複查: {again}")
    else:
        print("區域強攻沒抓到（偵測器仍看不到）")
else:
    print("無殘留")
