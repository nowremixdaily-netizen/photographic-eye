# -*- coding: utf-8 -*-
"""裁切實際執行驗證（Muse 09:37 #5）。

合成一張「留白過多」原圖：參道頂部向上拉伸 30% 天空（模擬退太遠的爛構圖），
跑完整 bot 流程（qwen 裁切 → 干擾移除 → 調色），存後台對照。
"""
import io
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, ".")

import cv2
import numpy as np
from PIL import Image

import declutter
import polish
import scoring

ORIG_SRC = "out/line_644656427763237052_orig.jpg"   # 參道
TEST = "out/line_diagcrop_orig.jpg"
FIXED = "out/line_diagcrop_fixed.jpg"

# ---------- 0) 合成爛構圖：頂部拉伸 30% 空 ----------
img = Image.open(ORIG_SRC).convert("RGB")
arr = np.array(img)
H, W = arr.shape[:2]
ext_h = int(H * 0.30)
top = arr[:200]  # 頂部 200 行
stretched = cv2.resize(top, (W, ext_h), interpolation=cv2.INTER_LINEAR)
synth = np.vstack([stretched, arr])
Image.fromarray(synth).save(TEST, quality=95)
print(f"[0] 合成測試原圖: {W}x{H} -> {W}x{H+ext_h}（頂部多 {ext_h}px 空）")
raw = open(TEST, "rb").read()

# ---------- 1) qwen 裁切判定 ----------
t0 = time.time()
crop_info = scoring.analyze_crop(raw, model="qwen2.5vl:7b")
print(f"[1] 裁切判定 ({time.time()-t0:.0f}s): {crop_info}")

work_raw = raw
if crop_info and crop_info.get("needs_crop"):
    c = crop_info["crop"]
    bgr = declutter.cv2_rgb_to_bgr(np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")))
    cropped_bgr, px = scoring.apply_crop_pct(bgr, c)
    if cropped_bgr is not None:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB),
                               [cv2.IMWRITE_JPEG_QUALITY, 95])
        work_raw = buf.tobytes()
        print(f"[1] ✓ 已裁切 L{c['left']}% T{c['top']}% R{c['right']}% B{c['bottom']}% "
              f"（{cropped_bgr.shape[1]}x{cropped_bgr.shape[0]}）｜理由: {crop_info.get('reason')}")
        for cl in (crop_info.get("clamped") or []):
            print(f"    保護夾: {cl}")
else:
    print("[1] ✗ qwen 判定不裁切——驗證失敗（合成圖應該要裁 top）")
    sys.exit(1)

# ---------- 2) 場景 → 干擾移除（與 bot 相同） ----------
scene = scoring.analyze_scene(work_raw, model="qwen2.5vl:7b")
is_about_people = bool((scene or {}).get("is_about_people", True))
print(f"[2] 場景: {scene.get('main_subject')} is_about_people={is_about_people}")

bgr = declutter.cv2_rgb_to_bgr(
    np.asarray(Image.open(io.BytesIO(work_raw)).convert("RGB")))
types = list(declutter.ALLOW_KEYS)
if is_about_people:
    print("[2] 人像主體，不動人")
else:
    cleaned, removed = declutter.declutter_full(
        bgr, types, passes=4, aggressive_people=True)
    if cleaned is not None:
        labels = {}
        for f in removed:
            labels[f["label"]] = labels.get(f["label"], 0) + 1
        buf = io.BytesIO()
        Image.fromarray(declutter.cv2_bgr_to_rgb(cleaned)).save(buf, "JPEG", quality=95)
        work_raw = buf.getvalue()
        print(f"[2] ✓ 移除: {'·'.join(f'{n}{l}' for l, n in labels.items())}")
    else:
        print(f"[2] 未移除: {declutter.last_error}")

# ---------- 3) 調色 ----------
polished = polish.polish_image(work_raw, strength=2) or work_raw
open(FIXED, "wb").write(polished)

final = Image.open(io.BytesIO(polished))
print(f"[3] 成品: {final.size[0]}x{final.size[1]}（原 {W}x{H+ext_h}）")
print(f"已存 {TEST}\n已存 {FIXED}")
