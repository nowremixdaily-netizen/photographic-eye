# -*- coding: utf-8 -*-
"""裁切驗證 v2：廣場底部加大死前景（35% 模糊延伸）。"""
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

ORIG_SRC = "out/line_644644791271555567_orig.jpg"   # 廣場（1人 top-right）
TEST = "out/line_diagcrop_orig.jpg"
FIXED = "out/line_diagcrop_fixed.jpg"

arr = np.array(Image.open(ORIG_SRC).convert("RGB"))
H, W = arr.shape[:2]
ext_h = int(H * 0.35)
bottom = arr[-150:]  # 底部 150 行
stretched = cv2.resize(bottom, (W, ext_h), interpolation=cv2.INTER_LINEAR)
stretched = cv2.GaussianBlur(stretched, (31, 31), 12)  # 死前景：模糊無細節
synth = np.vstack([arr, stretched])
Image.fromarray(synth).save(TEST, quality=95)
print(f"[0] 合成: {W}x{H} -> {W}x{H+ext_h}（底部多 {ext_h}px 模糊死空間）")
raw = open(TEST, "rb").read()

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
              f"（{cropped_bgr.shape[1]}x{cropped_bgr.shape[0]}）｜{crop_info.get('reason')}")
        for cl in (crop_info.get("clamped") or []):
            print(f"    保護夾: {cl}")
else:
    print("[1] ✗ 不裁切——驗證失敗")
    sys.exit(1)

# 場景+干擾移除（與 bot 相同；此圖人少 → 通常小規模清理或無）
scene = scoring.analyze_scene(work_raw, model="qwen2.5vl:7b")
is_about_people = bool((scene or {}).get("is_about_people", True))
print(f"[2] 場景: {scene.get('main_subject')} people={is_about_people}")
if not is_about_people:
    bgr = declutter.cv2_rgb_to_bgr(
        np.asarray(Image.open(io.BytesIO(work_raw)).convert("RGB")))
    cleaned, removed = declutter.declutter_full(
        bgr, list(declutter.ALLOW_KEYS), passes=4, aggressive_people=True)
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

polished = polish.polish_image(work_raw, strength=2) or work_raw
open(FIXED, "wb").write(polished)
final = Image.open(io.BytesIO(polished))
print(f"[3] 成品: {final.size[0]}x{final.size[1]}（原 {W}x{H+ext_h}）")
print(f"已存 {TEST}")
print(f"已存 {FIXED}")
