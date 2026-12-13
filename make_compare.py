# -*- coding: utf-8 -*-
"""生成 before/after 對比圖供人工檢視補景品質"""
import sys

sys.stdout.reconfigure(encoding="utf-8")
from PIL import Image, ImageDraw

before = Image.open("declutter_test_photo.jpg")
after = Image.open("declutter_test_result.jpg")
if before.size != after.size:
    after = after.resize(before.size, Image.LANCZOS)

w, h = before.size
pad, label_h = 16, 56
combo = Image.new("RGB", (w * 2 + pad * 3, h + label_h + pad * 2), (24, 24, 28))
combo.paste(before, (pad, label_h))
combo.paste(after, (w + pad * 2, label_h))
d = ImageDraw.Draw(combo)
try:
    from PIL import ImageFont
    font = ImageFont.truetype("C:/Windows/Fonts/msjh.ttc", 28)
except Exception:
    font = None
d.text((pad + 10, 12), "BEFORE — 2 遊客擋住教堂", fill=(255, 210, 90), font=font)
d.text((w + pad * 2 + 10, 12), "AFTER — LaMa AI 補景移除", fill=(120, 255, 140), font=font)
combo.save("declutter_compare.jpg", quality=90)
print("已存 declutter_compare.jpg", combo.size)
