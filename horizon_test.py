# -*- coding: utf-8 -*-
"""has_horizon 判定測試：人像/動物應 False，風景/城市應 True"""
import glob
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
import scoring

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE, "batch_test", "raw")

tests = [
    ("out/recovered_user_photo.jpg", "酒杯靜物"),
]
for cat in ["人物", "動物", "風景", "城市"]:
    pats = sorted(glob.glob(os.path.join(SRC, cat + "_0*.jpg")))[:2]
    for p in pats:
        tests.append((p, cat))

for path, label in tests:
    raw = open(path, "rb").read()
    s = scoring.analyze_scene(raw)
    print(f"{label}: horizon={s['has_horizon']} subject={s['main_subject']}"
          f" people={s['is_about_people']}")
