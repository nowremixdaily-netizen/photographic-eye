# -*- coding: utf-8 -*-
"""驗證 VLM 能不能看到右邊那台殘留的車"""
import sys

sys.stdout.reconfigure(encoding="utf-8")
import scoring

raw = open("out/line_644386657344159876_fixed.jpg", "rb").read()
r = scoring._ask(raw, """這張照片裡還有任何汽車、機車、公車、卡車殘留嗎？
注意畫面邊緣只露出一半的車輛也算！只輸出 JSON：
{"remaining": ["car等類型，沒有則空陣列"], "location": "殘留位置（左邊/右邊/上面/下面/中間/無）", "desc": "20字內描述"}""",
    "qwen2.5vl:7b")
print("VLM 殘留檢查:", r)
