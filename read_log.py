# -*- coding: utf-8 -*-
"""讀取被鎖住的 bot.log（共用模式讀取 UTF-16）"""
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bot.log")
f = open(p, "rb")
raw = f.read()
f.close()
text = raw.decode("utf-8", errors="replace")  # bot 的 _log 是 UTF-8
lines = text.splitlines()
hits = [l for l in lines if ("攝影眼" in l) or ("收到" in l) or ("風格" in l) or ("裁切" in l) or ("移除" in l) or ("超解析" in l)]
print("\n".join(hits[-60:]))
