# -*- coding: utf-8 -*-
"""把剛才下載成功的用戶照片跑完整管線（評分→修圖→再評分），
然後用 push 把結果推播給跟隨者，做端到端驗證。"""
import sys

sys.stdout.reconfigure(encoding="utf-8")
import requests

import scoring
import polish

with open(".env", encoding="utf-8") as f:
    env = {}
    for line in f:
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()

tok = env["LINE_CHANNEL_ACCESS_TOKEN"]
headers = {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}

raw = open("out/recovered_user_photo.jpg", "rb").read()
print("原圖:", len(raw), "bytes")

s0 = scoring.score_image(raw, model=env.get("OLLAMA_MODEL", "qwen2.5vl:7b"))
print("原圖評分:", s0)

fixed = polish.polish_image(raw, strength=2)
print("修圖:", len(fixed), "bytes")
s1 = scoring.score_image(fixed, model=env.get("OLLAMA_MODEL", "qwen2.5vl:7b"))
print("修圖後評分:", s1)

name = "line_644240533044068541_fixed.jpg"
open("out/" + name, "wb").write(fixed)
print("已存 out/" + name)

# 取得跟隨者 ID（就是傳照片給 bot 的你）
r = requests.get("https://api.line.me/v2/bot/followers/ids",
                 headers=headers, timeout=15)
print("followers API:", r.status_code, r.text[:120])
uids = r.json().get("userIds", [])
if not uids:
    print("沒有跟隨者，改請用戶重傳")
    sys.exit(0)
uid = uids[0]
print("目標 user:", uid[:12], "…")

base = env.get("PUBLIC_BASE", "https://aspect-subarctic-chowder.ngrok-free.dev")
gained = (s1["score"] - s0["score"]) if (s0 and s1) else 0
text = (f"📸 攝影眼評析（剛才那張的補送）\n"
        f"原圖：{s0['score']} 分 — {s0['reasons']}\n"
        f"修圖後：{s1['score']} 分（強度 2）{'↑' if gained > 0 else '→'}\n"
        f"{'大眾緣提升了 %d 分 📈' % gained if gained > 0 else '分數持平，但質感已優化。'}")

msgs = [
    {"type": "text", "text": text},
    {"type": "image", "originalContentUrl": f"{base}/files/{name}",
     "previewImageUrl": f"{base}/files/{name}"},
]
r = requests.post("https://api.line.me/v2/bot/message/push",
                  headers=headers, json={"to": uid, "messages": msgs}, timeout=15)
print("push:", r.status_code, r.text[:200])
