# -*- coding: utf-8 -*-
"""AI 師傅的回覆通道：推播訊息給用戶的 LINE。

用法：python notify.py 訊息內容（可多段）
     或：echo 訊息 | python notify.py
"""
import sys

sys.stdout.reconfigure(encoding="utf-8")
import requests

with open(".env", encoding="utf-8") as f:
    env = {}
    for line in f:
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()

tok = env["LINE_CHANNEL_ACCESS_TOKEN"]
try:
    uid = open("out/last_user.txt", encoding="utf-8").read().strip()
except FileNotFoundError:
    print("找不到 out/last_user.txt（用戶還沒傳過訊息）")
    sys.exit(1)

if len(sys.argv) > 1:
    text = " ".join(sys.argv[1:])
else:
    text = sys.stdin.read().strip()

if not text:
    print("沒有訊息內容")
    sys.exit(1)

r = requests.post(
    "https://api.line.me/v2/bot/message/push",
    headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
    json={"to": uid, "messages": [{"type": "text", "text": text}]},
    timeout=15,
)
print("push:", r.status_code, r.text[:120])
sys.exit(0 if r.status_code == 200 else 1)
