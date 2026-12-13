# -*- coding: utf-8 -*-
"""端到端迴路測試：模擬一則 LINE 文字回饋打進 webhook。"""
import base64
import hashlib
import hmac
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")
import requests

with open(".env", encoding="utf-8") as f:
    secret = ""
    for line in f:
        if line.startswith("LINE_CHANNEL_SECRET="):
            secret = line.split("=", 1)[1].strip()

body = json.dumps({
    "destination": "Utest",
    "events": [{
        "type": "message",
        "replyToken": "loop-test-token",
        # 用真實用戶 ID（bot 自己的 ID 會把 last_user.txt 蓋掉，推播會炸）
        "source": {"userId": "Ub3d888e19589df4c58a21f3ff3e64151"},
        "message": {"id": f"loop-test-{sys.argv[1] if len(sys.argv) > 1 else '001'}",
                    "type": "text", "text": "迴路測試：這是模擬回饋"},
    }],
}).encode()

sig = base64.b64encode(hmac.new(secret.encode(), body, hashlib.sha256).digest()).decode()
r = requests.post("http://127.0.0.1:8000/callback", data=body,
                  headers={"X-Line-Signature": sig}, timeout=10)
print("webhook:", r.status_code, r.text)

r2 = requests.get("http://127.0.0.1:8000/feedback?since=0", timeout=10)
print("feedback:", r2.text)
