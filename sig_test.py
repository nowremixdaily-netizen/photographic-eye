# -*- coding: utf-8 -*-
"""用 .env 的 secret 產生合法簽章，測試 /callback 是否放行。
若本測試通過(200)但 LINE 真實請求是 403 → .env 的 secret 與 LINE 頻道不一致。
"""
import hashlib
import hmac
import base64
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")
import requests

BASE = "http://127.0.0.1:8000"

secret = ""
with open(".env", encoding="utf-8") as f:
    for line in f:
        if line.startswith("LINE_CHANNEL_SECRET="):
            secret = line.split("=", 1)[1].strip()

print("secret 長度:", len(secret))

body = json.dumps({
    "destination": "Utest",
    "events": [{
        "type": "message",
        "replyToken": "local-signed-test",
        "source": {"userId": "Utest"},
        "message": {"id": "local-test-001", "type": "text", "text": "test"},
    }],
}).encode()

sig = base64.b64encode(hmac.new(secret.encode(), body, hashlib.sha256).digest()).decode()
print("本機簽章(Base64):", sig[:20], "…")
r = requests.post(f"{BASE}/callback", data=body,
                  headers={"X-Line-Signature": sig}, timeout=10)
print("本地簽章請求:", r.status_code, r.text)
print("→ 200 = 簽章程式與 .env secret 一致正常（Base64 格式）")
