# -*- coding: utf-8 -*-
"""webhook 本地模擬測試（不需 LINE 憑證）。"""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")
import requests

body = {
    "destination": "U123",
    "events": [
        {
            "type": "message",
            "replyToken": "fake-token",
            "source": {"userId": "Ufake"},
            "message": {"id": "fake-msg-001", "type": "text", "text": "hi"},
        }
    ],
}

r = requests.post("http://127.0.0.1:8000/callback",
                  data=json.dumps(body).encode(), timeout=10)
print("status:", r.status_code)
print("body:", r.text)

# 簽章錯誤情境：先在 .env 填一個假 secret 才會啟用驗證；此處僅確認端點活著
r2 = requests.get("http://127.0.0.1:8000/health", timeout=10)
print("health:", r2.status_code, r2.text)
