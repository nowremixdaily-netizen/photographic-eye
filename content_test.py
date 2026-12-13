# -*- coding: utf-8 -*-
"""直接測試 LINE 內容下載 API，看完整的回應細節。"""
import json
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
msg_id = sys.argv[1] if len(sys.argv) > 1 else "644240533044068541"

url = f"https://api.line.me/v2/bot/message/{msg_id}/content"
print("GET", url)
print("proxy 設定:", {k: v for k, v in dict(
    http_proxy=env.get("http_proxy"), https_proxy=env.get("https_proxy")).items() if v},
    requests.utils.getproxies())

r = requests.get(url, headers={"Authorization": f"Bearer {tok}"}, timeout=30)
print("status:", r.status_code)
print("headers:", dict(r.headers))
print("body[:300]:", r.content[:300])

# 順便驗 token 有效性（這個之前是 200）
r2 = requests.get("https://api.line.me/v2/bot/info",
                  headers={"Authorization": f"Bearer {tok}"}, timeout=15)
print("\nbot info status:", r2.status_code)
try:
    print(json.dumps(r2.json(), ensure_ascii=False)[:200])
except Exception:
    print(r2.content[:200])
