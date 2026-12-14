# -*- coding: utf-8 -*-
"""AI 師傅的回覆通道：推播訊息給用戶的 LINE。

用法：python notify.py 訊息內容（可多段）
     或：python notify.py --file msg.txt
     或：echo 訊息 | python notify.py
"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stdin.reconfigure(encoding="utf-8", errors="replace")
import requests


def _read_stdin_text() -> str:
    data = sys.stdin.buffer.read()
    if not data:
        return ""
    # PowerShell 5.1 管道可能送出 UTF-16LE(BOM) 或系統碼頁(cp950)；優先嘗試 UTF-8
    if data.startswith(b"\xff\xfe") or data.startswith(b"\xfe\xff"):
        return data.decode("utf-16").strip()
    for enc in ("utf-8-sig", "utf-8"):
        try:
            return data.decode(enc).strip()
        except UnicodeDecodeError:
            continue
    # fallback：Windows 中文環境常見 cp950
    return data.decode("cp950", errors="replace").strip()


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

if len(sys.argv) > 2 and sys.argv[1] == "--file":
    text = open(sys.argv[2], encoding="utf-8").read().strip()
elif len(sys.argv) > 1:
    text = " ".join(sys.argv[1:])
else:
    text = _read_stdin_text()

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
