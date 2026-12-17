# -*- coding: utf-8 -*-
"""AI 師傅的回覆通道：推播訊息給用戶的 LINE。

用法：python notify.py 訊息內容（可多段）
     或：python notify.py --file msg.txt
     或：echo 訊息 | python notify.py

完成回報規則（Muse 12-17 21:39）：每次任務完成必須 POST 回報到 /admin/feedback，
不能只在自己的畫面顯示完成。本程式在 LINE 推播成功後自動同步 POST 一份
【回報】到 http://127.0.0.1:8000/admin/feedback（佇列 userId=muse），
文字本身已以【回報】開頭時不再重複 POST（避免迴圈）；NO_ADMIN_POST=1 可停用。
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
if r.status_code != 200:
    sys.exit(1)

# 完成回報同步 POST 到 /admin/feedback（Muse 12-17 21:39 規則）：
# LINE 推播成功後自動回報一份到佇列（【回報】開頭），Muse 端讀佇列即可收到；失敗不中斷（只印警告）。
# 文字本身已是【回報】則跳過（避免送達後轉推造成迴圈）；NO_ADMIN_POST=1 可停用。
import os as _os
if not text.startswith("【回報】") and _os.environ.get("NO_ADMIN_POST") != "1":
    _key = env.get("ADMIN_KEY", "")
    if _key:
        try:
            import datetime as _dt
            _r = requests.post(
                "http://127.0.0.1:8000/admin/feedback",
                params={"key": _key},
                json={"text": f"【回報】{_dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n{text}"},
                timeout=10,
            )
            print("admin-feedback POST:", _r.status_code, _r.text[:120])
        except Exception as _e:
            print("admin-feedback POST 失敗（不中斷）:", _e)
sys.exit(0)
