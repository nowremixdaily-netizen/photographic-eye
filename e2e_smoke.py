# -*- coding: utf-8 -*-
"""煙霧測試：直接跑 bot.py 的真實處理流程（含回覆文字建構）。

上次 NameError 發生在文字建構段，selftest 沒覆蓋到——
本測試 monkeypatch LINE I/O，跑完整 _process_photo_inner。
"""
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
import bot

IMG = sys.argv[1] if len(sys.argv) > 1 else "out/recovered_user_photo.jpg"
raw = open(IMG, "rb").read()

# monkeypatch：不打 LINE，只攔截送出的內容
sent = []
bot.download_line_content = lambda mid: raw
bot.reply_text = lambda rt, text: True
bot.send_result = lambda rt, uid, text, url: sent.append((text, url))

t0 = time.time()
bot._process_photo_inner("fake-token", "Ufake", f"smoke-{int(time.time())}")
print(f"\n===== 全程 {time.time()-t0:.1f}s =====")
if sent:
    text, url = sent[-1]
    print("── 送出的訊息文字 ──")
    print(text)
    print("── 圖片 URL ──")
    print(url)
    assert "📸" in text, "回覆文字建構失敗"
    print("\n煙霧測試通過 ✅")
else:
    print("\n⚠ 沒有送出任何結果！")
    sys.exit(1)
