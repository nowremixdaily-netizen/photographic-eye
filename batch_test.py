# -*- coding: utf-8 -*-
"""夜測批次：400 張照片（風景/人物/動物/城市 各 100）→ 修圖 → 前/後 PDF

三階段都有 checkpoint（重跑會跳過已完成）：
  1. download: Commons 搜尋每類照片，下載 1472px 縮圖
  2. polish:  每張跑大眾風格檔（feedback=None → healthy mass profile）
  3. pdf:     PIL 拼頁（左原圖右修圖，4 對/頁）→ 多頁 PDF

用法：python batch_test.py [download|polish|pdf|all]
"""
import io
import json
import os
import sys
import time
import urllib.parse
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
from PIL import Image

import polish

BASE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(BASE, "batch_test")
RAW_DIR = os.path.join(WORK, "raw")
OUT_DIR = os.path.join(WORK, "polished")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

TARGET_PER_CAT = 100
UA = {"User-Agent": "photography-eye-batch-test/1.0 (contact: local test)"}

CATEGORIES = {
    "風景": [
        "mountain landscape photograph", "lake landscape scenery",
        "sunset landscape photograph", "forest landscape photograph",
        "coast landscape photograph", "river valley landscape",
    ],
    "人物": [
        "portrait photograph man", "portrait photograph woman",
        "people walking street photograph", "group people photograph outdoors",
        "child portrait photograph", "couple photograph outdoors",
    ],
    "動物": [
        "dog photograph breed", "cat photograph pet",
        "wildlife photograph animal", "bird photograph wild",
        "zoo animal photograph", "horse photograph meadow",
    ],
    "城市": [
        "city skyline photograph", "street photograph city urban",
        "city buildings architecture photograph", "night city photograph",
        "old town street photograph", "modern city skyscrapers photograph",
    ],
}


def api_json(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def _safe_stem(title: str) -> str:
    """Commons 標題 → 安全檔名主幹（去 File: 前綴、去非法字元、去副檔名）。

    Windows 檔名含冒號會變成 NTFS 交替資料流——JPEG 會寫進隱形資料流、
    實體檔案變空殼（本輪實測踩雷）。
    """
    import re
    fn = title.split(":", 1)[-1] if title.lower().startswith("file:") else title
    fn = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", fn)
    stem = os.path.splitext(fn)[0]
    return stem[:60].strip() or "img"


def search_thumbs(query, limit=120):
    """Commons 搜尋，回傳 [{title, thumburl(1472px)}]"""
    q = urllib.parse.quote(f"filetype:bitmap {query}")
    url = ("https://commons.wikimedia.org/w/api.php?action=query&generator=search"
           f"&gsrsearch={q}&gsrlimit={limit}&gsrnamespace=6"
           "&prop=imageinfo&iiprop=url|size|mime&iiurlwidth=1472&format=json")
    try:
        data = api_json(url)
    except Exception:
        return []
    out = []
    for p in data.get("query", {}).get("pages", {}).values():
        for ii in p.get("imageinfo", []):
            if ii.get("mime") not in ("image/jpeg", "image/png"):
                continue
            w, h = ii.get("width", 0), ii.get("height", 0)
            if w < 800 or w > 8000:
                continue
            thumb = ii.get("thumburl") or ii.get("url")
            if not thumb:
                continue
            out.append({"title": p.get("title", ""), "url": thumb,
                        "w": w, "h": h})
    return out


def download_one(item, dest):
    req = urllib.request.Request(item["url"], headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    img = Image.open(io.BytesIO(data)).convert("RGB")
    # 統一長邊 1472（跟 LINE 照片同級）
    if max(img.size) > 1472:
        ratio = 1472 / max(img.size)
        img = img.resize((max(1, int(img.width * ratio)),
                          max(1, int(img.height * ratio))), Image.LANCZOS)
    img.save(dest, "JPEG", quality=90)
    return len(data)


def phase_download():
    manifest = {}
    for cat, queries in CATEGORIES.items():
        have = sorted(f for f in os.listdir(RAW_DIR)
                      if f.startswith(cat + "_"))
        print(f"[download] {cat}: 已有 {len(have)}", flush=True)
        if len(have) >= TARGET_PER_CAT:
            manifest[cat] = len(have)
            continue
        seen = set(have)
        count = len(have)
        for qi, query in enumerate(queries):
            if count >= TARGET_PER_CAT:
                break
            print(f"[download] {cat} 搜尋: {query}", flush=True)
            items = search_thumbs(query, limit=130)
            print(f"  候選 {len(items)}", flush=True)
            for item in items:
                if count >= TARGET_PER_CAT:
                    break
                stem = _safe_stem(item["title"])
                key = f"{cat}_{count:03d}_{stem}"
                if key in seen:
                    continue
                dest = os.path.join(RAW_DIR, key + ".jpg")
                try:
                    download_one(item, dest)
                    count += 1
                    if count % 20 == 0:
                        print(f"  {cat}: {count}/{TARGET_PER_CAT}", flush=True)
                except Exception as e:
                    try:
                        if os.path.exists(dest):
                            os.remove(dest)
                    except OSError:
                        pass
                    continue
            time.sleep(1)  # API 禮貌間隔
        manifest[cat] = count
        print(f"[download] {cat} 完成: {count}", flush=True)
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


def phase_polish():
    files = sorted(f for f in os.listdir(RAW_DIR) if f.endswith(".jpg"))
    total = len(files)
    print(f"[polish] 共 {total} 張", flush=True)
    t0 = time.time()
    done = 0
    for i, fn in enumerate(files):
        src = os.path.join(RAW_DIR, fn)
        dst = os.path.join(OUT_DIR, fn)
        if os.path.exists(dst):
            done += 1
            continue
        try:
            raw = open(src, "rb").read()
            fixed = polish.polish_image(raw, feedback=None, strength=2)
            if fixed:
                with open(dst, "wb") as f:
                    f.write(fixed)
            else:
                # 修圖失敗就複製原圖保持配對
                with open(dst, "wb") as f:
                    f.write(raw)
        except Exception as e:
            print(f"  失敗 {fn}: {e}", flush=True)
            with open(dst, "wb") as f:
                f.write(open(src, "rb").read())
        done += 1
        if done % 25 == 0:
            rate = done / max(time.time() - t0, 1)
            eta = (total - done) / max(rate, 0.01) / 60
            print(f"[polish] {done}/{total}（{rate:.1f}張/秒，剩 {eta:.0f} 分）",
                  flush=True)
    print(f"[polish] 完成 {done} 張", flush=True)


def _pair_cell(img_path, width, height):
    """載入並縮放到 cell 尺寸（保持比例置中）"""
    img = Image.open(img_path).convert("RGB")
    ratio = min(width / img.width, height / img.height)
    nw, nh = int(img.width * ratio), int(img.height * ratio)
    img = img.resize((max(1, nw), max(1, nh)), Image.LANCZOS)
    cell = Image.new("RGB", (width, height), (28, 28, 32))
    cell.paste(img, ((width - nw) // 2, (height - nh) // 2))
    return cell


def phase_pdf():
    try:
        from PIL import ImageDraw, ImageFont
    except ImportError:
        print("需要 Pillow")
        return
    files = sorted(f for f in os.listdir(RAW_DIR) if f.endswith(".jpg"))
    # 依類別分組排序
    cats = ["風景", "人物", "動物", "城市"]
    grouped = {c: [] for c in cats}
    for fn in files:
        for c in cats:
            if fn.startswith(c + "_"):
                grouped[c].append(fn)
                break

    PW, PH = 1240, 1754  # A4 @150dpi
    COL_W = (PW - 60) // 2  # 左右兩欄（原圖|修圖）
    ROW_H = 380
    ROWS_PER_PAGE = 4
    pairs_per_page = ROWS_PER_PAGE
    label_h = 26

    pages = []
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msjh.ttc", 15)
    except Exception:
        font = None

    def make_page(pairs):
        page = Image.new("RGB", (PW, PH), (18, 18, 22))
        d = ImageDraw.Draw(page)
        y = 40
        for (fn, label) in pairs:
            rawp = os.path.join(RAW_DIR, fn)
            fixp = os.path.join(OUT_DIR, fn)
            left = _pair_cell(rawp, COL_W, ROW_H - label_h)
            right = _pair_cell(fixp, COL_W, ROW_H - label_h)
            page.paste(left, (30, y + label_h))
            page.paste(right, (30 + COL_W, y + label_h))
            # 標籤：左「原圖」右「修圖」+ 檔名
            d.rectangle([30, y, 30 + COL_W, y + 20], fill=(60, 60, 70))
            d.rectangle([30 + COL_W, y, 30 + COL_W * 2, y + 20],
                       fill=(30, 90, 45))
            if font:
                d.text((36, y + 2), "原圖", fill=(255, 255, 255), font=font)
                d.text((30 + COL_W + 6, y + 2), "修圖 ✨", fill=(220, 255, 225),
                       font=font)
                d.text((130, y + 2), label[:60], fill=(180, 180, 190), font=font)
            else:
                d.text((36, y + 2), "原圖", fill=(255, 255, 255))
                d.text((30 + COL_W + 6, y + 2), "修圖", fill=(220, 255, 225))
            y += ROW_H
        return page

    # 封面
    cover = Image.new("RGB", (PW, PH), (18, 18, 22))
    cd = ImageDraw.Draw(cover)
    try:
        bigfont = ImageFont.truetype("C:/Windows/Fonts/msjh.ttc", 42)
        midfont = ImageFont.truetype("C:/Windows/Fonts/msjh.ttc", 26)
    except Exception:
        bigfont = midfont = None
    cd.text((60, 200), "攝影眼 大眾風修圖 · 400 張夜測",
            fill=(255, 220, 120), font=bigfont)
    yy = 320
    for c in cats:
        cd.text((80, yy), f"{c}：{len(grouped[c])} 張", fill=(230, 230, 235),
                font=midfont)
        yy += 48
    cd.text((80, yy + 40), "左 = 原圖　右 = 大眾風格檔修圖", fill=(180, 180, 190),
            font=midfont)
    cd.text((80, yy + 100), time.strftime("產生時間 %Y-%m-%d %H:%M"),
            fill=(150, 150, 160), font=midfont)
    pages.append(cover)

    for c in cats:
        fl = grouped[c]
        for i in range(0, len(fl), pairs_per_page):
            chunk = fl[i:i + pairs_per_page]
            pairs = [(fn, f"{c} · {fn}") for fn in chunk]
            pages.append(make_page(pairs))

    out_pdf = os.path.join(WORK, "batch_result.pdf")
    pages[0].save(out_pdf, save_all=True, append_images=pages[1:],
                  resolution=150.0, quality=82)
    size_mb = os.path.getsize(out_pdf) / 1024 / 1024
    print(f"[pdf] 完成: {out_pdf}（{len(pages)} 頁，{size_mb:.0f} MB）", flush=True)


if __name__ == "__main__":
    phase = sys.argv[1] if len(sys.argv) > 1 else "all"
    if phase in ("download", "all"):
        phase_download()
    if phase in ("polish", "all"):
        phase_polish()
    if phase in ("pdf", "all"):
        phase_pdf()
