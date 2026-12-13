# -*- coding: utf-8 -*-
"""清場秀批次：天然雜亂照片 → 完整清場管線 → 前後對比 PDF

流程：
  1. 下載人潮/車流場景候選（Commons crowd 搜尋池）
  2. YOLO 快篩：偵測到 ≥3 個路人/車輛才算「雜亂」
  3. 完整清場：場景判定 → declutter_full(多輪) → 殘留定位掃描 →
     象限雜物掃描 → 自然風輕修 → 亮度把關
  4. 雙評審前後評分 → PDF 按「移除數」排序（錢鏡頭在前面）

用法：python batch_showcase.py [download|filter|transform|pdf|all]
"""
import io
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")
import cv2
import numpy as np
from PIL import Image

import polish
import scoring
import declutter
import undistort as _und
import crop as _crop_mod

BASE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(BASE, "batch_showcase")
RAW_DIR = os.path.join(WORK, "raw")
OUT_DIR = os.path.join(WORK, "final")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

TARGET = 60          # 目標入選張數
MIN_CLUTTER = 3      # 快篩門檻
UA = {"User-Agent": "photography-eye-showcase/1.0 (local test)"}

QUERIES = [
    "tourists crowd landmark photo", "crowded beach people photo",
    "busy street market people", "tourists photo famous site",
    "crowd square fountain photo", "busy city street pedestrians traffic",
    "people queue tourist attraction", "crowded promenade photo",
    "tourists taking pictures monument", "busy harbour street photo people",
]


def api_json(url, retries=3):
    """API 呼叫（含重試退避；不再無聲吞例外）。"""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except Exception as e:
            if attempt == retries - 1:
                print(f"  [api] 放棄: {type(e).__name__} {e}", flush=True)
                return {}
            time.sleep(2 * (attempt + 1))
    return {}


def _safe_stem(title):
    fn = title.split(":", 1)[-1] if title.lower().startswith("file:") else title
    fn = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", fn)
    return os.path.splitext(fn)[0][:60].strip() or "img"


def phase_download():
    have = [f for f in os.listdir(RAW_DIR) if f.endswith(".jpg")]
    print(f"[download] 已有 {len(have)}", flush=True)
    if len(have) >= 100:
        return
    count = len(have)
    seen = set(have)
    for query in QUERIES:
        if count >= 100:
            break
        q = urllib.parse.quote(f"filetype:bitmap {query}")
        url = ("https://commons.wikimedia.org/w/api.php?action=query&generator=search"
               f"&gsrsearch={q}&gsrlimit=60&gsrnamespace=6"
               "&prop=imageinfo&iiprop=url|size|mime&iiurlwidth=1472&format=json")
        try:
            data = api_json(url)
        except Exception:
            continue
        print(f"[download] {query}", flush=True)
        for p in data.get("query", {}).get("pages", {}).values():
            if count >= 100:
                break
            for ii in p.get("imageinfo", []):
                if ii.get("mime") != "image/jpeg":
                    continue
                if not (700 <= ii.get("width", 0) <= 5000):
                    continue
                stem = _safe_stem(p.get("title", ""))
                key = f"raw_{count:03d}_{stem}"
                if key in seen:
                    continue
                dest = os.path.join(RAW_DIR, key + ".jpg")
                try:
                    req = urllib.request.Request(
                        ii.get("thumburl") or ii.get("url"), headers=UA)
                    with urllib.request.urlopen(req, timeout=60) as r:
                        data_b = r.read()
                    img = Image.open(io.BytesIO(data_b)).convert("RGB")
                    if max(img.size) > 1472:
                        ratio = 1472 / max(img.size)
                        img = img.resize(
                            (int(img.width * ratio), int(img.height * ratio)),
                            Image.LANCZOS)
                    img.save(dest, "JPEG", quality=90)
                    count += 1
                    seen.add(key)
                except Exception:
                    try:
                        if os.path.exists(dest):
                            os.remove(dest)
                    except OSError:
                        pass
        time.sleep(2)  # API 禮貌間隔（防限流）
    print(f"[download] 完成: {count}", flush=True)


def bgr_of(data):
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))[:, :, ::-1].copy()


def to_jpeg(bgr, q=95):
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
    return buf.tobytes() if ok else None


def phase_filter():
    """YOLO 快篩：雜物 ≥3 才入選。"""
    files = sorted(f for f in os.listdir(RAW_DIR) if f.endswith(".jpg"))
    ok_list, total = [], 0
    for fn in files:
        if os.path.exists(os.path.join(RAW_DIR, fn[:-4] + ".skip")):
            continue
        raw = open(os.path.join(RAW_DIR, fn), "rb").read()
        try:
            bgr = bgr_of(raw)
            found = declutter.find_clutter(bgr, ["person", "car", "bus",
                                                  "truck", "motorcycle"])
        except Exception:
            found = []
        if len(found) >= MIN_CLUTTER:
            ok_list.append(fn)
        else:
            # 標記跳過（之後不重篩）
            open(os.path.join(RAW_DIR, fn[:-4] + ".skip"), "w").write("1")
        total += 1
        if total % 20 == 0:
            print(f"[filter] {total}/{len(files)}，入選 {len(ok_list)}",
                  flush=True)
    print(f"[filter] 完成：入選 {len(ok_list)}/{len(files)}", flush=True)
    with open(os.path.join(RAW_DIR, "_picked.json"), "w",
              encoding="utf-8") as f:
        json.dump(ok_list, f, ensure_ascii=False)


def transform_one(raw):
    """清場主秀（保守版）：只移除「少數、明顯多餘」的雜物；人不是一定要排除。"""
    s0 = scoring.analyze_photo(raw)
    if s0 is None:
        return None, "評分異常", 0, 0, 0
    scene = scoring.analyze_scene(raw)
    notes = []
    removed_total = 0
    work = raw

    if scene and scene["clutter_classes"] and not scene["is_about_people"]:
        bgr = bgr_of(work)
        cleaned, removed = declutter.declutter_full(
            bgr, scene["clutter_classes"], passes=1)
        if cleaned is not None and removed:
            labels = {}
            for fi in removed:
                labels[fi["label"]] = labels.get(fi["label"], 0) + 1
            removed_total = len(removed)
            notes.append("🧹" + "、".join(
                f"{n}{lab}" for lab, n in labels.items()))
            work = to_jpeg(cleaned)

            # 只在「移除很少（修補面積小）」時才做補刀，避免越補越糊
            if removed_total <= 3:
                verify = scoring.verify_clutter(work)
                if verify and verify["remaining"] and verify["location"] not in ("無", ""):
                    swept, sfound = declutter.region_sweep(
                        bgr_of(work), verify["remaining"], verify["location"])
                    if swept is not None and sfound:
                        removed_total += len(sfound)
                        notes.append("📍補刀")
                        work = to_jpeg(swept)
    elif scene and scene["is_about_people"]:
        return None, "主體是人（依安全規則不清場）", 0, 0, 0

    # 調正（有地平線時）
    if scene and scene.get("has_horizon") and not scene["is_about_people"]:
        fixed, ang = _und.straighten(bgr_of(work))
        if fixed is not None:
            notes.append(f"🧭{ang:+.1f}°")
            work = to_jpeg(fixed)

    # 自然風輕修 + 亮度把關
    fb = {"weak": s0.get("weak", []), "noise": s0.get("noise", 70)}
    best = polish.polish_image(work, feedback=fb, strength=2)
    if best is None:
        best = work
    qc, _l0, _l1 = polish.qc_brightness(best)
    if qc is not None:
        best = qc
        notes.append("🔆")

    final = scoring.analyze_photo(best)
    ft = final["total"] if final else s0["total"]
    return best, "·".join(notes) or "無可移除", s0["total"], ft, removed_total


def phase_transform():
    try:
        picked = json.load(open(os.path.join(RAW_DIR, "_picked.json"),
                                encoding="utf-8"))
    except Exception:
        picked = []
    print(f"[transform] 入選 {len(picked)} 張", flush=True)
    t0 = time.time()
    for i, fn in enumerate(picked):
        dst = os.path.join(OUT_DIR, fn)
        meta = os.path.join(OUT_DIR, fn[:-4] + ".json")
        if os.path.exists(dst) and os.path.exists(meta):
            continue
        try:
            raw = open(os.path.join(RAW_DIR, fn), "rb").read()
            out, summary, s0t, ftt, removed = transform_one(raw)
            if out is None:
                # 不入秀（安全規則或異常）
                open(os.path.join(RAW_DIR, fn[:-4] + ".skip"), "w").write("2")
                print(f"  跳過 {fn[:36]}: {summary}", flush=True)
                continue
            with open(dst, "wb") as f:
                f.write(out)
            with open(meta, "w", encoding="utf-8") as f:
                json.dump({"summary": summary, "s0": s0t, "final": ftt,
                           "removed": removed}, f, ensure_ascii=False)
        except Exception as e:
            print(f"  失敗 {fn}: {e}", flush=True)
        if (i + 1) % 5 == 0:
            el = time.time() - t0
            print(f"[transform] {i+1}/{len(picked)}"
                  f"（剩 {(len(picked)-i-1)/max((i+1)/max(el,1), 0.001)/60:.0f} 分）",
                  flush=True)
    print("[transform] 完成", flush=True)


def _cell(path, w, h):
    try:
        img = Image.open(path).convert("RGB")
    except Exception:
        return Image.new("RGB", (w, h), (40, 10, 10))
    ratio = min(w / img.width, h / img.height)
    nw, nh = int(img.width * ratio), int(img.height * ratio)
    img = img.resize((max(1, nw), max(1, nh)), Image.LANCZOS)
    cell = Image.new("RGB", (w, h), (28, 28, 32))
    cell.paste(img, ((w - nw) // 2, (h - nh) // 2))
    return cell


def phase_pdf():
    from PIL import ImageDraw, ImageFont
    rows = []
    for fn in sorted(os.listdir(OUT_DIR)):
        if not fn.endswith(".json"):
            continue
        m = json.load(open(os.path.join(OUT_DIR, fn), encoding="utf-8"))
        if os.path.exists(os.path.join(OUT_DIR, fn[:-5] + ".jpg")):
            rows.append((fn[:-5], m))
    rows.sort(key=lambda t: -t[1]["removed"])

    PW, PH = 1240, 1754
    COL_W = (PW - 60) // 2
    ROW_H = 380
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msjh.ttc", 15)
        big = ImageFont.truetype("C:/Windows/Fonts/msjh.ttc", 44)
        mid = ImageFont.truetype("C:/Windows/Fonts/msjh.ttc", 24)
    except Exception:
        font = big = mid = None

    total_removed = sum(m["removed"] for _, m in rows)
    gains = [m["final"] - m["s0"] for _, m in rows]
    pages = []
    cover = Image.new("RGB", (PW, PH), (18, 18, 22))
    cd = ImageDraw.Draw(cover)
    cd.text((60, 200), "清場秀：雜亂現場 → 淨空美景",
            fill=(255, 220, 120), font=big)
    yy = 340
    for label, val in [
        ("入選案例", f"{len(rows)} 張"),
        ("總移除項目", f"{total_removed} 個（路人/車輛/雜物）"),
        ("平均分數變化", f"{float(np.mean(gains)):+.1f} 分"),
    ]:
        cd.text((80, yy), f"{label}：{val}", fill=(230, 230, 235), font=mid)
        yy += 44
    pages.append(cover)

    for i in range(0, len(rows), 4):
        chunk = rows[i:i + 4]
        page = Image.new("RGB", (PW, PH), (18, 18, 22))
        d = ImageDraw.Draw(page)
        y = 34
        for stem, m in chunk:
            rawp = os.path.join(RAW_DIR, stem + ".jpg")
            fixp = os.path.join(OUT_DIR, stem + ".jpg")
            page.paste(_cell(rawp, COL_W, ROW_H - 28), (30, y + 26))
            page.paste(_cell(fixp, COL_W, ROW_H - 28), (30 + COL_W, y + 26))
            d.rectangle([30, y, 30 + COL_W, y + 22], fill=(80, 30, 30))
            d.rectangle([30 + COL_W, y, 30 + COL_W * 2, y + 22],
                        fill=(20, 90, 45))
            delta = m["final"] - m["s0"]
            arrow = "↑" if delta > 0 else ("→" if delta == 0 else "↓")
            if font:
                d.text((36, y + 3), f"移除 {m['removed']} 項", fill=(255, 200, 200),
                        font=font)
                d.text((30 + COL_W + 6, y + 3),
                        f"{m['s0']}→{m['final']}分 {arrow}", fill=(220, 255, 225),
                        font=font)
                d.text((36 + 200, y + 3), m["summary"][:34], fill=(200, 200, 210),
                        font=font)
            y += ROW_H
        pages.append(page)

    out_pdf = os.path.join(WORK, "showcase_result.pdf")
    pages[0].save(out_pdf, save_all=True, append_images=pages[1:],
                  resolution=150.0, quality=82)
    print(f"[pdf] 完成: {out_pdf}（{len(pages)} 頁，"
          f"{os.path.getsize(out_pdf) / 1024 / 1024:.0f} MB）", flush=True)


if __name__ == "__main__":
    phase = sys.argv[1] if len(sys.argv) > 1 else "all"
    if phase in ("download", "all"):
        phase_download()
    if phase in ("filter", "all"):
        phase_filter()
    if phase in ("transform", "all"):
        phase_transform()
    if phase in ("pdf", "all"):
        phase_pdf()
