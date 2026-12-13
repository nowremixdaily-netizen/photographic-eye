# -*- coding: utf-8 -*-
"""大師作品轉化測試：100 張隨手拍 → 完整編輯管線 → 前後分數對比 PDF

流程（每張，完整 bot 管線）：
  雙評審評分(s0) → 場景判定 → 清場(若有) → 調正(若地平線) →
  裁切競試 → 三風格競賽 → 最終成品 + 最終評分

輸出 PDF：左原圖（隨手拍）右成品，標籤含分數變化與所用編輯。
用法：python batch_master.py [download|transform|pdf|all]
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
import undistort
import declutter as _declutter_mod
import crop as _crop_mod

BASE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(BASE, "batch_master")
RAW_DIR = os.path.join(WORK, "raw")
OUT_DIR = os.path.join(WORK, "final")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

TARGET = 100
UA = {"User-Agent": "photography-eye-master-test/1.0 (local test)"}

QUERIES = [
    "casual snapshot photograph", "family snapshot photo",
    "vacation snapshot photo", "tourist snapshot travel photo",
    "snapshot beach photo", "birthday snapshot photo",
    "quick snapshot outdoor", "smartphone snapshot photo street",
]


# ---------------------------------------------------------------- 下載
def api_json(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def _safe_stem(title):
    fn = title.split(":", 1)[-1] if title.lower().startswith("file:") else title
    fn = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", fn)
    return os.path.splitext(fn)[0][:60].strip() or "img"


def phase_download():
    have = [f for f in os.listdir(RAW_DIR) if f.endswith(".jpg")]
    count = len(have)
    print(f"[download] 已有 {count}", flush=True)
    if count >= TARGET:
        return
    seen = set(have)
    for query in QUERIES:
        if count >= TARGET:
            break
        q = urllib.parse.quote(f"filetype:bitmap {query}")
        url = ("https://commons.wikimedia.org/w/api.php?action=query"
               f"&generator=search&gsrsearch={q}&gsrlimit=80&gsrnamespace=6"
               "&prop=imageinfo&iiprop=url|size|mime&iiurlwidth=1472&format=json")
        try:
            data = api_json(url)
        except Exception:
            continue
        print(f"[download] 搜尋: {query}", flush=True)
        for p in data.get("query", {}).get("pages", {}).values():
            if count >= TARGET:
                break
            for ii in p.get("imageinfo", []):
                if ii.get("mime") != "image/jpeg":
                    continue
                w = ii.get("width", 0)
                if not (700 <= w <= 5000):  # 隨手拍尺寸帶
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
                    if count % 20 == 0:
                        print(f"  {count}/{TARGET}", flush=True)
                except Exception:
                    try:
                        if os.path.exists(dest):
                            os.remove(dest)
                    except OSError:
                        pass
        time.sleep(1)
    print(f"[download] 完成: {count}", flush=True)


# ---------------------------------------------------------------- 轉化
def _pop_total(image_bytes):
    """快速單評審分數（給競賽用，省時間）。"""
    data = scoring._ask(image_bytes, scoring.POP_PROMPT, scoring.DEFAULT_MODEL)
    if not data:
        return None
    dims = {}
    for k in ("exposure", "composition", "color", "sharpness", "appeal"):
        try:
            dims[k] = int(round(float(data.get(k, 50))))
        except (TypeError, ValueError):
            dims[k] = 50
    return round(sum(scoring.WEIGHTS[k] * min(100, max(0, dims[k]))
                     for k in dims))


def bgr_to_jpeg(bgr, q=92):
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
    return buf.tobytes() if ok else None


def transform_one(raw):
    """跑完整編輯管線，回傳 (成品bytes, 摘要, s0_total, final_total)。"""
    notes = []
    work = raw
    s0 = scoring.analyze_photo(raw)
    if s0 is None:
        return None, "評分服務異常", 0, 0
    scene = scoring.analyze_scene(raw)

    # 1) 清場
    if scene and scene["clutter_classes"] and not scene["is_about_people"]:
        try:
            bgr = _declutter_mod.cv2_rgb_to_bgr(
                np.asarray(Image.open(io.BytesIO(work)).convert("RGB")))
            cleaned, removed = _declutter_mod.declutter_full(
                bgr, scene["clutter_classes"], passes=2)
            if cleaned is not None and removed:
                labels = {}
                for f in removed:
                    labels[f["label"]] = labels.get(f["label"], 0) + 1
                notes.append("🧹" + "、".join(
                    f"{n}{lab}" for lab, n in labels.items()))
                work = bgr_to_jpeg(cleaned, 95)
        except Exception as e:
            print(f"    清場異常: {e}", flush=True)

    # 2) 調正
    if scene and scene.get("has_horizon") and not scene["is_about_people"]:
        try:
            bgr = _declutter_mod.cv2_rgb_to_bgr(
                np.asarray(Image.open(io.BytesIO(work)).convert("RGB")))
            fixed, ang = undistort.straighten(bgr)
            if fixed is not None:
                notes.append(f"🧭{ang:+.1f}°")
                work = bgr_to_jpeg(fixed, 95)
        except Exception:
            pass

    # 3) 裁切競試（快速單評審；VLM 單評雜訊約±4 → 門檻 +5）
    work_precrop = work
    try:
        bgr = _crop_mod.cv2_bgr_from_bytes(work) if hasattr(
            _crop_mod, "cv2_bgr_from_bytes") else None
        if bgr is None:
            bgr = _declutter_mod.cv2_rgb_to_bgr(
                np.asarray(Image.open(io.BytesIO(work)).convert("RGB")))
        cands = _crop_mod.crop_candidates(bgr)
        base_total = _pop_total(work)
        best_crop, best_total = None, (base_total or 0)
        for cname, cbgr in (cands or []):
            cb = bgr_to_jpeg(cbgr)
            if not cb:
                continue
            t = _pop_total(cb)
            if t and t - best_total >= 5:
                if best_crop is None or t > best_total:
                    best_crop, best_total = (cname, cb), t
        if best_crop:
            notes.append(f"📐{best_crop[0]}")
            work = best_crop[1]
    except Exception:
        pass

    # 4) 三風格競賽（快速單評審）
    fb = {"weak": s0.get("weak", []), "noise": s0.get("noise", 70)}
    base = polish.polish_image(work, feedback=fb, strength=2)
    if base is None:
        return None, "無法處理", s0["total"], s0["total"]
    style_list = ["自然"] if not s0.get("weak") else list(polish.STYLES)
    natural_total = None
    best, best_t, best_name = None, -1, ""
    for sname in style_list:
        fixed = polish.apply_style(base, sname)
        if fixed is None:
            continue
        t = _pop_total(fixed)
        if t is None:
            continue
        if sname == "自然":
            natural_total = t
        if t > best_t:
            best, best_t, best_name = fixed, t, sname
    if best is None:
        best, best_t, best_name = base, natural_total or 0, "自然"
    if best_name != "自然" and natural_total and best_t - natural_total < 3:
        best_name = "自然"
        best = polish.apply_style(base, "自然") or base
        best_t = natural_total
    notes.append(f"🎨{best_name}")

    # 5) 亮度把關
    qc, l0, l1 = polish.qc_brightness(best)
    if qc is not None:
        best = qc
        notes.append("🔆提亮")

    # 6) 最終把關：成品明顯低於原圖 → 退回安全版（原構圖+自然風，仍是修圖）
    final = scoring.analyze_photo(best)
    final_total = final["total"] if final else best_t
    if final_total < s0["total"] - 5:
        safe = polish.polish_image(work_precrop, feedback=fb, strength=2)
        if safe is not None:
            safe = polish.apply_style(safe, "自然") or safe
            safe_final = scoring.analyze_photo(safe)
            safe_total = safe_final["total"] if safe_final else -1
            if safe_total > final_total:
                best, final_total = safe, safe_total
                notes = [n for n in notes if not n.startswith("📐")] + \
                    ["↩安全版"]
                print(f"    最終把關：退回安全版（{final_total}→{safe_total}）",
                      flush=True)
    return best, "·".join(notes), s0["total"], final_total


def phase_transform():
    files = sorted(f for f in os.listdir(RAW_DIR) if f.endswith(".jpg"))
    total = len(files)
    print(f"[transform] 共 {total} 張", flush=True)
    t0 = time.time()
    for i, fn in enumerate(files):
        dst = os.path.join(OUT_DIR, fn)
        meta = os.path.join(OUT_DIR, fn[:-4] + ".json")
        if os.path.exists(dst) and os.path.exists(meta):
            continue
        try:
            raw = open(os.path.join(RAW_DIR, fn), "rb").read()
            out, summary, s0t, ftt = transform_one(raw)
            if out is None:
                out = raw
                summary = summary or "失敗"
            with open(dst, "wb") as f:
                f.write(out)
            with open(meta, "w", encoding="utf-8") as f:
                json.dump({"summary": summary, "s0": s0t, "final": ftt},
                          f, ensure_ascii=False)
        except Exception as e:
            print(f"  失敗 {fn}: {e}", flush=True)
            try:
                with open(dst, "wb") as f:
                    f.write(raw)
                with open(meta, "w", encoding="utf-8") as f:
                    json.dump({"summary": "失敗", "s0": 0, "final": 0}, f)
            except Exception:
                pass
        if (i + 1) % 5 == 0:
            el = time.time() - t0
            print(f"[transform] {i+1}/{total}（{(i+1)/max(el,1):.2f}張/秒，"
                  f"剩 {(total-i-1)/max((i+1)/max(el,1), 0.001)/60:.0f} 分）",
                  flush=True)
    print("[transform] 完成", flush=True)


# ---------------------------------------------------------------- PDF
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
    files = sorted(f for f in os.listdir(RAW_DIR) if f.endswith(".jpg"))
    PW, PH = 1240, 1754
    COL_W = (PW - 60) // 2
    ROW_H = 380
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msjh.ttc", 15)
        hfont = ImageFont.truetype("C:/Windows/Fonts/msjh.ttc", 30)
        big = ImageFont.truetype("C:/Windows/Fonts/msjh.ttc", 44)
        mid = ImageFont.truetype("C:/Windows/Fonts/msjh.ttc", 24)
    except Exception:
        font = hfont = big = mid = None

    # 統計
    gains, rows = [], []
    for fn in files:
        try:
            m = json.load(open(os.path.join(OUT_DIR, fn[:-4] + ".json"),
                               encoding="utf-8"))
            gains.append(m["final"] - m["s0"])
            rows.append((fn, m))
        except Exception:
            rows.append((fn, {"summary": "無資料", "s0": 0, "final": 0}))

    pages = []
    cover = Image.new("RGB", (PW, PH), (18, 18, 22))
    cd = ImageDraw.Draw(cover)
    cd.text((60, 200), "隨手拍 → 大師作品", fill=(255, 220, 120), font=big)
    yy = 340
    avg = float(np.mean(gains)) if gains else 0
    pos = sum(1 for g in gains if g > 0)
    cd.text((80, yy), f"共 {len(files)} 張", fill=(230, 230, 235), font=mid)
    cd.text((80, yy + 44), f"平均分數變化：{avg:+.1f} 分", fill=(230, 230, 235),
            font=mid)
    cd.text((80, yy + 88), f"提升比例：{pos}/{len(gains)}",
            fill=(230, 230, 235), font=mid)
    pages.append(cover)

    for i in range(0, len(rows), 4):
        chunk = rows[i:i + 4]
        page = Image.new("RGB", (PW, PH), (18, 18, 22))
        d = ImageDraw.Draw(page)
        y = 34
        for fn, m in chunk:
            rawp = os.path.join(RAW_DIR, fn)
            fixp = os.path.join(OUT_DIR, fn)
            left = _cell(rawp, COL_W, ROW_H - 28)
            right = _cell(fixp, COL_W, ROW_H - 28)
            page.paste(left, (30, y + 26))
            page.paste(right, (30 + COL_W, y + 26))
            d.rectangle([30, y, 30 + COL_W, y + 22], fill=(80, 30, 30))
            d.rectangle([30 + COL_W, y, 30 + COL_W * 2, y + 22],
                        fill=(20, 90, 45))
            delta = m["final"] - m["s0"]
            arrow = "↑" if delta > 0 else ("→" if delta == 0 else "↓")
            if font:
                d.text((36, y + 3), f"原圖 {m['s0']}分", fill=(255, 255, 255), font=font)
                d.text((30 + COL_W + 6, y + 3),
                       f"成品 {m['final']}分 {arrow}", fill=(220, 255, 225), font=font)
                d.text((30 + COL_W - 210, y + 3), m["summary"][:26],
                       fill=(200, 200, 210), font=font)
            y += ROW_H
        pages.append(page)

    out_pdf = os.path.join(WORK, "master_result.pdf")
    pages[0].save(out_pdf, save_all=True, append_images=pages[1:],
                  resolution=150.0, quality=82)
    size_mb = os.path.getsize(out_pdf) / 1024 / 1024
    print(f"[pdf] 完成: {out_pdf}（{len(pages)} 頁，{size_mb:.0f} MB）",
          flush=True)
    print(f"[pdf] 平均分數變化 {avg:+.1f}，提升 {pos}/{len(gains)}", flush=True)


if __name__ == "__main__":
    phase = sys.argv[1] if len(sys.argv) > 1 else "all"
    if phase in ("download", "all"):
        phase_download()
    if phase in ("transform", "all"):
        phase_transform()
    if phase in ("pdf", "all"):
        phase_pdf()
