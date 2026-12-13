# -*- coding: utf-8 -*-
"""災情搶救測試：把好照打壞成 4 種災情 → 完整搶救管線 → 三欄對比 PDF

災情類型（每種 40 張，輪流取自 4 類基底）：
  dark   欠曝+噪點（曝光全額搶救）
  overexp 過曝洗白（壓回正常）
  shake  手震模糊+噪點（觸發 Real-ESRGAN 超解析）
  noisy  重噪點+JPEG 壓縮劣化（觸發超解析）

PDF 每列三欄：損壞 | 修復 | 原始淨版（參考）
用法：python batch_bad.py [damage|rescue|pdf|all]
"""
import io
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
import cv2
import numpy as np
from PIL import Image

import polish

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE, "batch_test", "raw")
DAMAGED = os.path.join(BASE, "batch_bad", "damaged")
RESCUED = os.path.join(BASE, "batch_bad", "rescued")
os.makedirs(DAMAGED, exist_ok=True)
os.makedirs(RESCUED, exist_ok=True)

N_PER_TYPE = 40
TYPES = ["dark", "overexp", "shake", "noisy"]
CATS = ["風景", "人物", "動物", "城市"]


# ---------------------------------------------------------------- 損壞配方
def _motion_kernel(length=25, angle_deg=18):
    k = np.zeros((length, length), np.float32)
    c = length // 2
    ang = np.deg2rad(angle_deg)
    xs = np.arange(length) - c
    for i in xs:
        y = int(round(c + i * np.sin(ang)))
        x = int(round(c + i * np.cos(ang)))
        if 0 <= y < length and 0 <= x < length:
            k[y, x] = 1.0
    return k / max(k.sum(), 1e-9)


def damage(kind, bgr):
    rng = np.random.default_rng(kind.__hash__() % 2**31)
    f = bgr.astype(np.float32)
    if kind == "dark":  # 欠曝 + 輕噪
        out = f * 0.38
        out += rng.normal(0, 6, f.shape)
    elif kind == "overexp":  # 過曝洗白 + 輕微去飽
        out = np.clip(f * 1.75 + 12, 0, 255)
        hsv = cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_BGR2HSV)
        hsv[:, :, 1] = (hsv[:, :, 1] * 0.8).astype(np.uint8)
        out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).astype(np.float32)
    elif kind == "shake":  # 手震動態模糊 + 噪點
        out = cv2.filter2D(f, -1, _motion_kernel(25, 18))
        out += rng.normal(0, 5, f.shape)
    elif kind == "noisy":  # 重噪 + JPEG 劣化 + 解析度破壞
        out = f + rng.normal(0, 22, f.shape)
        ok, buf = cv2.imencode(".jpg", np.clip(out, 0, 255).astype(np.uint8),
                              [cv2.IMWRITE_JPEG_QUALITY, 28])
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR).astype(np.float32)
        h, w = out.shape[:2]
        small = cv2.resize(out, (int(w * 0.6), int(h * 0.6)),
                          interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        out = f
    return np.clip(out, 0, 255).astype(np.uint8)


# 各災情 → 評分回饋（走對應的搶救路徑）
# shake 不降噪（noise 75）：降噪會把 SR 的軟輸出再抹一層（實測 LapVar 反而更低）
# dark 預降噪（noise 38）：提亮會放大殘餘噪聲
FEEDBACK = {
    "dark": {"weak": ["exposure"], "noise": 38},
    "overexp": {"weak": ["exposure"], "noise": 90},
    "shake": {"weak": ["sharpness"], "noise": 75},
    "noisy": {"weak": ["sharpness", "exposure"], "noise": 30},
}
# 這些災情觸發 Real-ESRGAN
SR_KINDS = {"shake", "noisy"}


def phase_damage():
    files = sorted(f for f in os.listdir(SRC) if f.endswith(".jpg"))
    by_cat = {c: [f for f in files if f.startswith(c + "_")] for c in CATS}
    for t_i, kind in enumerate(TYPES):
        made = [f for f in os.listdir(DAMAGED) if f.startswith(kind + "_")]
        if len(made) >= N_PER_TYPE:
            print(f"[damage] {kind}: 已有 {len(made)}")
            continue
        count = 0
        for c_i in range(N_PER_TYPE // len(CATS)):
            for c in CATS:
                base_fn = by_cat[c][(t_i * 7 + c_i * 3) % len(by_cat[c])]
                raw = open(os.path.join(SRC, base_fn), "rb").read()
                bgr = cv2.imdecode(np.frombuffer(raw, np.uint8),
                                   cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                d = damage(kind, bgr)
                stem = os.path.splitext(base_fn)[0][:50]
                # 記住基底對照
                with open(os.path.join(DAMAGED, f"{kind}_{count:03d}_{stem}.base"),
                          "w", encoding="utf-8") as f:
                    f.write(base_fn)
                ok, buf = cv2.imencode(".jpg", d, [cv2.IMWRITE_JPEG_QUALITY, 88])
                with open(os.path.join(
                        DAMAGED, f"{kind}_{count:03d}_{stem}.jpg"), "wb") as f:
                    f.write(buf.tobytes())
                count += 1
        print(f"[damage] {kind} 完成: {count}", flush=True)


def phase_rescue():
    files = sorted(f for f in os.listdir(DAMAGED) if f.endswith(".jpg"))
    print(f"[rescue] 共 {len(files)} 張", flush=True)
    t0 = time.time()
    for i, fn in enumerate(files):
        dst = os.path.join(RESCUED, fn)
        if os.path.exists(dst):
            continue
        kind = fn.split("_", 1)[0]
        data = open(os.path.join(DAMAGED, fn), "rb").read()
        try:
            if kind in SR_KINDS:
                sr = polish.sr_restore(data)
                if sr:
                    data = sr
            fixed = polish.polish_image(data, feedback=FEEDBACK.get(kind),
                                        strength=2)
            if fixed is None:
                fixed = data
        except Exception as e:
            print(f"  失敗 {fn}: {e}", flush=True)
            fixed = data
        with open(dst, "wb") as f:
            f.write(fixed)
        if (i + 1) % 10 == 0:
            el = time.time() - t0
            print(f"[rescue] {i+1}/{len(files)}（{(i+1)/max(el,1):.1f}張/秒，"
                  f"剩 {(len(files)-i-1)/max((i+1)/max(el,1), 0.01)/60:.0f} 分）",
                  flush=True)
    print(f"[rescue] 完成", flush=True)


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


TYPE_NAMES = {"dark": "欠曝暗照", "overexp": "過曝洗白",
              "shake": "手震模糊", "noisy": "重噪劣化"}


def phase_pdf():
    from PIL import ImageDraw, ImageFont
    PW, PH = 1240, 1754
    COL_W = (PW - 80) // 3
    ROW_H = 360
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msjh.ttc", 15)
        hfont = ImageFont.truetype("C:/Windows/Fonts/msjh.ttc", 30)
    except Exception:
        font = hfont = None

    pages = []

    def new_page():
        return Image.new("RGB", (PW, PH), (18, 18, 22))

    def section_header(page, text, y):
        d = ImageDraw.Draw(page)
        d.rectangle([30, y, PW - 30, y + 34], fill=(50, 40, 15))
        d.text((40, y + 4), text, fill=(255, 220, 120), font=hfont)
        return y + 44

    # 封面
    cover = new_page()
    cd = ImageDraw.Draw(cover)
    try:
        big = ImageFont.truetype("C:/Windows/Fonts/msjh.ttc", 44)
        mid = ImageFont.truetype("C:/Windows/Fonts/msjh.ttc", 24)
    except Exception:
        big = mid = None
    cd.text((60, 200), "攝影眼 災情搶救測試", fill=(255, 220, 120), font=big)
    yy = 340
    for t in TYPES:
        n = len([f for f in os.listdir(DAMAGED)
                 if f.startswith(t + "_") and f.endswith(".jpg")])
        cd.text((80, yy), f"{TYPE_NAMES[t]}：{n} 張", fill=(230, 230, 235),
                font=mid)
        yy += 44
    cd.text((80, yy + 30), "三欄：損壞原圖 → 搶救修圖 → 原始淨版（對照）",
            fill=(180, 180, 190), font=mid)
    pages.append(cover)

    for t in TYPES:
        fns = sorted(f for f in os.listdir(DAMAGED)
                     if f.startswith(t + "_") and f.endswith(".jpg"))
        page = new_page()
        y = section_header(page, f"【{TYPE_NAMES[t]}】共 {len(fns)} 張", 30)
        for fn in fns:
            stem = fn[:-4]
            base_fn = open(os.path.join(DAMAGED, stem + ".base"),
                           encoding="utf-8").read().strip()
            if y + ROW_H > PH:
                pages.append(page)
                page = new_page()
                y = section_header(page, f"【{TYPE_NAMES[t]}】（續）", 30)
            d = ImageDraw.Draw(page)
            cells = [
                (os.path.join(DAMAGED, fn), "❌ 損壞", (90, 30, 30)),
                (os.path.join(RESCUED, fn), "✨ 搶救", (20, 90, 45)),
                (os.path.join(SRC, base_fn), "淨版對照", (40, 40, 90)),
            ]
            for ci, (path, label, col) in enumerate(cells):
                x = 30 + ci * (COL_W + 10)
                d.rectangle([x, y, x + COL_W, y + 20], fill=col)
                if font:
                    d.text((x + 6, y + 2), label, fill=(255, 255, 255), font=font)
                page.paste(_cell(path, COL_W, ROW_H - 26), (x, y + 24))
            y += ROW_H
        pages.append(page)

    out_pdf = os.path.join(BASE, "batch_bad", "rescue_result.pdf")
    pages[0].save(out_pdf, save_all=True, append_images=pages[1:],
                  resolution=150.0, quality=82)
    size_mb = os.path.getsize(out_pdf) / 1024 / 1024
    print(f"[pdf] 完成: {out_pdf}（{len(pages)} 頁，{size_mb:.0f} MB）",
          flush=True)


if __name__ == "__main__":
    phase = sys.argv[1] if len(sys.argv) > 1 else "all"
    if phase in ("damage", "all"):
        phase_damage()
    if phase in ("rescue", "all"):
        phase_rescue()
    if phase in ("pdf", "all"):
        phase_pdf()
