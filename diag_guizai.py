# -*- coding: utf-8 -*-
"""鬼仔巷原圖 — 5 步診斷（偵測→遮罩→修復→差異檢查→柔和調色）

用法:
    python diag_guizai.py [--engine sdxl|lama|auto]

輸出（後台 /admin/recent 與 /files/{name} 可看）:
    out/line_diagguizai_orig.jpg    原圖
    out/line_diagguizai_mask.png    遮罩
    out/line_diagguizai_fixed.jpg   成品
"""
import argparse
import io
import shutil
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, ".")

import cv2
import numpy as np
from PIL import Image

import declutter

ORIG = "out/line_644642539449614609_orig.jpg"
OUT_ORIG = "out/line_diagguizai_orig.jpg"
OUT_MASK = "out/line_diagguizai_mask.png"
OUT_FIXED = "out/line_diagguizai_fixed.jpg"

TYPES = ["person", "backpack", "handbag", "suitcase",
         "bicycle", "car", "motorcycle", "bus", "truck"]


def gentle_sunny_grade(bgr: np.ndarray) -> np.ndarray:
    """柔和陽光感調色 v2（2026-12-12 三項修正）。

    1) 陰影抬升：gamma 0.88、黑位 floor=8 不壓到 0 → 入口內部保留細節
    2) 高光保護：曝光只 +2%（紅燈籠不溢色、黃牆不螢光）
    3) 色彩收斂：vibrance +6%（原 +12% 降一半）、暖 WB 只 ±1%、無 S 曲線、無 CLAHE
    """
    out = bgr.astype(np.float32)
    # 溫暖白平衡（輕）
    out[:, :, 2] *= 1.01   # R 略升
    out[:, :, 0] *= 0.99   # B 略降
    # 輕曝光（保護高光）
    out = out * 1.02
    out = np.clip(out, 0, 255).astype(np.uint8)
    # gamma 0.88 + 黑位 floor：lut(x) = 8 + 247 * (x/255)^0.88
    lut = (8 + 247.0 * (np.linspace(0, 1, 256) ** 0.88)).astype(np.uint8)
    out = cv2.LUT(out, lut)
    # 輕 vibrance（低飽和像素補一點，已飽和的紅燈籠不再推）
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    s = hsv[:, :, 1]
    hsv[:, :, 1] = np.clip(s * (1.0 + 0.06 * (1.0 - s / 255.0)), 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return out


def road_dark_blob_check(final_bgr: np.ndarray, mask: np.ndarray) -> list[str]:
    """驗證：每個修補連通域與其周圍環的亮度差（暗斑/暗角殘留檢查）。"""
    h, w = final_bgr.shape[:2]
    lab = cv2.cvtColor(final_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8))
    all_mask = (mask > 0).astype(np.uint8)
    lines = []
    for i in range(1, n):
        area = float(stats[i, cv2.CC_STAT_AREA])
        if area < (h * w) * 0.002:
            continue
        comp = (labels == i).astype(np.uint8)
        ring_w = max(12, int(np.sqrt(area) * 0.6))
        ring = cv2.dilate(comp, np.ones((ring_w, ring_w), np.uint8))
        ring = (ring > 0) & (all_mask == 0)
        if ring.sum() < 50:
            continue
        L_c = float(lab[:, :, 0][comp > 0].mean())
        L_r = float(lab[:, :, 0][ring].mean())
        dev = (L_r - L_c) / max(L_r, 1.0) * 100.0
        flag = "⚠ 殘留暗區" if dev > 10.0 else "✓"
        lines.append(f"修補域#{i}（{area/ (h*w)*100:.1f}% 畫面）"
                     f"內 L={L_c:.0f} 環 L={L_r:.0f} 差 {dev:+.1f}% {flag}")
    return lines


def doorway_detail_check(final_bgr: np.ndarray) -> str:
    """驗證：入口（鐵門內部）暗部細節。"""
    # 入口位置：門口人群後方的鐵門區（依此圖取樣）
    crop = final_bgr[700:1300, 470:870]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)
    dark_sel = L[L < 60]
    mean_dark = float(dark_sel.mean()) if dark_sel.size else -1.0
    std_dark = float(dark_sel.std()) if dark_sel.size else -1.0
    ok = mean_dark > 10 and std_dark > 6
    return (f"入口暗部：平均 L={mean_dark:.1f}、標準差={std_dark:.1f} "
            f"{'✓ 有細節（黑位沒壓死）' if ok else '⚠ 仍太黑/無細節'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="auto", choices=["auto", "sdxl", "lama"])
    args = ap.parse_args()

    raw = open(ORIG, "rb").read()
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    bgr = declutter.cv2_rgb_to_bgr(np.asarray(img))
    H, W = bgr.shape[:2]
    print(f"原圖: {W}x{H}")

    # ---------- Step 1 偵測 ----------
    print("\n===== Step 1 偵測（yolo11l-seg, conf=0.25, imgsz=1280, 全圖+2x2分片）=====")
    t0 = time.time()
    found = declutter.find_clutter(bgr, TYPES)
    print(f"偵測耗時 {time.time()-t0:.1f}s，共 {len(found)} 項：")
    counts = {}
    for f in found:
        counts[f["label"]] = counts.get(f["label"], 0) + 1
        print(f"  - {f['label']} conf={f['conf']:.3f} box={[round(v) for v in f['box']]} "
              f"mask={'有' if f.get('mask') is not None else '無'}")
    print("類別數量:", counts)
    if not found:
        print("!! Step 1 失敗：偵測不到任何目標 — 停在這裡，不往下走")
        sys.exit(1)

    # ---------- Step 2 遮罩 ----------
    print("\n===== Step 2 遮罩（seg合併 → 膨脹圖寬1.5% → 人物腳下+15%bbox）=====")
    filtered = declutter._filter_removable(found, bgr.shape)
    print(f"安全過濾後保留 {len(filtered)} 項（過大/過小剔除 {len(found)-len(filtered)} 項）")
    # 這張是「路人干擾」場景：人全清（aggressive 模式上限 12）
    persons = [f for f in filtered if f.get("cls") == 0]
    others = [f for f in filtered if f.get("cls") != 0]
    persons = sorted(persons, key=lambda f: (f["box"][2]-f["box"][0]) * (f["box"][3]-f["box"][1]))[:declutter.MAX_PERSON_REMOVE_DISTRACTING]
    targets = others + persons
    print(f"納入移除: {len(targets)} 項（person {len(persons)} / 其他 {len(others)}）")
    if not targets:
        print("!! Step 2 失敗：安全過濾後沒有可移除目標")
        sys.exit(1)

    mask = declutter.build_mask(bgr, targets)
    ratio = float((mask > 0).sum()) / float(mask.size)
    cv2.imwrite(OUT_MASK, mask)
    print(f"遮罩佔畫面: {ratio*100:.2f}%  （正常 1%-40%；0% 或接近 100% 都是錯的）")
    print(f"已存 {OUT_MASK}")
    if ratio < 0.01 or ratio > 0.40:
        print(f"!! Step 2 失敗：遮罩比例 {ratio*100:.2f}% 異常")
        sys.exit(1)

    # ---------- Step 3 修復 ----------
    engine = args.engine
    if engine == "auto":
        engine = "sdxl" if declutter._get_sdxl_pipe() is not None else "lama"
    print(f"\n===== Step 3 修復（{engine}：裁切+10% context、長邊1024、strength=0.95、guidance=7、30步、路面prompt）=====")
    t0 = time.time()
    out = declutter._inpaint_region(bgr, mask, backend=engine)
    if out is None and engine == "sdxl":
        print("SDXL 失敗 → 自動退回 LaMa")
        engine = "lama"
        out = declutter._inpaint_region(bgr, mask, backend="lama")
    print(f"修復耗時 {time.time()-t0:.1f}s，引擎={engine}")
    if out is None:
        print("!! Step 3 失敗：修復引擎沒有產出")
        sys.exit(1)

    # ---------- Step 4 差異檢查 ----------
    print("\n===== Step 4 差異檢查（遮罩內像素差必須明顯 > 0）=====")
    diff = declutter._diff_in_mask(bgr, out, mask)
    d = np.abs(out.astype(np.float32) - bgr.astype(np.float32)).mean(axis=2)
    sel = d[mask > 0]
    print(f"遮罩內平均像素差: {diff:.2f}（0-255）")
    print(f"遮罩內顯著改變(>15)比例: {(sel>15).mean()*100:.1f}%")
    if diff < declutter.DIFF_GUARD_MIN:
        print(f"!! Step 4 失敗：差異 {diff:.2f} 幾乎沒變 — 修復沒執行或貼回失敗，不把原圖當成品")
        sys.exit(1)

    # ---------- Step 5 柔和調色 ----------
    print("\n===== Step 5 柔和調色（gamma0.88+黑位floor / vibrance減半 / 無S曲線CLAHE）=====")
    graded = gentle_sunny_grade(out)

    # ---------- Step 6 驗證 ----------
    print("\n===== Step 6 驗證（路面暗斑/暗角 + 入口暗部細節）=====")
    for line in road_dark_blob_check(graded, mask):
        print("  " + line)
    print("  " + doorway_detail_check(graded))

    # 存檔
    shutil.copyfile(ORIG, OUT_ORIG)
    ok, buf = cv2.imencode(".jpg", graded, [cv2.IMWRITE_JPEG_QUALITY, 95])
    open(OUT_FIXED, "wb").write(buf.tobytes())
    print(f"已存 {OUT_ORIG}")
    print(f"已存 {OUT_FIXED}")
    print("\n===== 全部步驟完成 =====")


if __name__ == "__main__":
    main()
