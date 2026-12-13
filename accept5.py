# -*- coding: utf-8 -*-
"""五案例驗收 runner（2026-12-12 v4）。

走與 bot 正式路徑完全相同的呼叫序列：
  scene → 群眾保險 → declutter_full(3-pass, aggressive) → VLM 殘留補刀 → polish
逐張回報：偵測人數、遮罩佔比、修復差異、是否執行、失敗原因。
成品/原圖/有效遮罩存 out/line_<tag>_{orig,mask,fixed} → 後台可看。

用法:
    python accept5.py <tag>   # 跑單一案例
    python accept5.py --all   # 依序跑全部
"""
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
import polish
import scoring

CASES = [
    ("diagguizai2", "out/line_644642539449614609_orig.jpg"),   # 鬼仔巷（雨傘）
    ("diagjonker", "out/line_644653244269724074_orig.jpg"),    # 雞場街
    ("diagairport", "out/line_644653780620542531_orig.jpg"),   # 新千歲機場
    ("diagrokkatei", "out/line_644656426941153608_orig.jpg"),  # 六花亭
    ("diagsando", "out/line_644656427763237052_orig.jpg"),    # 參道
]

TYPES = list(declutter.ALLOW_KEYS)


def run_case(tag: str, orig_path: str) -> dict:
    print(f"\n{'='*66}\n案例 {tag}  {orig_path}\n{'='*66}")
    t_all = time.time()
    report = {"tag": tag, "executed": False, "reason": "", "removed": []}

    raw = open(orig_path, "rb").read()
    bgr = declutter.cv2_rgb_to_bgr(np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")))
    H, W = bgr.shape[:2]

    # 1) 場景（與 bot 相同：只看 is_about_people）
    scene = scoring.analyze_scene(raw, model="qwen2.5vl:7b")
    is_about_people = bool((scene or {}).get("is_about_people", True))
    print(f"[1] 場景: subject={(scene or {}).get('main_subject')} "
          f"is_about_people={is_about_people}")
    if is_about_people:
        report["reason"] = "人像主體（保護不動）"
        print("[1] → 人像主體，依規則不動人")
        return report

    # 2) 群眾保險（與 bot v4 相同邏輯）
    probe = declutter.find_clutter(bgr, ["person"])
    frame_area = H * W
    n_person = len([f for f in probe if f.get("cls") == 0])
    big_persons = sum(1 for f in probe
                     if (f["box"][2]-f["box"][0])*(f["box"][3]-f["box"][1]) > frame_area*0.12)
    person_cov = sum((f["box"][2]-f["box"][0])*(f["box"][3]-f["box"][1])
                     for f in probe) / frame_area
    print(f"[2] 群眾保險: 偵測 {n_person} 人（巨大 {big_persons}、覆蓋 {person_cov*100:.0f}%）")
    aggressive = not (big_persons >= 3 or person_cov > 0.55)
    if not aggressive:
        types = [t for t in TYPES if t != "person"]
        print("[2] → 團體合照特徵，保守模式（不動人）")
    else:
        types = TYPES
        print("[2] → 積極模式（全類清除）")

    # 3) 分區多次 inpainting（declutter_full 3-pass）
    t0 = time.time()
    cleaned, removed = declutter.declutter_full(
        bgr, types, passes=4, aggressive_people=aggressive)
    if cleaned is None:
        report["reason"] = declutter.last_error or "未知"
        print(f"[3] ✗ 修復未執行：{report['reason']}")
        return report
    labels = {}
    for f in removed:
        labels[f["label"]] = labels.get(f["label"], 0) + 1
    print(f"[3] ✓ 移除: {'·'.join(f'{n}{l}' for l, n in labels.items())}"
          f"（{time.time()-t0:.0f}s）")
    report["executed"] = True
    report["removed"] = labels

    # 4) VLM 殘留補刀（與 bot v5 相同：四象限掃描 + 白名單 + 面積上限）
    buf = io.BytesIO()
    Image.fromarray(declutter.cv2_bgr_to_rgb(cleaned)).save(buf, "JPEG", quality=95)
    work = buf.getvalue()
    residue = scoring.verify_objects_quadrants(work, model="qwen2.5vl:7b")
    if residue is None or not residue.get("items"):
        residue = scoring.verify_objects(work, model="qwen2.5vl:7b")
    print(f"[4] 殘留複查(四象限VLM): {residue}")
    RES_OK = ("人", "傘", "車", "行李", "背包", "推車", "垃圾桶", "錐",
              "摩托", "單車", "腳踏")
    RES_NO = ("圍籬", "電箱", "欄杆", "警示", "招牌", "建築", "門", "牆")
    if residue and residue.get("items"):
        for item in residue["items"][:3]:
            bbox = item.get("bbox_pct")
            desc = item.get("desc", "")
            if not bbox:
                continue
            if any(k in desc for k in RES_NO) or not any(k in desc for k in RES_OK):
                print(f"[4] 殘留跳過（白名單外/建築誤報）: {desc}")
                continue
            if (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) > 800:
                print(f"[4] 殘留跳過（框過大）: {desc} bbox={bbox}")
                continue
            patched, _box = declutter.remove_object_at(cleaned, bbox)
            if patched is not None:
                cleaned = patched
                labels["殘留"] = labels.get("殘留", 0) + 1
                print(f"[4] 殘留移除: {desc} bbox={bbox}")
                buf = io.BytesIO()
                Image.fromarray(declutter.cv2_bgr_to_rgb(cleaned)).save(
                    buf, "JPEG", quality=95)
                work = buf.getvalue()

    # 5) 調色（bot 同款 polish 基底）
    polished = polish.polish_image(work, strength=2)
    if polished is None:
        polished = work

    # 6) 存檔（後台可看）——存「真實修補遮罩」聯集（非調色差異圖！）
    shutil.copyfile(orig_path, f"out/line_{tag}_orig.jpg")
    Hh, Ww = bgr.shape[:2]
    real_mask = np.zeros((Hh, Ww), np.uint8)
    for m in declutter.last_masks:
        if m is not None and m.shape[:2] == (Hh, Ww):
            real_mask = np.maximum(real_mask, m)
    cv2.imwrite(f"out/line_{tag}_mask.png", real_mask)
    open(f"out/line_{tag}_fixed.jpg", "wb").write(polished)
    final_bgr = declutter.cv2_rgb_to_bgr(
        np.asarray(Image.open(io.BytesIO(polished)).convert("RGB")))
    real_pct = (real_mask > 0).mean() * 100
    max_batch = max(((m > 0).mean() * 100 for m in declutter.last_masks
                     if m is not None), default=0.0)
    print(f"[5] 真實修補遮罩聯集佔畫面 {real_pct:.1f}%（單次最大 {max_batch:.1f}%）")
    print(f"[6] 已存 out/line_{tag}_orig/_mask/_fixed（{time.time()-t_all:.0f}s）")
    report["labels_final"] = labels
    report["mask_pct"] = real_pct
    report["max_batch_pct"] = max_batch
    return report


def main():
    args = sys.argv[1:]
    if args and args[0] == "--all":
        targets = CASES
    else:
        tag = args[0] if args else CASES[0][0]
        targets = [c for c in CASES if c[0] == tag]
    results = []
    for tag, path in targets:
        try:
            results.append(run_case(tag, path))
        except Exception as e:
            import traceback
            print(f"!! 案例 {tag} 例外: {e}\n{traceback.format_exc()}")
            results.append({"tag": tag, "executed": False, "reason": f"例外 {e}"})
    print(f"\n{'='*66}\n驗收摘要\n{'='*66}")
    for r in results:
        status = "✓ 執行" if r["executed"] else f"✗ {r.get('reason','未執行')}"
        rem = "·".join(f"{n}{l}" for l, n in (r.get("labels_final") or r.get("removed") or {}).items())
        mp = f" 遮罩 {r.get('mask_pct', 0):.1f}%（單次最大 {r.get('max_batch_pct', 0):.1f}%）" \
            if r.get("mask_pct") is not None else ""
        print(f"  {r['tag']:14s} {status}  移除: {rem}{mp}")


if __name__ == "__main__":
    main()
