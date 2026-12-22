# -*- coding: utf-8 -*-
"""攝影眼 LINE Bot — 主程式

流程（見 FLOW.md）：
  用戶傳照片 → 下載 → qwen2.5vl 評分(0-100) → 無條件修圖 →
  評分修圖版（分數沒變高就加強修圖）→ 回傳 前/後分數 + 修圖後照片

還原筆記：本專案 2026-12-04 因清理腳本誤刪，於 2026-12-09 依 shell 紀錄重建。
"""
from __future__ import annotations

import hashlib
import hmac
import base64
import io
import json
import os
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import requests
from fastapi import BackgroundTasks, FastAPI, Request
from fastapi.responses import JSONResponse, Response
from PIL import Image, ImageFile, ImageOps

import polish
import scoring

# 照片不分格式：Pillow 原生支援 JPEG/PNG/WebP/BMP/GIF/TIFF 等，HEIC/HEIF/AVIF 靠 pillow-heif 補上。
# 裁切/截斷的檔案盡量搶救（LOAD_TRUNCATED_IMAGES），讀不到才回錯誤。
try:
    import pillow_heif

    for _reg_name in ("register_heif_opener", "register_avif_opener"):
        _reg = getattr(pillow_heif, _reg_name, None)
        if _reg is not None:
            try:
                _reg()
            except Exception:
                pass
except Exception:
    pass
ImageFile.LOAD_TRUNCATED_IMAGES = True

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "out"
OUT_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# stdout/stderr 強制 UTF-8（Windows 重新導向時預設 cp950，emoji 會炸掉整個流程）
# ---------------------------------------------------------------------------
import sys as _sys

for _stream in (_sys.stdout, _sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ---------------------------------------------------------------------------
# .env 載入（不依賴 python-dotenv）
# ---------------------------------------------------------------------------
def load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


load_env(BASE_DIR / ".env")

CHANNEL_SECRET = os.environ.get("LINE_CHANNEL_SECRET", "").strip()
CHANNEL_ACCESS_TOKEN = os.environ.get("LINE_CHANNEL_ACCESS_TOKEN", "").strip()
PUBLIC_BASE = os.environ.get("PUBLIC_BASE", "").rstrip("/")
MODEL = os.environ.get("OLLAMA_MODEL", scoring.DEFAULT_MODEL)
PORT = int(os.environ.get("PORT", "8000"))
_seen_base_url = ""
ADMIN_KEY = os.environ.get("ADMIN_KEY", "").strip()

if not CHANNEL_SECRET or not CHANNEL_ACCESS_TOKEN:
    print("[攝影眼] 警告：.env 缺少 LINE_CHANNEL_SECRET / LINE_CHANNEL_ACCESS_TOKEN，"
          "請到 LINE Developers Console 複製後填入 .env")


def public_base_url() -> str:
    """對外網址：優先 live ngrok（避免 .env 舊網址卡住），其次 env PUBLIC_BASE，再 fallback。"""
    # 1) live ngrok local API
    try:
        r = requests.get("http://127.0.0.1:4040/api/tunnels", timeout=2)
        tunnels = (r.json() or {}).get("tunnels", [])
        for t in tunnels:
            url = (t.get("public_url") or "").rstrip("/")
            if url.startswith("https://"):
                return url
    except Exception:
        pass
    # 2) webhook Host 自動偵測
    if _seen_base_url:
        return _seen_base_url
    # 3) env（非空才用）
    if PUBLIC_BASE:
        return PUBLIC_BASE
    return "" 

LINE_API = "https://api.line.me/v2/bot"
LINE_DATA_API = "https://api-data.line.me/v2/bot"  # 內容下載專用網域

# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
_seen: dict[str, float] = {}          # message_id → time，防止 LINE 重送造成重複回覆
_seen_lock = threading.Lock()
_ollama_lock = threading.Lock()      # 序列化視覺模型推論，避免 VRAM 爆炸


def mark_seen(msg_id: str) -> bool:
    """回 True = 第一次看到；False = 重复訊息，應略過。"""
    now = time.time()
    with _seen_lock:
        # 順手清掉 10 分鐘以上的舊紀錄
        if len(_seen) > 500:
            for k in [k for k, t in _seen.items() if now - t > 600]:
                _seen.pop(k, None)
        if msg_id in _seen and now - _seen[msg_id] < 600:
            return False
        _seen[msg_id] = now
        return True


FEEDBACK_FILE = BASE_DIR / "feedback.jsonl"


PROC_LOG = BASE_DIR / "proc.log"


def _log(msg: str) -> None:
    """永不拋例外的日誌：同步寫 UTF-8 檔案（診斷用）+ stdout。

    檔案 log 是唯一可靠的現場證據（PowerShell 管線會吃掉 stdout）。
    """
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    try:
        # 8MB 上限保護：超過就從頭重寫
        try:
            if PROC_LOG.exists() and PROC_LOG.stat().st_size > 8 * 1024 * 1024:
                PROC_LOG.write_text("", encoding="utf-8")
        except Exception:
            pass
        with open(PROC_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass
    try:
        print(line, flush=True)
    except UnicodeEncodeError:
        try:
            print(line.encode("ascii", "replace").decode(), flush=True)
        except Exception:
            pass


def line_headers() -> dict:
    return {
        "Authorization": f"Bearer {CHANNEL_ACCESS_TOKEN}",
        "Content-Type": "application/json",
    }


def reply_text(reply_token: str, text: str) -> bool:
    try:
        r = requests.post(
            f"{LINE_API}/message/reply",
            headers=line_headers(),
            json={"replyToken": reply_token,
                  "messages": [{"type": "text", "text": text}]},
            timeout=15,
        )
        if r.status_code != 200:
            _log(f"reply 失敗 HTTP {r.status_code}: {r.text[:200]}")
        return r.status_code == 200
    except requests.RequestException as e:
        _log(f"reply 例外: {e}")
        return False


def push_text(user_id: str, text: str) -> bool:
    try:
        r = requests.post(
            f"{LINE_API}/message/push",
            headers=line_headers(),
            json={"to": user_id, "messages": [{"type": "text", "text": text}]},
            timeout=15,
        )
        return r.status_code == 200
    except requests.RequestException:
        return False


def send_result(reply_token: str, user_id: str, text: str, image_url: str) -> None:
    """優先用 reply token；過期就退回 push。"""
    messages = [
        {"type": "text", "text": text},
        {"type": "image", "originalContentUrl": image_url, "previewImageUrl": image_url},
    ]
    try:
        r = requests.post(
            f"{LINE_API}/message/reply",
            headers=line_headers(),
            json={"replyToken": reply_token, "messages": messages},
            timeout=15,
        )
        if r.status_code == 200:
            _log("結果已用 reply 送出 ✅")
            return
        _log(f"結果 reply 失敗 HTTP {r.status_code}: {r.text[:200]} → 改 push")
    except requests.RequestException as e:
        _log(f"結果 reply 例外: {e} → 改 push")
    if user_id:
        try:
            r = requests.post(
                f"{LINE_API}/message/push",
                headers=line_headers(),
                json={"to": user_id, "messages": messages},
                timeout=15,
            )
            if r.status_code == 200:
                _log("結果已用 push 送出 ✅")
            else:
                _log(f"push 也失敗 HTTP {r.status_code}: {r.text[:200]}")
        except requests.RequestException as e:
            _log(f"push 例外: {e}")
    else:
        _log("沒有 userId，無法 push")


def download_line_content(message_id: str) -> bytes | None:
    try:
        r = requests.get(
            f"{LINE_DATA_API}/message/{message_id}/content",
            headers=line_headers(),
            timeout=60,
        )
        if r.status_code == 200 and r.content:
            _log(f"下載內容 OK: {message_id} ({len(r.content)} bytes)")
            return r.content
        _log(f"下載內容失敗 HTTP {r.status_code}: {r.text[:200]}")
    except requests.RequestException as e:
        _log(f"下載內容例外: {e}")
    return None


def record_feedback(user_id: str, text: str) -> None:
    """把 LINE 上的文字回饋存檔（AI 師傅的迭代迴路入口）。"""
    import datetime
    entry = {"time": datetime.datetime.now().strftime("%m-%d %H:%M"),
             "userId": user_id, "text": text[:20000]}
    try:
        with open(FEEDBACK_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def load_feedback(since: int = 0):
    entries = []
    if FEEDBACK_FILE.exists():
        for line in FEEDBACK_FILE.read_text(encoding="utf-8").splitlines():
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return entries[since:], len(entries)


# ---------------------------------------------------------------------------
# 核心處理流程
# ---------------------------------------------------------------------------
def process_photo(user_id: str, message_id: str) -> dict:
    """跑完整修圖管線，回傳結果 dict（不直接送 LINE）。"""
    _log(f"開始處理照片 msg={message_id} user={user_id[:10]}…")
    try:
        return _process_photo_inner(user_id, message_id)
    except Exception as e:
        import traceback
        _log(f"處理照片未捕捉例外: {e}\n{traceback.format_exc()}")
        return {"failed": f"處理異常: {e}"}


def _process_photo_inner(user_id: str, message_id: str) -> dict:
    raw = download_line_content(message_id)
    if raw is None:
        return {"failed": "照片下載失敗（可能超過保留期），請重傳"}
    # 不分檔案格式：先統一解碼成 RGB JPEG，後續管線只吃標準照片位元組
    normalized = _normalize_photo_bytes(raw)
    if normalized is None:
        return {"failed": "這張圖我讀不到，可能是檔案損壞或傳輸不完整。換一張照片再傳一次好嗎？"}
    raw = normalized

    # 1) 雙評審維度分析（大眾 + 技術）
    _log(f"雙評審評分中… ({len(raw)} bytes)")
    with _ollama_lock:
        s0 = scoring.analyze_photo(raw, model=MODEL)
    _log(f"原圖分析: {s0}")
    if s0 is None:
        # 評分服務掛了仍然「無條件修圖」；調色再失敗也保底輸出原圖，不要整張回失敗（出口A，Muse 第6項查因）
        _log("[出口A] scoring.analyze_photo 回傳 None，改走保底輸出（polish 或原圖）")
        fixed = polish.polish_image(raw, strength=2) or raw
        try:
            fixed, _lut_a = polish.apply_scene_lut(fixed)
            _log(f"[出口A] 場景LUT: {_lut_a}")
        except Exception as _e:
            _log(f"[出口A] LUT略過: {_e}")
        name = _save_output(message_id, fixed, raw_bytes=raw)
        return {"failed": None,
                "line": "評分服務暫時不線上，但攝影眼仍先把照片修好了 👀✨",
                "image_url": f"{public_base_url()}/files/{name}"}

    # 2) 場景判定：主體是什麼、有沒有雜物/廣角失真
    _log("場景判定中（主體/雜物/失真）…")
    with _ollama_lock:
        scene = scoring.analyze_scene(raw, model=MODEL)
    _log(f"場景: {scene}")

    work_raw = raw
    clean_note = ""
    sr_used = False

    # 2.5) 📐 構圖裁切（Muse 09:37：先裁切 → 再干擾移除 → 再調色）
    #      qwen 判斷主體位置/視線方向/留白/視�重量 → 給具體裁切框；
    #      硬性保護：每邊 ≤25%、主體 bbox 完整保留、面朝側留白不裁。
    try:
        with _ollama_lock:
            crop_info = scoring.analyze_crop(raw, model=MODEL)
        _log(f"構圖裁切判定: {crop_info}")
        if crop_info and crop_info.get("needs_crop"):
            c = dict(crop_info["crop"])
            bgr0 = undistort_bgr_from_bytes(raw)
            # 裁切邊界守衛（與批次入口共用同一 helper，Muse 驗收 ig201-300 失敗模式1）：
            # 人/招牌文字跨裁切線或伸入裁切帶 → 禁止該側裁切
            try:
                import ig_batch as _ig_batch_mod
                _forb = _ig_batch_mod._crop_edge_forbidden_sides(bgr0, c)
                for _side, _key in (("L", "left"), ("T", "top"), ("R", "right"), ("B", "bottom")):
                    if _side in _forb and float(c.get(_key, 0) or 0) > 0:
                        _log(f"📐 裁切守衛: {_side}側人/文字貼邊，禁止裁切（原{_key}={c[_key]}%）")
                        c[_key] = 0.0
            except Exception as _e:
                _log(f"📐 裁切守衛略過: {_e}")
            if any(float(v or 0) > 0 for v in c.values()):
                cropped_bgr, px = scoring.apply_crop_pct(bgr0, c)
            else:
                cropped_bgr, px = None, None
                _log("📐 裁切守衛: 全側禁止，不裁切")
            if cropped_bgr is not None:
                work_raw = bytes_from_bgr(cropped_bgr)
                crop_pct_txt = (f"L{c['left']}% T{c['top']}% "
                                 f"R{c['right']}% B{c['bottom']}%")
                _log(f"📐 已裁切 {crop_pct_txt}｜{crop_info.get('reason')}"
                     f"｜面朝={crop_info.get('faces')}")
                for cl in (crop_info.get("clamped") or []):
                    _log(f"📐 裁切保護夾: {cl}")
                clean_note = (clean_note + "\n" if clean_note else "") + \
                    (f"📐 構圖裁切 {crop_pct_txt}（{crop_info.get('reason')}）")
            else:
                _log("📐 裁切幅度異常，保守不裁")
        elif crop_info:
            _log(f"📐 不裁切（{crop_info.get('reason')}）")
    except Exception as e:
        _log(f"構圖裁切流程異常: {e}")

    # 3) 🧹 雜物移除 — 2026-12-12 v3：**不再依賴 VLM 的 clutter_classes 開關**
    #    （VLM 非確定性：同一張鬼仔巷 18:07 判 person/backpack/handbag、
    #     19:03 判空陣列 → 整條移除管線被跳過、只回調色圖。）
    #    新規則：與 diag 測試完全相同的管線，Webhook 一律跑——
    #    - 人像/合照主體（is_about_people=True）→ 不移除（保護人像）
    #    - 場景/街景/景點 → 完整類別偵測：person, umbrella, backpack, handbag,
    #      suitcase, bicycle, car, motorcycle, bus, truck → 積極移除
    #    - 場景判定掛掉 → 保守模式（清非人物雜物，不動人）
    #    - 群眾自動保險：YOLO 人太多/人遮罩太大 → 降為保守（避免把團體照清光）
    if scene is not None:
        is_about_people = bool(scene.get("is_about_people", True))
    else:
        is_about_people = None  # 場景判定失敗：未知
    import declutter as _declutter_mod
    clutter_types = list(_declutter_mod.ALLOW_KEYS)  # 與 diag 完全相同的完整類別
    aggressive_people = (is_about_people is False)
    if is_about_people:
        clutter_types = []  # 人像主體：絕不動人
    elif is_about_people is None:
        # 場景未知：只清「不屬於人身上的」非人物雜物（保險起見不動人）
        clutter_types = [t for t in _declutter_mod.ALLOW_KEYS if t != "person"]
        aggressive_people = False
    if clutter_types and not (is_about_people and all(t == "person" for t in clutter_types)):
        try:
            bgr = _declutter_mod.cv2_rgb_to_bgr(
                np.asarray(Image.open(io.BytesIO(work_raw)).convert("RGB")))
            # 群眾保險（2026-12-12 v4）：密集街景/機場 = 合法清除對象，
            # 只有「人物本身就是主體」才保護：巨大人框（>12% 畫面 each）≥3，
            # 或人物框總覆蓋 > 55%（近距團體合照特徵）
            if aggressive_people:
                probe = _declutter_mod.find_clutter(bgr, ["person"])
                n_person = len([f for f in probe if f.get("cls") == 0])
                frame_area = bgr.shape[0] * bgr.shape[1]
                big_persons = 0
                person_cov = 0.0
                for f in probe:
                    fa = (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1])
                    person_cov += fa
                    if fa > frame_area * 0.12:
                        big_persons += 1
                _log(f"群眾保險探測: 偵測到 {n_person} 人（巨大 {big_persons}、"
                     f"覆蓋 {person_cov / frame_area * 100:.0f}%）")
                if big_persons >= 3 or person_cov > frame_area * 0.55:
                    _log("人物過大/覆蓋過高 → 判定為團體合照，保守模式（不動人）")
                    aggressive_people = False
                    clutter_types = [t for t in clutter_types if t != "person"]
            passes = 4 if aggressive_people else 1
            _pre_remove_bgr = bgr.copy()       # 清人自檢守衛回退幀（與批次入口相同邏輯）
            _pre_remove_bytes = work_raw
            cleaned, removed = _declutter_mod.declutter_full(
                bgr, clutter_types, passes=passes, aggressive_people=aggressive_people)
            if cleaned is not None and removed:
                buf = io.BytesIO()
                Image.fromarray(_declutter_mod.cv2_bgr_to_rgb(cleaned)).save(
                    buf, "JPEG", quality=95)
                work_raw = buf.getvalue()
                labels = {}
                for f in removed:
                    labels[f["label"]] = labels.get(f["label"], 0) + 1

                # 殘留複查（2026-12-12 v5：一律跑，四象限放大掃描＋白名單補刀）
                # 只補刀「人/傘/車/行李/垃圾桶/錐」等明確目標；圍籬/電箱/欄杆等
                # 建築類誤報不動（鬼仔巷案例：把牆面誤當圍籬修出綠色色塊）。
                _RESIDUE_OK = ("人", "傘", "車", "行李", "背包", "推車", "垃圾桶",
                               "錐", "摩托", "單車", "腳踏", "電線", "桿",
                               "立牌", "架子", "金屬架", "輪胎", "輪子", "車牌")
                _RESIDUE_NO = ("圍籬", "電箱", "欄杆", "警示", "招牌", "建築", "門", "牆")
                with _ollama_lock:
                    residue = scoring.verify_objects_quadrants(work_raw, model=MODEL)
                    if residue is None or not residue.get("items"):
                        residue = scoring.verify_objects(work_raw, model=MODEL)
                _log(f"殘留複查(四象限VLM): {residue}")
                if residue and residue.get("items"):
                    n_res = 0
                    for item in residue["items"][:3]:
                        bbox = item.get("bbox_pct")
                        desc = item.get("desc", "")
                        if not bbox:
                            continue
                        if any(k in desc for k in _RESIDUE_NO):
                            _log(f"殘留跳過（建築類誤報）: {desc} bbox={bbox}")
                            continue
                        if not any(k in desc for k in _RESIDUE_OK):
                            _log(f"殘留跳過（不在清除白名單）: {desc} bbox={bbox}")
                            continue
                        area_pct = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                        if area_pct > 8 * 100:
                            _log(f"殘留跳過（框過大，誤報風險）: {desc} bbox={bbox}")
                            continue
                        patched, _box = _declutter_mod.remove_object_at(cleaned, bbox)
                        if patched is not None:
                            cleaned = patched
                            n_res += 1
                            labels["殘留"] = labels.get("殘留", 0) + 1
                            removed.append({"label": "殘留", "cls": -1, "conf": 0.0})
                            _log(f"殘留移除: {desc} bbox={bbox}")
                            buf = io.BytesIO()
                            Image.fromarray(
                                _declutter_mod.cv2_bgr_to_rgb(cleaned)).save(
                                buf, "JPEG", quality=95)
                            work_raw = buf.getvalue()
                    if n_res:
                        _log(f"VLM 殘留補刀 {n_res} 項完成")

                # 清人自檢守衛（與批次入口共用 ig_batch._removal_selfcheck_failed）：
                # 遮罩>15%／均勻灰塊／殘影人形 → 回退移除前原圖僅調色，誠實標註
                _bad, _why = False, ""
                try:
                    import cv2 as _cv2
                    import ig_batch as _ig_batch_mod2
                    _fh, _fw = cleaned.shape[:2]
                    _union = np.zeros((_fh, _fw), np.uint8)
                    for _m in (_declutter_mod.last_masks or []):
                        if _m is None:
                            continue
                        _mm = _m if _m.shape[:2] == (_fh, _fw) else _cv2.resize(
                            _m, (_fw, _fh), interpolation=_cv2.INTER_NEAREST)
                        _union = np.maximum(_union, _mm)
                    _bad, _why = _ig_batch_mod2._removal_selfcheck_failed(cleaned, _union)
                except Exception as _e:
                    _log(f"清人守衛略過: {_e}")
                if _bad:
                    _log(f"⚠ 清人自檢未過（{_why}）→ 回退保留原圖僅調色")
                    work_raw = _pre_remove_bytes
                    cleaned = _pre_remove_bgr
                    removed = []
                    labels = {}
                    clean_note = (clean_note + "\n" if clean_note else "") + \
                        f"⚠ 自動去人自檢未過（{_why}），已保留原圖僅調色"
                else:
                    clean_note = "·".join(f"{n}{lab}" for lab, n in labels.items())
                _log(f"雜物移除(依大眾需求): {clean_note} | subject_people={is_about_people} types={clutter_types}")
            else:
                _reason = getattr(_declutter_mod, "last_error", "") or "目標過大/人多保留"
                _log(f"⚠ 未移除雜物：{_reason} | subject_people={is_about_people} types={clutter_types}")
                if aggressive_people:
                    # 誠實回報：不要把「只有調色」假裝成「已去人」
                    clean_note = (clean_note + "\n" if clean_note else "") + \
                        f"⚠ 自動去人沒成功（{_reason}），這版只有調色，請回報我再修"
        except Exception as e:
            import traceback
            _log(f"⚠ 雜物移除異常: {e}\n{traceback.format_exc()}")
            if aggressive_people:
                clean_note = (clean_note + "\n" if clean_note else "") + \
                    f"⚠ 自動去人流程異常（{e}），這版只有調色"
    # 4) 📐 廣角失真校正（由 VLM 判定有失真才跑；移除人物後跳過避免建築扭曲）
    did_person_removal = bool(locals().get('removed')) and any((f.get('label') == '路人' or f.get('cls') == 0) for f in (locals().get('removed') or []))
    if scene and scene["wide_angle"] and not did_person_removal:
        try:
            import undistort
            bgr = undistort_bgr_from_bytes(work_raw)
            fixed, k1 = undistort.correct_barrel(bgr)
            if fixed is not None:
                work_raw = bytes_from_bgr(fixed)
                clean_note = (clean_note + "\n" if clean_note else "") + \
                    f"📐 廣角失真已校正（k1={k1:.2f}）"
                _log(f"失真校正完成 k1={k1:.3f}")
            else:
                _log("失真不明顯，跳過校正")
        except Exception as e:
            _log(f"失真校正異常: {e}")

    # 4.5) 地平線/水平線自動調正（僅有人像/動物/室內不動；去人後避免建築扭曲）
    did_person_removal = bool(locals().get('removed')) and any((f.get('label') == '路人' or f.get('cls') == 0) for f in (locals().get('removed') or []))
    if scene and scene.get("has_horizon") and not scene["is_about_people"] and not did_person_removal:
        try:
            import undistort
            bgr = undistort_bgr_from_bytes(work_raw)
            fixed, ang = undistort.straighten(bgr)
            if fixed is not None:
                work_raw = bytes_from_bgr(fixed)
                clean_note = (clean_note + "\n" if clean_note else "") + \
                    f"🧭 已自動調正（{ang:+.1f}°）"
                _log(f"水平調正 {ang:+.2f}°")
            else:
                _log(f"調正檢查: {'拒判（一致性不足）' if ang is None else f'{ang:+.1f}° 未達門檻'}")
        except Exception as e:
            _log(f"調正流程異常: {e}")

    # 5) B5：需要時先跑 Real-ESRGAN 修復（模糊/噪點/低畫質）
    if s0.get("sharpness", 100) < 55 or s0.get("noise", 100) < 45:
        _log("觸發 AI 超解析修復（sharpness/noise 偏低）…")
        # 用 work_raw（已裁切/去雜物後）而非 raw，避免超解析成功時把前面成果覆蓋掉（Muse 第6項查因）
        _pre_sr_len = len(work_raw)
        sr = polish.sr_restore(work_raw)
        if sr:
            work_raw = sr
            sr_used = True
            _log(f"超解析完成（{_pre_sr_len} → {len(sr)} bytes）")
        else:
            _log("超解析失敗或無執行檔，跳過")

    # 5.5) 舊智慧裁切已移除（2026-12-13）：裁切改由 2.5 的 qwen 構圖裁切在
    #      「干擾移除之前」執行（Muse 09:37：先裁→再移除→再調色），避免二次裁切。

    # 3) B4：三風格競賽 — 一律輸出最佳修圖版（原圖不參賽；分數低於原圖仍輸出）
    base = polish.polish_image(work_raw, feedback=s0, strength=2)
    if base is None:
        # 調色步驟異常時保底輸出目前的圖（剪裁/去雜物成果），不要整張回失敗（維港夜景事件 2026-12-15）
        _log("[出口B] polish_image(work_raw) 回傳 None，保底以目前圖繼續輸出（Muse 第6項查因）")
        base = work_raw

    # 場景 LUT（與批次入口共用 polish.apply_scene_lut：Leica 3LUT 規則選檔、膚色保護、
    # 強光@65%／極亮@50%高光守衛；批次管線同一步驟，LINE 先前缺此步）
    try:
        base, _lut_name = polish.apply_scene_lut(base)
        _log(f"場景LUT: {_lut_name}")
        clean_note = (clean_note + "\n" if clean_note else "") + f"🎨 {_lut_name}"
    except Exception as _e:
        _log(f"場景LUT略過: {_e}")

    best_bytes, best_s1, best_style, best_cand = None, None, "", -1
    best_polished = -1  # 修圖版最高分
    natural = None      # (bytes, s1, cand) 自然版
    # 好照片（無弱項）直接只走自然版——沒病不吃藥，也省 2 次評分
    style_list = ["自然"] if not s0.get("weak") else list(polish.STYLES)
    for style_name in style_list:
        fixed = polish.apply_style(base, style_name)
        if fixed is None:
            _log(f"風格 [{style_name}] 套用失敗，跳過")
            continue
        _log(f"風格 [{style_name}] 產生 ({len(fixed)} bytes)，評分中…")
        with _ollama_lock:
            s1 = scoring.analyze_photo(fixed, model=MODEL)
        _log(f"風格 [{style_name}] 分析: {s1}")
        cand = s1["total"] if s1 else -1
        if cand > best_polished:
            best_polished = cand
        if style_name == "自然" and cand >= 0:
            natural = (fixed, s1, cand)
        if cand >= 0 and (best_bytes is None or cand > best_cand):
            best_bytes, best_s1, best_style, best_cand = fixed, s1, style_name, cand

    if best_bytes is None:
        # 評分服務全掛 → 至少輸出自然版（無條件修圖原則）
        best_bytes, best_s1, best_style, best_cand = base, None, "自然", -1

    # 克制規則：沒有風格「明顯」贏過自然版（差距<3分）→ 選自然版。
    # 修圖過頭比修得不夠更傷大眾審美。
    if (best_style != "自然" and natural is not None
            and best_cand - natural[2] < 3):
        _log(f"克制規則：{best_style} 只贏自然版 {best_cand - natural[2]} 分 → 改選自然版")
        best_bytes, best_s1, best_style, best_cand = natural[0], natural[1], "自然", natural[2]

    name = _save_output(message_id, best_bytes, raw_bytes=raw)
    gained = best_cand - s0["total"] if best_cand >= 0 else 0

    # 🔆 輸出把關：成品偏暗 → 自動二次提亮（用戶回饋 #9）
    qc_fixed, lum0, lum1 = polish.qc_brightness(best_bytes)
    qc_note = ""
    if qc_fixed is not None:
        best_bytes = qc_fixed
        name = _save_output(message_id, best_bytes, raw_bytes=raw)
        qc_note = f"🔆 自動把關：偵測偏暗 → 已二次提亮"
        _log(f"把關提亮: lum {lum0:.3f} → {lum1:.3f}")
    else:
        _log(f"把關檢查: lum {lum0:.3f} ✓")

    dims0 = _fmt_dims(s0)
    dims1 = _fmt_dims(best_s1) if best_s1 else "（略）"

    arrow = "↑" if gained > 0 else ("→" if gained == 0 else "↓")
    if gained > 0:
        verdict = "大眾緣提升了 %d 分 📈" % gained
    elif gained == 0:
        verdict = "分數持平，但質感已優化。"
    else:
        verdict = "原圖分數較高，已照你的要求輸出修圖版供比較 📝"

    style_note = f"勝出風格：{best_style}" + ("＋AI超解析 ✨" if sr_used else "")

    text = (
        f"📸 攝影眼評析\n"
        f"原圖 {s0['total']} 分 — {s0['reasons']}\n"
        f"　維度：{dims0}\n"
        f"✨ 修圖後 {best_cand} 分 {arrow}\n"
        f"　維度：{dims1}\n"
        + (f"{clean_note}\n" if clean_note else "")
        + (f"{qc_note}\n" if qc_note else "") +
        f"{style_note}\n"
        f"{verdict}"
    )

    # 批次摘要行（多張時用，一行一張）
    compact = f"{s0['total']}→{best_cand}{arrow}（{best_style}）"
    notes = [clean_note, qc_note]
    note_short = []
    if clean_note:
        if "個路人" in clean_note or "個車輛" in clean_note:
            note_short.append("🧹已清場")
        if "順手移除" in clean_note:
            note_short.append("🧹含雜物")
    if qc_note:
        note_short.append("🔆已提亮")
    if note_short:
        compact += "｜" + "、".join(note_short)

    # 生成式重構第二張（Muse #194）：以現行成品為輸入跑 SDXL+ControlNet，
    # 失敗只回第一張不報錯。strength 依場景：夜景/弱光照片高、其餘中低。
    recon_url = None
    recon_note = ""
    try:
        import recon as _recon_mod
        _rk_strength = 0.35  # Muse #198：0.60 會把雕刻/人臉重畫變形，固定 0.35 保結構，提亮走後處理
        _rk_bytes, _rk_info = _recon_mod.reconstruct(best_bytes, strength=_rk_strength, tag=f"line_{message_id}")
        _rk_name = _save_output(f"{message_id}_recon", _rk_bytes)
        recon_url = f"{public_base_url()}/files/{_rk_name}"
        recon_note = f"🎨 第二張為生成式重構版（strength {_rk_strength}）"
        text = text + "\n" + recon_note
        _log(f"重構第二張完成: {_rk_info}")
    except Exception as _e:
        _log(f"重構略過（只回第一張）: {_e}")

    return {
        "failed": None,
        "text": text,
        "compact": compact,
        "orig_total": s0["total"],
        "final_total": best_cand,
        "image_url": f"{public_base_url()}/files/{name}",
        "recon_url": recon_url,
    }


def _fmt_dims(s: dict) -> str:
    return (f"曝光{s['exposure']} 色彩{s['color']} 構圖{s['composition']} "
            f"清晰{s['sharpness']} 吸睛{s['appeal']}")


def _save_output(message_id: str, data: bytes, raw_bytes: bytes | None = None) -> str:
    # message_id 以 _recon 結尾時存 line_<id>_recon.jpg（重構第二張），其餘維持 _fixed 命名
    if str(message_id).endswith("_recon"):
        name = f"line_{message_id}.jpg"
    else:
        name = f"line_{message_id}_fixed.jpg"
    (OUT_DIR / name).write_bytes(data)
    # 保存原圖（給 /admin/recent 對照；只在首次存在時不覆蓋）
    if raw_bytes:
        orig = OUT_DIR / f"line_{message_id}_orig.jpg"
        if not orig.exists():
            orig.write_bytes(raw_bytes)
    return name


def _pil_image_to_jpeg(im) -> bytes:
    if getattr(im, "is_animated", False):
        im.seek(0)
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, rgba).convert("RGB")
    else:
        im = im.convert("RGB")
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=95)
    return buf.getvalue()


def _ffmpeg_exe() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import glob as _glob

    pat = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WinGet",
                       "Packages", "Gyan.FFmpeg*", "ffmpeg-*", "bin", "ffmpeg.exe")
    hits = sorted(_glob.glob(pat))
    return hits[-1] if hits else None


def _decode_with_ffmpeg(raw: bytes) -> bytes | None:
    """Pillow 讀不到時的後備：ffmpeg 解 HEIC/HEIF/AVIF 等新格式（暫存檔輸入，無 shell）。

    HEIF 的 tile grid 組裝需要可 seek 的輸入，pipe:0 讀不到，故先寫暫存檔。
    """
    exe = _ffmpeg_exe()
    if not exe:
        return None
    tmp_path = None
    try:
        import tempfile

        with tempfile.NamedTemporaryFile(delete=False, suffix=".img") as tf:
            tf.write(raw)
            tmp_path = tf.name
        p = subprocess.run(
            [exe, "-v", "error", "-i", tmp_path, "-frames:v", "1",
             "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=90)
        if p.returncode == 0 and p.stdout:
            return _pil_image_to_jpeg(Image.open(io.BytesIO(p.stdout)))
        _log(f"ffmpeg 解碼無輸出 rc={p.returncode} err={p.stderr[:200]!r}")
    except Exception as e:
        _log(f"ffmpeg 解碼失敗（{type(e).__name__}: {e}）")
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
    return None


def _normalize_photo_bytes(raw: bytes) -> bytes | None:
    """格式無關解碼：任何照片格式 → 標準 RGB JPEG bytes，不分副檔名/格式。

    處理：EXIF 方向轉正、動畫/GIF 取第一幀、透明底合成白底（截圖/浮水印 PNG）、
    調色盤/CMYK/16-bit 灰階轉 RGB；Pillow（含 pillow-heif）讀不到時改走 ffmpeg
    （HEIC/HEIF/AVIF）。讀不到（損壞/非照片）才回傳 None。
    """
    try:
        return _pil_image_to_jpeg(Image.open(io.BytesIO(raw)))
    except Exception as e:
        _log(f"Pillow 解碼失敗，改走 ffmpeg 後備（{type(e).__name__}: {e}）")
        out = _decode_with_ffmpeg(raw)
        if out is not None:
            return out
        _log("照片解碼失敗（Pillow 與 ffmpeg 皆無法讀取）")
        return None


def undistort_bgr_from_bytes(data: bytes) -> "np.ndarray":
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))[:, :, ::-1].copy()


def bytes_from_bgr(bgr: "np.ndarray") -> bytes:
    import cv2
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return buf.tobytes()


# ---------------------------------------------------------------------------
# FastAPI — LINE webhook
# ---------------------------------------------------------------------------
app = FastAPI(title="攝影眼 Photography Eye", version="2.0-rebuild")


_ai_stack_cache = None


def _ai_stack_status() -> dict:
    """偵測 YOLO/CUDA/SDXL 是否可用（避免又用錯 python 環境靜默降級）。"""
    global _ai_stack_cache
    if _ai_stack_cache is not None:
        return _ai_stack_cache
    import sys as _sys
    info: dict = {"python": _sys.executable}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = bool(torch.cuda.is_available())
    except Exception:
        info["torch"] = None
        info["cuda"] = False
    try:
        import ultralytics
        info["yolo"] = ultralytics.__version__
    except Exception:
        info["yolo"] = None
    try:
        import diffusers
        info["diffusers"] = diffusers.__version__
    except Exception:
        info["diffusers"] = None
    info["declutter_ready"] = bool(info.get("yolo") and info.get("cuda"))
    _ai_stack_cache = info
    return info


@app.get("/health")
def health():
    quota = None
    try:
        q = requests.get(f"{LINE_API}/message/quota", headers=line_headers(),
                         timeout=8).json()
        c = requests.get(f"{LINE_API}/message/quota/consumption",
                         headers=line_headers(), timeout=8).json()
        quota = {"monthly": q.get("value"), "used": c.get("totalUsage")}
    except Exception:
        pass
    return {
        "ok": True,
        "service": "photography-eye",
        "env_ready": bool(CHANNEL_SECRET and CHANNEL_ACCESS_TOKEN),
        "public_base": public_base_url(),
        "webhook_url": (public_base_url() + "/callback") if public_base_url() else "",
        "model": MODEL,
        "ai_stack": _ai_stack_status(),
        "out_files": len(list(OUT_DIR.glob("*.jpg"))),
        "quota": quota,
    }


@app.get("/feedback")
def feedback_endpoint(since: int = 0):
    """AI feedback loop: ?since=N returns new feedback after N."""
    items, total = load_feedback(since)
    return {"total": total, "items": items}


@app.post("/admin/feedback")
async def admin_feedback(request: Request, key: str = ""):
    """Muse 直接下指令：寫入與 LINE 文字完全相同的 feedback 佇列（userId=muse）。

    POST /admin/feedback?key=<ADMIN_KEY>  body: {"text": "指令內容"}
    key 不對回 403。opencode 的 15 秒輪詢（平台最短間隔；原 90 秒）讀到後會立刻執行並回報進度，行為與 LINE 文字一致。
    """
    if not ADMIN_KEY or not hmac.compare_digest(key, ADMIN_KEY):
        return JSONResponse({"error": "forbidden"}, status_code=403)
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "invalid json"}, status_code=400)
    text = str((body or {}).get("text", "")).strip()
    if not text:
        return JSONResponse({"error": "text is required"}, status_code=400)
    record_feedback("muse", text)
    _log(f"收到 Muse 指令（admin 端點）：{text[:80]}")
    items, total = load_feedback()
    return {"ok": True, "queued": True, "userId": "muse", "total": total}


# ---------------------------------------------------------------- 批次入口（Muse 直接呼叫，不經 LLM）
_BATCH_LOG = OUT_DIR / "batch_log.jsonl"
_batch_lock = threading.Lock()
_batch_state = {"running": False, "job_id": "", "started_at": "", "finished_at": "",
                "total": 0, "completed": [], "failed": []}


def _batch_load_log():
    try:
        if _BATCH_LOG.is_file():
            for _line in _BATCH_LOG.read_text(encoding="utf-8").splitlines():
                _line = _line.strip()
                if not _line:
                    continue
                try:
                    _rec = json.loads(_line)
                except Exception:
                    continue
                if _rec.get("status") == "ok":
                    _batch_state["completed"].append(_rec)
                elif _rec.get("status") == "error":
                    _batch_state["failed"].append(_rec)
    except Exception:
        pass


_batch_load_log()


def _batch_check_key(key: str = "") -> bool:
    return bool(ADMIN_KEY) and hmac.compare_digest(key or "", ADMIN_KEY)


def _batch_append_log(rec: dict) -> None:
    with _batch_lock:
        if rec.get("status") == "ok":
            _batch_state["completed"].append(rec)
        elif rec.get("status") == "error":
            _batch_state["failed"].append(rec)
        try:
            with open(_BATCH_LOG, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass


def _batch_finish(job_id: str) -> None:
    with _batch_lock:
        if _batch_state.get("job_id") == job_id:
            _batch_state["running"] = False
            _batch_state["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def _batch_download(code: str, dest: Path, force: bool = False):
    if dest.is_file() and dest.stat().st_size > 10000 and not force:
        return True, "cached"
    url = f"https://www.instagram.com/p/{code}/media/?size=l"
    last = None
    for _attempt in range(3):
        try:
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}, timeout=60)
            r.raise_for_status()
            if not r.content.startswith(b"\xff\xd8"):
                raise ValueError(f"not jpeg head={r.content[:8]!r} len={len(r.content)}")
            dest.write_bytes(r.content)
            return True, "downloaded"
        except Exception as e:
            last = e
            time.sleep(3)
    return False, f"download fail: {last}"


def _batch_valid_id(s: str) -> bool:
    return bool(s) and len(s) <= 64 and all(c.isalnum() or c in "_-" for c in s)


def _batch_prefetch(items: list) -> dict:
    """平行預下載（Muse #202 加速）：ThreadPool 8 路先抓完原圖再逐張跑管線。
    遇 IG 限流（HTML 回應）自動退回串行重試 -- strict JPEG 頭檢查。"""
    from concurrent.futures import ThreadPoolExecutor

    def _one(item):
        item_id = str((item or {}).get("id", "")).strip()
        code = str((item or {}).get("code", "")).strip()
        lut = (item or {}).get("lut") if isinstance(item, dict) else None
        if lut not in polish.LEICA_LUTS:
            lut = None
        run_tag = f"{item_id}_{lut}" if lut else item_id
        if not _batch_valid_id(item_id) or not _batch_valid_id(code):
            return run_tag, (False, "invalid id/code")
        run_orig = OUT_DIR / f"line_{run_tag}_orig.jpg"
        base_orig = OUT_DIR / f"line_{item_id}_orig.jpg"
        if run_tag != item_id and base_orig.is_file() and not run_orig.is_file():
            run_orig.write_bytes(base_orig.read_bytes())
        return run_tag, _batch_download(code, run_orig, force=bool((item or {}).get("force")))

    out = {}
    try:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for run_tag, res in ex.map(_one, items):
                out[run_tag] = res
    except Exception:
        out = {}
    return out


def _batch_run_items(items: list, job_id: str) -> list:
    """批次主體：平行預下載 → 混合判斷定 MODE（清人且可移除遮罩估計≤10%→protect1；
    人群氛圍/大遮罩→crop_grade_only 依規則1；實際遮罩>15%由 run_one 自檢守衛回退）→ ig_batch.run_one 完整管線
    （裁切/清干擾/調色/Leica LUT）。招牌文字類場景自動 NO_CROP（只在混合判斷不確定時才呼叫 qwen 場景判定，
    確定時以檔案名／既有 NO_CROP 規則判定，省每張 ~11s scene 呼叫；Muse #202）。
    item 可選欄位：lut（強制 LUT，輸出 line_{id}_{lut}_fixed.jpg）、no_crop、force（強制重下載）。
    每張含逐張耗時 append 一行 JSONL 到 out/batch_log.jsonl。"""
    import ig_batch

    _t_batch0 = time.time()
    _dl_map = _batch_prefetch(items)
    _log(f"[batch] 預下載完成 {_t_batch0 and (time.time()-_t_batch0):.1f}s n={len(_dl_map)}")

    results = []
    for item in items:
        item_id = str((item or {}).get("id", "")).strip()
        code = str((item or {}).get("code", "")).strip()
        lut = (item or {}).get("lut") if isinstance(item, dict) else None
        if lut not in polish.LEICA_LUTS:
            lut = None
        run_tag = f"{item_id}_{lut}" if lut else item_id
        rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
               "job_id": job_id, "id": item_id, "code": code, "run_tag": run_tag,
               "status": "error"}
        try:
            if not _batch_valid_id(item_id) or not _batch_valid_id(code):
                raise ValueError(f"invalid id/code: {item_id!r}/{code!r}")
            try:
                os.chdir(BASE_DIR)
            except Exception:
                pass
            run_orig = OUT_DIR / f"line_{run_tag}_orig.jpg"
            _t_i0 = time.time()
            _dl_t0 = time.time()
            ok, _dl = _dl_map.get(run_tag, (False, "prefetch missing"))
            _dl_s = round(time.time() - _dl_t0, 2)
            if not ok:
                # 預下載失敗（限流等）→ 串行重試一次
                ok, _dl = _batch_download(code, run_orig, force=bool((item or {}).get("force")))
            if not ok:
                raise RuntimeError(_dl)
            raw = run_orig.read_bytes()
            # 混合判斷先行（分類器確定時不另呼 qwen scene；Muse #202）
            _t_h0 = time.time()
            j = scoring.analyze_crowd_hybrid(raw) or {}
            _hybrid_s = round(time.time() - _t_h0, 2)
            _uncertain = (j.get("source") in ("qwen", "fallback_keep")
                          or (j.get("confidence") is not None and float(j.get("confidence") or 0) < 0.60))
            # 招牌/文字場景 → NO_CROP（裁切會切字，Muse ig125 教訓）：
            # 明確 no_crop 或分類器不確定時才呼 qwen 場景判定；確定時以既有 NO_CROP 名單判定。
            _signage = bool((item or {}).get("no_crop")) or run_tag in ig_batch.NO_CROP
            if not _signage and _uncertain:
                try:
                    _scene = scoring.analyze_scene(raw) or {}
                    _txt = " ".join(str(_scene.get(k, "")) for k in
                                      ("main_subject", "distracting_objects", "clutter_classes"))
                    _signage = any(k in _txt for k in ("招牌", "文字", "橫幅", "海報", "看板", "字幕", "標示", "sign"))
                except Exception:
                    _signage = False
            if _signage:
                ig_batch.NO_CROP.add(run_tag)
            ind = j.get("indicators") or {}
            crowd = float(ind.get("crowd_ratio") or 0.0)
            mx = float(ind.get("max_person_ratio") or 0.0)
            n = int(ind.get("n") or 0)
            removable = max(0.0, crowd - mx)
            vcode = j.get("verdict_code") or ""
            mode_reason = ""
            if vcode == "remove" and removable <= 10.0 and n >= 2:
                mode = "protect1"  # 單一主體＋小背景人：清背景、主體保護（box估計恆低於SAM實際遮罩，門檻10%留緩衝；Muse驗收ig201-300殘影教訓）
            else:
                mode = "crop_grade_only"
                if vcode == "remove":
                    mode_reason = f"判清人但可移除遮罩估計約{removable:.1f}%>10%（實際遮罩常更高）依規則1不硬清改裁切調色"
            ig_batch.MODE[run_tag] = mode
            ig_batch.ITEMS[run_tag] = f"batch({code})"
            if lut:
                ig_batch.LUT_OVERRIDE[run_tag] = lut
            _t_r0 = time.time()
            rep = ig_batch.run_one(run_tag)
            _run_s = round(time.time() - _t_r0, 2)
            rec.update({
                "status": "ok", "verdict": j.get("verdict"), "verdict_code": vcode,
                "source": j.get("source"), "confidence": j.get("confidence"),
                "n": n, "crowd_ratio": crowd, "max_person_ratio": mx,
                "mode": mode, "mode_reason": mode_reason, "no_crop": _signage,
                "lut": rep.get("lut"), "mask_pct": rep.get("mask_pct"),
                "crop": rep.get("crop") or "不裁",
                "output": f"out/line_{run_tag}_fixed.jpg",
                "t_download_s": _dl_s, "t_hybrid_s": _hybrid_s, "t_run_s": _run_s,
                "t_item_s": round(time.time() - _t_i0, 2),
            })
        except Exception as e:
            import traceback
            traceback.print_exc()
            rec.update({"status": "error", "error": str(e)[:500]})
        _batch_append_log(rec)
        results.append(rec)
        _log(f"[batch] {run_tag} status={rec.get('status')} lut={rec.get('lut')} mask={rec.get('mask_pct')}")
    return results


def _batch_worker(items: list, job_id: str) -> None:
    try:
        _batch_run_items(items, job_id)
    finally:
        _batch_finish(job_id)


@app.post("/admin/batch")
async def admin_batch(request: Request, key: str = "", wait: int = 0):
    """Muse 直接批次修圖（不經 LLM）：POST /admin/batch?key=<ADMIN_KEY>
    body: {"items":[{"id":"ig141","code":"DGpm_jIvI9A"}, ...]}
    預設背景執行回 202（再查 GET /admin/batch_status）；wait=1 同步跑完回結果。
    成品 out/line_<id>_fixed.jpg，逐張一行 JSONL：out/batch_log.jsonl。"""
    if not _batch_check_key(key):
        return JSONResponse({"error": "forbidden"}, status_code=403)
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "invalid json"}, status_code=400)
    items = (body or {}).get("items")
    if not isinstance(items, list) or not items:
        return JSONResponse({"error": "items is required"}, status_code=400)
    if len(items) > 200:
        return JSONResponse({"error": "too many items (max 200)"}, status_code=400)
    job_id = uuid.uuid4().hex[:12]
    with _batch_lock:
        if _batch_state["running"]:
            return JSONResponse({"error": "batch already running",
                                 "job_id": _batch_state["job_id"]}, status_code=409)
        _batch_state.update({"running": True, "job_id": job_id,
                             "started_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                             "finished_at": "", "total": len(items)})
    _log(f"收到批次入口呼叫 job={job_id} n={len(items)} wait={wait}")
    if wait:
        import asyncio
        try:
            results = await asyncio.to_thread(_batch_run_items, items, job_id)
        finally:
            _batch_finish(job_id)
        ok_n = sum(1 for r in results if r.get("status") == "ok")
        return {"ok": ok_n == len(results), "job_id": job_id,
                "completed": results, "completed_count": ok_n,
                "failed_count": len(results) - ok_n}
    threading.Thread(target=_batch_worker, args=(items, job_id), daemon=True).start()
    return JSONResponse({"ok": True, "job_id": job_id, "total": len(items),
                         "status": "started", "status_url": "/admin/batch_status"}, status_code=202)


@app.get("/admin/batch_status")
def admin_batch_status(key: str = ""):
    """批次完成清單：GET /admin/batch_status?key=<ADMIN_KEY>"""
    if not _batch_check_key(key):
        return JSONResponse({"error": "forbidden"}, status_code=403)
    with _batch_lock:
        return {"ok": True, "running": _batch_state["running"], "job_id": _batch_state["job_id"],
                "started_at": _batch_state["started_at"], "finished_at": _batch_state["finished_at"],
                "total": _batch_state["total"],
                "completed_count": len(_batch_state["completed"]),
                "failed_count": len(_batch_state["failed"]),
                "completed": list(_batch_state["completed"]),
                "failed": list(_batch_state["failed"]),
                "log": "out/batch_log.jsonl"}


@app.get("/admin/recent")
def admin_recent(key: str = ""):
    import html as _html
    if not ADMIN_KEY or not hmac.compare_digest(key, ADMIN_KEY):
        return Response("forbidden", status_code=403, media_type="text/plain; charset=utf-8")
    fixed = sorted(
        (p for p in OUT_DIR.glob("line_*_fixed.jpg")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:30]
    cards = []
    for p in fixed:
        orig = OUT_DIR / p.name.replace("_fixed.jpg", "_orig.jpg")
        mask = OUT_DIR / p.name.replace("_fixed.jpg", "_mask.png")
        when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p.stat().st_mtime))
        orig_html = (
            f'<figure><img loading="lazy" src="/files/{_html.escape(orig.name)}">'
            f'<figcaption>原圖</figcaption></figure>'
            if orig.is_file() else
            '<figure><div class="noimg">（此張為功能上線前的舊紀錄，無原圖）</div>'
            '<figcaption>原圖</figcaption></figure>'
        )
        mask_html = (
            f'<figure class="maskfig"><a href="/files/{_html.escape(mask.name)}" target="_blank">'
            f'<img loading="lazy" src="/files/{_html.escape(mask.name)}"></a>'
            f'<figcaption>遮罩</figcaption></figure>'
            if mask.is_file() else ""
        )
        cards.append(
            f'<section class="card">'
            f'<div class="meta"><b>{_html.escape(when)}</b>'
            f'<span class="name">{_html.escape(p.name)}</span></div>'
            f'<div class="pair">{orig_html}'
            f'<figure><a href="/files/{_html.escape(p.name)}" target="_blank">'
            f'<img loading="lazy" src="/files/{_html.escape(p.name)}"></a>'
            f'<figcaption>成品</figcaption></figure></div>{mask_html}</section>'
        )
    body = "".join(cards) or "<p class='empty'>還沒有修過的照片。</p>"
    html_doc = f"""<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>攝影眼後台 - 最近修圖</title>
<style>
  body{{font-family:system-ui,-apple-system,"Noto Sans TC","Microsoft JhengHei",sans-serif;background:#111;color:#eee;margin:16px;}}
  h1{{font-size:22px;margin:0 0 6px;}} .sub{{color:#aaa;margin:0 0 16px;font-size:13px;}}
  .card{{background:#1b1b1b;border:1px solid #333;border-radius:10px;padding:12px;margin:0 0 16px;}}
  .meta{{display:flex;gap:12px;align-items:baseline;flex-wrap:wrap;margin-bottom:8px;}}
  .meta .name{{color:#888;font-size:12px;word-break:break-all;}}
  .pair{{display:grid;grid-template-columns:1fr 1fr;gap:10px;}}
  .maskfig{{margin-top:10px;opacity:0.9;}}
  figure{{margin:0;}}
  img{{width:100%;height:auto;border-radius:8px;display:block;background:#000;}}
  figcaption{{text-align:center;color:#bbb;font-size:13px;margin-top:6px;}}
  .noimg{{min-height:180px;display:flex;align-items:center;justify-content:center;color:#888;background:#0a0a0a;border-radius:8px;padding:16px;text-align:center;}}
  .empty{{color:#aaa;}}
  @media (max-width:700px){{.pair{{grid-template-columns:1fr;}}}}
</style>
</head>
<body>
  <h1>攝影眼後台：最近修圖</h1>
  <p class="sub">顯示最近 {len(fixed)} 張（上限 30 張）· 原圖 / 成品並排 · 新的在最上面</p>
  {body}
</body>
</html>"""
    return Response(html_doc, media_type="text/html; charset=utf-8")

@app.get("/files/{name}")
def files(name: str):
    # 只允許 out/ 裡的 jpg/png，防路徑穿越
    safe = Path(name).name
    path = OUT_DIR / safe
    if safe.endswith(".jpg"):
        media = "image/jpeg"
    elif safe.endswith(".png"):
        media = "image/png"
    else:
        return JSONResponse({"error": "not found"}, status_code=404)
    if not path.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    return Response(path.read_bytes(), media_type=media,
                    headers={"Cache-Control": "public, max-age=86400"})


# ---------------------------------------------------------------------------
# 批次處理：3 秒窗口收集多張照片 → 一次處理 → 一次回覆（省免費額度）
# ---------------------------------------------------------------------------
_batch_buffer: dict[str, dict] = {}   # user_id → {"photos": [...], "timer": Timer}
_batch_lock = threading.Lock()
BATCH_WINDOW_SEC = 3.0
BATCH_MAX = 10
_CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩"


def _queue_photo(user_id: str, reply_token: str, msg_id: str) -> None:
    """把照片排進批次的 3 秒收集窗。"""
    with _batch_lock:
        entry = _batch_buffer.get(user_id)
        if entry is None:
            entry = {"photos": [], "reply_token": reply_token}
            _batch_buffer[user_id] = entry
            timer = threading.Timer(BATCH_WINDOW_SEC, _dispatch_batch,
                                    args=(user_id,))
            entry["timer"] = timer
            timer.start()
        entry["photos"].append({"msg_id": msg_id,
                                 "reply_token": reply_token})
        # 收滿就提前開跑，不用等窗口
        if len(entry["photos"]) >= BATCH_MAX:
            try:
                entry["timer"].cancel()
            except Exception:
                pass
            _dispatch_batch(user_id)


def _dispatch_batch(user_id: str) -> None:
    with _batch_lock:
        entry = _batch_buffer.pop(user_id, None)
    if not entry or not entry["photos"]:
        return
    photos = entry["photos"]
    reply_token = entry["reply_token"]
    n = len(photos)

    if n == 1:
        ack = "收到！攝影眼正在評析與智慧修圖，約需 30-90 秒 👀"
    else:
        ack = (f"收到 {n} 張 📸 批次處理中（約 {min(n * 40, 300)} 秒），"
               f"一次回覆省額度 👀")
    reply_text(reply_token, ack)

    import threading as _th
    _th.Thread(target=_run_batch, args=(user_id, reply_token, photos),
               daemon=True).start()


def _run_batch(user_id: str, reply_token: str, photos: list) -> None:
    """批次執行：逐張跑管線 → 組合一次回覆。"""
    n = len(photos)
    lines = []
    image_urls = []
    for i, ph in enumerate(photos):
        try:
            res = process_photo(user_id, ph["msg_id"])
        except Exception as e:
            res = {"failed": f"處理異常: {e}"}
        if res.get("failed"):
            tag = f"{_CIRCLED[i]} " if n > 1 else ""
            lines.append(f"{tag}❌ {res['failed']}")
            continue
        if n == 1:
            lines.append(res["text"])
        else:
            lines.append(f"{_CIRCLED[i]} {res['compact']}")
        if res.get("image_url"):
            image_urls.append(res["image_url"])
            # 單張時第二張重構版緊接第一張（Muse #194）；多張批次只回第一張避免超限
            if n == 1 and res.get("recon_url"):
                image_urls.append(res["recon_url"])

    if n == 1:
        text = lines[0] if lines else "處理失敗"
    else:
        text = "📸 批次結果\n" + "\n".join(lines)

    send_batch(user_id, reply_token, text, image_urls)


def send_batch(user_id: str, reply_token: str, text: str,
               image_urls: list) -> None:
    """一次送出：text + 最多 4 張圖用 reply，超過的用 push 補。"""
    first_chunk = [{"type": "text", "text": text}] + [
        {"type": "image", "originalContentUrl": u, "previewImageUrl": u}
        for u in image_urls[:4]]
    try:
        r = requests.post(
            f"{LINE_API}/message/reply", headers=line_headers(),
            json={"replyToken": reply_token, "messages": first_chunk},
            timeout=15)
        if r.status_code == 200:
            _log(f"批次回覆送出 ✅（{len(first_chunk)} 則）")
            if len(image_urls) > 4:
                _push_images(user_id, image_urls[4:])
            return
        _log(f"批次 reply 失敗 {r.status_code}: {r.text[:150]} → 改 push")
    except requests.RequestException as e:
        _log(f"批次 reply 例外: {e} → 改 push")
    # reply 過期 → 全部用 push
    all_msgs = [{"type": "text", "text": text}] + [
        {"type": "image", "originalContentUrl": u, "previewImageUrl": u}
        for u in image_urls]
    for i in range(0, len(all_msgs), 5):
        try:
            r = requests.post(
                f"{LINE_API}/message/push", headers=line_headers(),
                json={"to": user_id, "messages": all_msgs[i:i + 5]},
                timeout=15)
            _log(f"push {i//5}: {r.status_code}")
        except requests.RequestException as e:
            _log(f"push 例外: {e}")


def _push_images(user_id: str, urls: list) -> None:
    msgs = [{"type": "image", "originalContentUrl": u, "previewImageUrl": u}
            for u in urls]
    for i in range(0, len(msgs), 5):
        try:
            requests.post(f"{LINE_API}/message/push", headers=line_headers(),
                          json={"to": user_id, "messages": msgs[i:i + 5]},
                          timeout=15)
        except requests.RequestException:
            pass


@app.post("/webhook")
@app.post("/callback")
async def callback(request: Request, background: BackgroundTasks):
    body = await request.body()
    sig = request.headers.get("X-Line-Signature", "")
    global _seen_base_url
    host = (request.headers.get("x-forwarded-host") or request.headers.get("host") or "").strip()
    if host and not host.startswith(("localhost", "127.")) and not PUBLIC_BASE:
        _seen_base_url = f"https://{host}" 

    _sig_ok = True
    if CHANNEL_SECRET:
        # LINE 的 X-Line-Signature 是 Base64(HMAC-SHA256(secret, body))
        expected = base64.b64encode(
            hmac.new(CHANNEL_SECRET.encode(), body, hashlib.sha256).digest()
        ).decode()
        # hmac.compare_digest 吃 bytes
        if not hmac.compare_digest(expected.encode(), sig.encode()):
            _sig_ok = False
            # ---- 診斷：簽章失敗時記下 destination，找出請求屬於哪個頻道 ----
            try:
                _b = json.loads(body)
                dest = _b.get("destination", "?")
                ev_types = [e.get("type", "?") for e in _b.get("events", [])][:3]
                print(f"[攝影眼] 簽章不符 403 — destination={dest} events={ev_types} "
                      f"sig_recv={sig[:12]}… body={len(body)}B", flush=True)
            except Exception:
                pass
            return JSONResponse({"error": "bad signature"}, status_code=403)

    try:
        events = json.loads(body).get("events", [])
    except json.JSONDecodeError:
        return JSONResponse({"error": "bad body"}, status_code=400)

    for ev in events:
        etype = ev.get("type", "")
        reply_token = ev.get("replyToken", "")
        source = ev.get("source", {}) or {}
        user_id = source.get("userId", "") or ""
        msg = ev.get("message", {}) or {}
        msg_id = msg.get("id", "") or ev.get("webhookEventId", str(uuid.uuid4()))

        if user_id:
            try:
                (OUT_DIR / "last_user.txt").write_text(user_id, encoding="utf-8")
            except Exception:
                pass

        if etype == "message":
            mtype = msg.get("type", "")
            if mtype == "image" and mark_seen(msg_id):
                _log(f"收到照片事件 msg={msg_id}，排入批次")
                _queue_photo(user_id, reply_token, msg_id)
            elif mtype == "text" and mark_seen(msg_id):
                text = msg.get("text", "") or ""
                _log(f"收到文字回饋: {text[:200]}")
                record_feedback(user_id, text)
                reply_text(reply_token,
                           "收到你的回饋 📝 AI 師傅會盡快調整，改好馬上回報！")
        elif etype == "follow":
            _log(f"新好友加入: {user_id[:10]}…")
            reply_text(reply_token, WELCOME_TEXT)

    return JSONResponse({"ok": True})


WELCOME_TEXT = (
    "嗨！我是攝影眼 👀\n"
    "把照片傳給我，我會：\n"
    "1️⃣ 大眾審美評分（0-100）\n"
    "2️⃣ 自動清場（路人車輛雜物）＋裁切＋大眾風修圖\n"
    "3️⃣ 回傳評分對比＋修好的照片 ✨\n"
    "💡 一次可以連傳多張，批次處理一次回覆，省免費額度！"
)

HELP_TEXT = (
    "📷 直接傳照片給我就對了！\n"
    "評分 → 清場 → 裁切 → 修圖 → 回傳。\n"
    "💡 一次傳多張可以批次處理（省 LINE 免費額度）。"
)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=PORT)
