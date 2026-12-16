# -*- coding: utf-8 -*-
"""攝影眼 — 雜物移除模組（declutter）v3

管線（依 2026-12-12 診斷規格重寫）：
  1) YOLO11-seg 偵測（yolo11l-seg.pt, conf=0.25, imgsz=1280, retina_masks）
     目標類別：person/backpack/handbag/suitcase/bicycle/car/motorcycle/bus/truck
     全圖 + 2x2 重疊分片（放大2倍）雙偵測，NMS 合併
  2) 分割遮罩合併 → 膨脹 ~圖寬1.5% → 人物腳下往下延伸 bbox 高度 15%（蓋影子）
  3) 修復：SDXL inpainting（diffusers/stable-diffusion-xl-1.0-inpainting-0.1,
     fp16, strength=0.92, guidance=7, 30 步）優先，LaMa 後備。
     裁切遮罩範圍 +10% context、縮放長邊 1024、修完羽化貼回。
  4) 差異檢查：遮罩區內像素差異幾乎為 0 → 視為修復失敗（last_error 記原因），
     不把原圖當成品回傳。
  5) 調色由 bot 的 polish 段落負責（放最後、柔和）。

模型：
  - yolo11l-seg.pt（~53MB，首次使用自動下載）
  - big-lama.pt（~200MB，LaMa 後備）
  - SDXL inpainting 0.1（HuggingFace cache，fp16 約 4.5GB）
"""
from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

# COCO 類別 id → 雜物標籤
CLUTTER_COCO = {
    0: "路人", 1: "自行車", 2: "車輛", 3: "機車", 5: "公車", 7: "卡車",
    24: "背包", 26: "手提包", 27: "雨傘", 28: "行李箱",
}
# 允許移除的類型（2026-12-12 v3：完整清單=diag 同步，含 umbrella）
ALLOW_KEYS = ["person", "car", "bus", "truck", "bicycle", "motorcycle",
              "backpack", "handbag", "umbrella", "suitcase"]
_TYPE_TO_COCO = {
    "person": 0, "bicycle": 1, "car": 2, "motorcycle": 3,
    "bus": 5, "truck": 7,
    "backpack": 24, "handbag": 26, "umbrella": 27, "suitcase": 28,
}

# --- 偵測設定（2026-12-12 診斷規格）---
YOLO_WEIGHTS = "yolo11l-seg.pt"
YOLO_CONF = 0.25
YOLO_IMGSZ = 1280
# 分片偵測：2x2 重疊切片各放大 2 倍——邊緣半截/遠處小目標也能被看到
TILE_OVERLAP = 0.55

# --- 遮罩設定（2026-12-12 v6：遮罩只來自目標分割，膨脹 0.5% 圖寬）---
MASK_DILATE_W_PCT = 0.015      # 膨脹 ≈ 圖寬 1.5%（1080px 下 12-20px，Muse 2026-12-13）
PERSON_SHADOW_EXT = 0.85       # 影子/倒影偵測最大向下搜尋（bbox 高 85%，逐像素只蓋實際暗處；ig87 黃板長影尖端修正）
SHADOW_Luma_MARGIN = 0.82      # 像素亮度 < 參考路面×0.82 → 視為影子/倒影
MASK_RATIO_MIN = 0.0005        # <0.05% 才算遮罩異常（遠處小人群也要能修）
MASK_RATIO_MAX = 0.40          # 遮罩 sanity 上限（超過分區切條）
BATCH_MASK_RATIO_CAP = 0.08    # 單塊上限 8%（Muse 2026-12-13）：超過分區逐塊修，防幻覺車輛/怪物

# --- 修復設定（規格）---
SDXL_MODEL_ID = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
SDXL_STRENGTH = 0.98           # Muse 2026-12-13：0.85-1.0 高強度防鬼影（半透明殘影主因是強度不足）
SDXL_GUIDANCE = 4.0            # Muse v9：cfg<=4（高 cfg 會幻覺新物件）
SDXL_STEPS = 30
INPAINT_CONTEXT_PAD = 0.85    # 裁切時四周多留 85% context（Muse 19:11：裁切區至少一半真背景，防重建人形）
INPAINT_LONG_EDGE = 1024      # 裁切區縮放長邊
BRIGHT_MATCH_MIN_AREA = 0.002  # 亮度一致性檢查：只對 ≥0.2% 畫面的修補區做
BRIGHT_MATCH_TOL = 0.10       # 修補區比周圍暗超過 10% → 對齊周圍亮度/色溫再貼回
DIFF_GUARD_MIN = 3.0           # 遮罩內平均像素差 < 3 → 視為沒修到，報錯
GHOST_STRENGTH = 0.98          # 鬼影重修強度（半透明人形 → 高強度+同遮罩重畫）
NIGHT_LUMA = 70.0              # 裁切區平均亮度 < 此值 → 夜景 prompt/negative

# Muse v9：prompt 只許 empty background + 同材質光線延續（禁止任何新物件描述）
_SDXL_PROMPT = (
    "empty background, same texture and lighting as surroundings, "
    "photorealistic, seamless material continuation"
)
_SDXL_NEGATIVE = (
    "planet, moon, building, shed, brick, patio, cypress, table, chair, "
    "sheet, bucket, pot, person, people, vehicle, car, motorcycle, bicycle, "
    "scooter, creature, license plate, sign, signboard, text, furniture, "
    "frame, umbrella, object, blurry, deformed, watermark, ghost, low quality"
)
_NIGHT_PROMPT = (
    "empty dark night background, same darkness and lighting as surroundings, "
    "photorealistic, seamless continuation"
)
_NIGHT_NEGATIVE_EXTRA = "road, ramp, sign text, daytime, bright surface, lit billboard"

# --- 安全上限（2026-12-12 v4：密集人群可清更多 + 分區多次 inpainting）---
MAX_SINGLE_BOX_RATIO = 0.20    # 單一物件框上限（過大=可能是主體）
MAX_PERSON_REMOVE = 2          # 保守模式：非人像但也沒明確說要清人時
MAX_PERSON_REMOVE_DISTRACTING = 24  # 明確「路人干擾主體」：密集街景可清更多人（分批處理）
MAX_OBJECT_REMOVE = 8
MIN_BOX_AREA_RATIO = 0.0012
MIN_BOX_DIM_PX = 18

# 手持物第二輪低門檻偵測（雨傘/背包常被人物遮住，conf 0.25 抓不到）
# 積極模式放寬的人物下限（遠處小人也要清；LaMa 處理小塊不留痕）
AGGR_MIN_AREA = 0.00012         # ~0.012%（遠處河岸/船上小人也要進遮罩）
AGGR_MIN_DIM = 8

HANDHELD_CLASSES = ("umbrella", "backpack", "handbag", "suitcase")
HANDHELD_CONF = 0.15

_SD_RETRY_SECS = 300           # SDXL 載入失敗後 5 分鐘可重試（不再永久退 LaMa）
_LATER_PASS_CONF = 0.18        # declutter_full 第 2+ 輪偵測門檻（抓殘留）

_sd_fail_ts = 0.0

_yolo = None
_lama = None
_sdxl_pipe = None
_load_lock = None

# 最近一次失敗原因（bot 端可讀取顯示給用戶，不無聲吞掉）
last_error = ""

# 本輪實際修補遮罩（bot/驗收端讀取存檔——之前存「全圖差異圖」誤導量測）
last_masks: list = []
ghost_repairs = 0  # 鬼影重修次數（declutter_full 開頭歸零）
last_protected: list = []  # 主體保護範圍（驗收回報用）
protect_masks_px: list = []  # 受保護主體的實際分割遮罩（驗收量測用；密集人群只含前景主體）

# 2026-12-14 09:00 Muse：臉部零容忍。呼叫端（ig_batch）設定受保護人物的臉部框
# （全圖像素座標 x1,y1,x2,y2）；任何修補遮罩在 dilation 後都不得侵入，重疊即扣除。
face_boxes: list = []

# 2026-12-14 09:00 Muse：主體保護 bbox（像素座標）。呼叫端設定後，任何遮罩都必須
# 扣除「bbox 外擴 20px」，且修復目標若幾乎落在保護框內一律不處理。
protect_boxes_px: list = []


def _dlog(msg: str) -> None:
    """declutter 內部紀錄：print（進 uvicorn stdout）+ UTF-8 寫 logs/declutter.log。

    2026-12-12：run.ps1 的 Tee-Object 會把 stdout 寫成 UTF-16 mojibake，
    額外落一份純 UTF-8 檔供驗收時直接 grep。
    """
    try:
        print(f"[declutter] {msg}", flush=True)
    except Exception:
        pass
    try:
        from pathlib import Path as _P
        log_dir = _P(__file__).resolve().parent / "logs"
        log_dir.mkdir(exist_ok=True)
        import datetime as _dt
        with open(log_dir / "declutter.log", "a", encoding="utf-8") as f:
            f.write(f"[{_dt.datetime.now().strftime('%m-%d %H:%M:%S')}] {msg}\n")
    except Exception:
        pass


def _apply_face_protection(mask: np.ndarray, h: int, w: int, where: str) -> tuple[np.ndarray, int]:
    """Muse 2026-12-14：臉部零容忍。

    受保護人物的臉部框（face_boxes）不允許任何修補遮罩侵入；重疊像素一律扣除。
    回傳 (mask, 重疊像素數)。
    """
    if not face_boxes:
        return mask, 0
    fb_all = np.zeros((h, w), np.uint8)
    for fb in face_boxes:
        if fb is None or len(fb) < 4:
            continue
        x1 = max(0, int(fb[0])); y1 = max(0, int(fb[1]))
        x2 = min(w, int(round(fb[2]))); y2 = min(h, int(round(fb[3])))
        if x2 <= x1 or y2 <= y1:
            continue
        fb_all[y1:y2, x1:x2] = 255
    if fb_all.sum() == 0:
        return mask, 0
    ov = int(((mask > 0) & (fb_all > 0)).sum())
    if ov:
        mask = mask.copy()
        mask[fb_all > 0] = 0
        _dlog(f"臉部零容忍（{where}）：遮罩與臉重疊 {ov}px，已全部扣除")
    return mask, ov


def _box_inter_frac(a, b) -> float:
    """交集 / a 面積（判斷偵測框是否幾乎落在保護框內）。"""
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = (a[2] - a[0]) * (a[3] - a[1])
    return inter / (aa + 1e-9)


def _apply_protect_boxes(mask: np.ndarray, h: int, w: int, where: str) -> tuple[np.ndarray, int]:
    """Muse 2026-12-14：主體 bbox 外擴 20px 從遮罩扣除（dilation 之後執行）。"""
    if not protect_boxes_px:
        return mask, 0
    pad = max(10, int(w * 20.0 / 1080.0))
    before = int((mask > 0).sum())
    mask = mask.copy()
    for pb in protect_boxes_px:
        if pb is None or len(pb) < 4:
            continue
        x1 = max(0, int(pb[0]) - pad); y1 = max(0, int(pb[1]) - pad)
        x2 = min(w, int(round(pb[2])) + pad); y2 = min(h, int(round(pb[3])) + pad)
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 0
    after = int((mask > 0).sum())
    removed = before - after
    if removed:
        _dlog(f"主體保護（{where}）：bbox 外擴 {pad}px 扣除 {removed}px")
    return mask, removed


def _load_lock_get():
    global _load_lock
    import threading
    if _load_lock is None:
        _load_lock = threading.Lock()
    return _load_lock


def _get_models():
    """lazy 載入 YOLO / LaMa（首次呼叫會下載/載入模型，之後駐留）。"""
    global _yolo, _lama
    with _load_lock_get():
        if _yolo is None:
            from ultralytics import YOLO
            _yolo = YOLO(YOLO_WEIGHTS)
        if _lama is None:
            import os as _os
            lama_candidates = [
                Path.home() / ".venvs" / "photography-eye-ai" / "models" / "big-lama.pt",
                Path(__file__).resolve().parent / "big-lama.pt",
            ]
            lama_path = None
            for c in lama_candidates:
                try:
                    if c.exists() and str(c).isascii():
                        lama_path = c
                        break
                except Exception:
                    continue
            if lama_path is not None:
                _os.environ["LAMA_MODEL"] = str(lama_path)
            try:
                from simple_lama_inpainting import SimpleLama
                _lama = SimpleLama()
            except Exception:
                _lama = None  # 沒權重時優雅降級
        return _yolo, _lama


def _get_sdxl_pipe():
    """lazy 載入 SDXL inpainting（fp16）。載入失敗 → 5 分鐘後可重試。"""
    global _sdxl_pipe, _sd_fail_ts
    with _load_lock_get():
        if _sdxl_pipe is False:
            if time.time() - _sd_fail_ts > _SD_RETRY_SECS:
                _dlog("SDXL 失敗標記超過 5 分鐘 → 重試載入")
                _sdxl_pipe = None
            else:
                return None
        if _sdxl_pipe is None:
            try:
                import torch
                from diffusers import StableDiffusionXLInpaintPipeline
                dtype = torch.float16 if torch.cuda.is_available() else torch.float32
                pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
                    SDXL_MODEL_ID, torch_dtype=dtype,
                )
                if torch.cuda.is_available():
                    try:
                        pipe.enable_model_cpu_offload()
                    except Exception:
                        pipe = pipe.to("cuda")
                    try:
                        pipe.enable_attention_slicing()
                    except Exception:
                        pass
                    try:
                        pipe.vae.enable_tiling()
                        pipe.vae.enable_slicing()
                    except Exception:
                        pass
                else:
                    pipe = pipe.to("cpu")
                _sdxl_pipe = pipe
            except Exception as e:
                _dlog(f"SDXL 載入失敗（{e}），5 分鐘內退回 LaMa")
                _sdxl_pipe = False  # 標記失敗（限時重試）
                _sd_fail_ts = time.time()
        return None if _sdxl_pipe is False else _sdxl_pipe


def _unload_ollama():
    """修復前請 ollama 釋放 VRAM（SDXL fp16 與 7B VLM 不能同時塞 12GB）。

    注意：不能用「空 prompt + keep_alive=0」的 generate 請求 — 那會叫 ollama
    載入模型空跑生成（可達數分鐘）。改用 `ollama stop <model>` CLI。
    """
    try:
        import subprocess
        subprocess.run(["ollama", "stop", "qwen2.5vl:7b"],
                       capture_output=True, timeout=15)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# 1) 偵測
# ---------------------------------------------------------------------------

def _collect_dets(results, offset, scale, full_shape) -> list[dict]:
    """收偵測結果（含分割遮罩，映射回全圖座標）。"""
    H, W = full_shape
    out = []
    for r in results:
        if r.boxes is None:
            continue
        n = len(r.boxes)
        masks = None
        if r.masks is not None and getattr(r.masks, "data", None) is not None:
            md = r.masks.data.cpu().numpy()
            if md.shape[0] == n:
                masks = md
        for i in range(n):
            x1, y1, x2, y2 = r.boxes.xyxy[i].tolist()
            cls = int(r.boxes.cls[i].item())
            cf = float(r.boxes.conf[i].item())
            m = None
            if masks is not None:
                mi = (masks[i] * 255).astype(np.uint8)
                ih, iw = mi.shape[:2]
                if scale != 1.0:
                    # 分片：輸入是放大後的 tile（iw x ih）→ 縮回原 tile 大小再貼回全圖
                    tw, th = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
                    mi = cv2.resize(mi, (tw, th), interpolation=cv2.INTER_NEAREST)
                    canvas = np.zeros((H, W), dtype=np.uint8)
                    canvas[offset[1]:offset[1] + th, offset[0]:offset[0] + tw] = mi
                    m = canvas
                else:
                    m = mi if (ih == H and iw == W) else cv2.resize(
                        mi, (W, H), interpolation=cv2.INTER_NEAREST)
            out.append({
                # tile 是放大 2 倍後預測：原座標 = 預測座標 * scale + offset
                "box": [x1 * scale + offset[0], y1 * scale + offset[1],
                        x2 * scale + offset[0], y2 * scale + offset[1]],
                "cls": cls,
                "label": CLUTTER_COCO.get(cls, "?"),
                "conf": cf,
                "mask": m,
            })
    return out


def _nms(items: list[dict], iou_thr: float = 0.40) -> list[dict]:
    """簡易 NMS：同類重疊 → 留高信心（遮罩也留高信心那個的）。"""
    if not items:
        return []
    items = sorted(items, key=lambda d: -d["conf"])
    kept: list[dict] = []
    for it in items:
        ok = True
        bx = it["box"]
        for k in kept:
            if k["cls"] != it["cls"]:
                continue
            ky = k["box"]
            ix1 = max(bx[0], ky[0]); iy1 = max(bx[1], ky[1])
            ix2 = min(bx[2], ky[2]); iy2 = min(bx[3], ky[3])
            iw = max(0.0, ix2 - ix1); ih = max(0.0, iy2 - iy1)
            inter = iw * ih
            a1 = (bx[2] - bx[0]) * (bx[3] - bx[1])
            a2 = (ky[2] - ky[0]) * (ky[3] - ky[1])
            if inter / (a1 + a2 - inter + 1e-9) > iou_thr:
                ok = False
                break
        if ok:
            kept.append(it)
    return kept


def find_clutter(bgr: np.ndarray, allowed_types: list[str],
                 conf: float = YOLO_CONF, tiles: bool = True) -> list[dict]:
    """偵測畫面中屬於 allowed_types 的雜物。

    回傳 [{box, label, cls, conf, mask}]，mask 為全圖座標的 uint8 分割遮罩。
    全圖 conf=0.25 + 2x2 重疊分片（放大2倍）雙偵測 → NMS 合併。
    """
    global last_error
    yolo, _ = _get_models()
    coco_ids = [_TYPE_TO_COCO[t] for t in allowed_types if t in _TYPE_TO_COCO]
    if not coco_ids:
        return []

    H, W = bgr.shape[:2]
    # ultralytics 的 ndarray 輸入預期 RGB；本模組對外收 BGR（轉換在這裡做）
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    found = _collect_dets(
        yolo.predict(rgb, classes=coco_ids, conf=conf,
                     imgsz=YOLO_IMGSZ, retina_masks=True, verbose=False),
        (0, 0), 1.0, (H, W))

    if tiles and min(H, W) >= 480:
        tw, th = int(W * TILE_OVERLAP), int(H * TILE_OVERLAP)
        _tile_i = 0
        for y0 in (0, H - th):
            for x0 in (0, W - tw):
                tile = bgr[y0:y0 + th, x0:x0 + tw]
                thh, tww = tile.shape[:2]
                tile_up = cv2.resize(tile, (tww * 2, thh * 2),
                                     interpolation=cv2.INTER_LINEAR)
                tile_up = cv2.cvtColor(tile_up, cv2.COLOR_BGR2RGB)
                _tdets = _collect_dets(
                    yolo.predict(tile_up, classes=coco_ids, conf=conf,
                                 imgsz=YOLO_IMGSZ, retina_masks=True, verbose=False),
                    (x0, y0), 0.5, (H, W))
                _dlog(f"分片偵測 tile{_tile_i}(x{x0},y{y0}): {len(_tdets)} 項")
                _tile_i += 1
                found += _tdets

    # 3x3 切圖一律加跑（Muse v11 #3：遠景小人/車輛靠 3 倍放大；逐片 log）
    if tiles and min(H, W) >= 480:
        tw3, th3 = int(W * 0.45), int(H * 0.45)
        _ti = 0
        for y0 in (0, int(H * 0.275), H - th3):
            for x0 in (0, int(W * 0.275), W - tw3):
                tile = bgr[y0:y0 + th3, x0:x0 + tw3]
                thh, tww = tile.shape[:2]
                tile_up = cv2.resize(tile, (tww * 3, thh * 3),
                                     interpolation=cv2.INTER_LINEAR)
                tile_up = cv2.cvtColor(tile_up, cv2.COLOR_BGR2RGB)
                _td = _collect_dets(
                    yolo.predict(tile_up, classes=coco_ids, conf=conf,
                                 imgsz=YOLO_IMGSZ, retina_masks=True, verbose=False),
                    (x0, y0), 1 / 3.0, (H, W))
                _dlog(f"分片偵測 3x3 tile{_ti}(x{x0},y{y0}): {len(_td)} 項")
                _ti += 1
                found += _td

    # 手持物第二輪低門檻偵測（雨傘/背包常被人物遮住 → 0.25 抓不到）
    hh_ids = [_TYPE_TO_COCO[t] for t in HANDHELD_CLASSES
              if t in _TYPE_TO_COCO and t in allowed_types]
    if hh_ids:
        found += _collect_dets(
            yolo.predict(rgb, classes=hh_ids, conf=HANDHELD_CONF,
                         imgsz=YOLO_IMGSZ, retina_masks=True, verbose=False),
            (0, 0), 1.0, (H, W))

    # 車輛第二輪低門檻（Muse v9 #3：前景大車必須進遮罩，ig09 教訓）
    veh_ids = [_TYPE_TO_COCO[t] for t in ("car", "truck", "bus", "motorcycle")
               if t in allowed_types]
    if veh_ids and conf > 0.15:
        found += _collect_dets(
            yolo.predict(rgb, classes=veh_ids, conf=0.15,
                         imgsz=YOLO_IMGSZ, retina_masks=True, verbose=False),
            (0, 0), 1.0, (H, W))

    found = _nms(found)
    return found


def _filter_removable(found: list[dict], shape: tuple,
                      max_ratio: float = MAX_SINGLE_BOX_RATIO,
                      min_area: float = MIN_BOX_AREA_RATIO,
                      min_dim: int = MIN_BOX_DIM_PX) -> list[dict]:
    """過濾不適合 inpaint 的框：太大（主體風險）、太小（無感卻留痕）、貼滿畫幅。

    2026-12-12 v4：積極模式放寬 min_area/min_dim（抓遠處小人）。
    """
    h, w = shape[:2]
    area_total = float(h * w)
    kept = []
    for it in found:
        x1, y1, x2, y2 = it["box"]
        bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
        area = bw * bh
        if area > area_total * max_ratio:
            continue
        if area < area_total * min_area:
            continue
        if bw < min_dim or bh < min_dim:
            continue
        if bw > w * 0.85 or bh > h * 0.85:
            continue
        kept.append(it)
    return kept


# ---------------------------------------------------------------------------
# 2) 遮罩
# ---------------------------------------------------------------------------

def _shadow_strip_mask(bgr: np.ndarray, box: list[float],
                        max_ext: float) -> Optional[np.ndarray]:
    """偵測 box 正下方「實際的影子」像素（比旁邊路面明顯暗才算）。

    2026-12-12 修正：原本固定往下延伸 15% 矩形 → 修復模型把整條矩形重畫成
    一排深灰橢圓暗斑。改成逐像素判斷：只有亮度 < 參考路面×0.82、且與
    box 底部相連的暗區才算影子。
    """
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = box
    ext = int(round((y2 - y1) * max_ext))
    sy1, sy2 = int(round(y2)), min(h, int(round(y2 + ext)))
    if sy2 - sy1 < 3 or x2 - x1 < 3:
        return None
    # 影子可能斜向長出（低角度日光）：搜尋範圍放寬到框寬 ±200%，仍只取與底部相連的暗像素（下方連通篩選把關）
    # ig87：fragment 框寬僅 88px，影子尖端在框右 +138px、向下 +178px（≈1.6 倍框寬 / 0.83 倍框高），±100% 會切斷。
    _bw = max(1.0, x2 - x1)
    sx1, sx2 = max(0, int(x1 - 2.0 * _bw)), min(w, int(x2 + 2.0 * _bw))
    strip = bgr[sy1:sy2, sx1:sx2]
    if strip.size == 0:
        return None
    # 參考亮度：box 左右兩側同高度的路面
    ref_chunks = []
    rw = max(4, int((x2 - x1) * 0.25))
    lx1, lx2 = max(0, int(x1) - rw), max(0, int(x1))
    rx1, rx2 = min(w, int(x2)), min(w, int(x2) + rw)
    if lx2 - lx1 >= 3:
        ref_chunks.append(bgr[sy1:sy2, lx1:lx2].reshape(-1, 3))
    if rx2 - rx1 >= 3:
        ref_chunks.append(bgr[sy1:sy2, rx1:rx2].reshape(-1, 3))
    if not ref_chunks:
        return None
    ref = np.concatenate(ref_chunks, axis=0)
    ref_l = float(cv2.cvtColor(ref.reshape(-1, 1, 3).astype(np.uint8),
                              cv2.COLOR_BGR2LAB)[:, 0, 0].mean())
    if ref_l < 12:
        return None  # 旁邊本來就全黑（室內/夜景）→ 無從判斷影子
    strip_l = cv2.cvtColor(strip, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    dark = ((strip_l < ref_l * SHADOW_Luma_MARGIN).astype(np.uint8)) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
    out = np.zeros_like(dark)
    # 只保留「在 box 底部 x 範圍內頂到 strip 頂端」的暗區——影子是從腳下長出來的；
    # 搜尋範圍放寬後，旁邊三角錐/欄杆的影子也會頂到 strip 頂端，必須以 x 範圍把關（ig87 複驗）。
    _ix1 = max(0, int(x1 - sx1) - 10); _ix2 = min(dark.shape[1], int(x2 - sx1) + 10)
    _top_labels = set(int(v) for v in np.unique(labels[:3, _ix1:_ix2]) if v > 0)
    for i in range(1, n):
        if i in _top_labels:
            out[labels == i] = 255
    # 鏈式接續（ig87 黃板長影）：影子遠端常被板縫亮線/半影切斷成獨立暗塊。
    # 把與已選影子相距 gap 內的暗連通塊一併納入（仍只取實際暗像素），重複至穩定。
    if out.max() > 0:
        _gap = int(min(35, max(11, round(_bw * 0.25))))
        if _gap % 2 == 0:
            _gap += 1
        for _ in range(3):
            _dil = cv2.dilate(out, np.ones((_gap, _gap), np.uint8))
            _hit = [int(v) for v in np.unique(labels[_dil > 0]) if v > 0]
            _added = False
            for _i in _hit:
                _comp = (labels == _i)
                if not (out[_comp] > 0).any():
                    out[_comp] = 255
                    _added = True
            if not _added:
                break
    if out.max() == 0:
        return None
    canvas = np.zeros((h, w), dtype=np.uint8)
    canvas[sy1:sy2, sx1:sx2] = out
    return canvas


def build_mask(bgr: np.ndarray, found_items: list[dict],
               dilate_w_pct: float = MASK_DILATE_W_PCT,
               person_shadow: float = PERSON_SHADOW_EXT) -> np.ndarray:
    """合併分割遮罩 → 膨脹 ~圖寬 1.5% → 腳下只加「實際影子」像素（非矩形）。"""
    h, w = bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for f in found_items:
        m = f.get("mask")
        if m is not None and m.shape[:2] == (h, w):
            mask = np.maximum(mask, m)
        else:
            # 沒有分割遮罩時退回框填充（寧可修補範圍稍大）
            x1, y1, x2, y2 = [int(max(0, v)) for v in f["box"]]
            x2, y2 = min(x2, w), min(y2, h)
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = 255
        # 影子：只蓋「實際比旁邊路面暗」的連通暗區（避免修出一排橢圓暗斑）
        sm = _shadow_strip_mask(bgr, f["box"], person_shadow)
        if sm is not None:
            mask = np.maximum(mask, sm)
    # 膨脹：kernel ≈ 圖寬 1.5%（規格 1-2%）
    k = max(3, int(round(w * dilate_w_pct)))
    if k % 2 == 0:
        k += 1
    mask = cv2.dilate(mask, np.ones((k, k), np.uint8), iterations=1)
    return mask


def cv2_dilate(mask: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    return cv2.dilate(mask, kernel, iterations=1)


def _mask_union_rects(shape: tuple, boxes: list[list[float]]) -> np.ndarray:
    m = np.zeros(shape[:2], dtype=np.uint8)
    for bx in boxes:
        x1, y1, x2, y2 = [int(v) for v in bx]
        m[max(0, y1):max(1, y2), max(0, x1):max(1, x2)] = 255
    return m


def _expand_box_ground(bx: list[float], shape: tuple,
                       down: float = 0.15, side: float = 0.05, up: float = 0.05) -> list[float]:
    """把偵測框往四周小擴——特別是向下（抓投影）。"""
    h, w = shape[:2]
    x1, y1, x2, y2 = bx
    bw, bh = x2 - x1, y2 - y1
    ex1 = max(0.0, x1 - bw * side)
    ex2 = min(float(w), x2 + bw * side)
    ey1 = max(0.0, y1 - bh * up)
    ey2 = min(float(h), y2 + bh * down)
    return [ex1, ey1, ex2, ey2]


# ---------------------------------------------------------------------------
# 3) 修復（裁切 +10% context → 長邊 1024 → SDXL/LaMa → 羽化貼回）
# ---------------------------------------------------------------------------

def _match_region_brightness(bgr: np.ndarray, merged: np.ndarray,
                             mask: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """貼回後亮度一致性檢查（2026-12-12 暗斑修正）。

    對每個 ≥0.2% 畫面的修補連通域：若平均亮度比「周圍環形區域」暗超過 10%，
    用周圍環的 LAB 統計做亮度/色溫平移（色彩轉移）再貼回。
    只處理「偏暗」的方向（偏亮通常是合理高光，不動）。
    """
    h, w = bgr.shape[:2]
    notes: list[str] = []
    area_total = float(h * w)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8))
    all_mask = (mask > 0).astype(np.uint8)
    out = merged
    for i in range(1, n):
        area = float(stats[i, cv2.CC_STAT_AREA])
        if area < area_total * BRIGHT_MATCH_MIN_AREA:
            continue
        comp = (labels == i).astype(np.uint8)
        ring_w = max(12, int(np.sqrt(area) * 0.6))
        ring = cv2.dilate(comp, np.ones((ring_w, ring_w), np.uint8))
        ring = (ring > 0) & (all_mask == 0)  # 環取原圖側、不含任何修補區
        if ring.sum() < 50:
            continue
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
        L_c = float(lab[:, :, 0][comp > 0].mean())
        L_r = float(lab[:, :, 0][ring].mean())
        if L_r < 15:
            continue  # 周圍本來就極暗，無從對齊
        if (L_r - L_c) / L_r <= BRIGHT_MATCH_TOL:
            continue  # 沒有暗超過 10% → 不動
        a_c = float(lab[:, :, 1][comp > 0].mean())
        b_c = float(lab[:, :, 2][comp > 0].mean())
        a_r = float(lab[:, :, 1][ring].mean())
        b_r = float(lab[:, :, 2][ring].mean())
        lab[:, :, 0] = np.clip(lab[:, :, 0] + (L_r - L_c), 0, 255)
        lab[:, :, 1] = np.clip(lab[:, :, 1] + (a_r - a_c) * 0.5, 0, 255)
        lab[:, :, 2] = np.clip(lab[:, :, 2] + (b_r - b_c) * 0.5, 0, 255)
        corrected = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8),
                                 cv2.COLOR_LAB2BGR)
        # 硬覆蓋：只在二值修補域內套用亮度修正（禁止 alpha 混合）
        _sel = comp > 0
        out[_sel] = corrected[_sel]
        notes.append(
            f"修補域 #{i} 偏暗 {((L_r-L_c)/L_r)*100:.0f}% → 已對齊周圍"
            f"（L {L_c:.0f}→{L_r:.0f}）")
    return out, notes


def _inpaint_region(bgr: np.ndarray, mask: np.ndarray,
                    backend: str = "sdxl",
                    strength: float = SDXL_STRENGTH,
                    subject_bbox=None) -> Optional[np.ndarray]:
    """遮罩區域修復（Muse 補丁版）：二值遮罩 → 原解析度修復 → hard_paste 硬覆蓋貼回
    → 遮罩區像素差自檢（<8 = 幾乎沒修到 → 備援後端重修一次）。

    subject_bbox：(x0,y0,x1,y1) 像素主體框，經 protect_subject 從遮罩扣除。
    夜景自動切換夜景 prompt/negative；strength 供鬼影重修提高。
    """
    from hard_paste_patch import hard_paste, protect_subject, binarize_mask
    h, w = bgr.shape[:2]
    mask = binarize_mask(mask)
    # subject_bbox 可為單一框或框清單（Muse 19:11：ig06 必須同時保護兩位前景人物）
    if subject_bbox is None:
        _subj_boxes = []
    elif isinstance(subject_bbox, (list, tuple)) and subject_bbox \
            and isinstance(subject_bbox[0], (list, tuple)):
        _subj_boxes = list(subject_bbox)
    else:
        _subj_boxes = [subject_bbox]
    _spad = max(20, int(w * 40.0 / 1080.0))  # 1080 基準 40px，至少 20px
    for _sb in _subj_boxes:
        if _sb is None:
            continue
        mask = protect_subject(mask, _sb, pad=_spad)
    if _subj_boxes:
        _dlog(f"主體保護（貼回層）：{len(_subj_boxes)} 框外擴 {_spad}px "
              f"{[[int(v) for v in _b] for _b in _subj_boxes]}")
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    cw, ch = x2 - x1, y2 - y1
    pad = INPAINT_CONTEXT_PAD
    cx1 = max(0, int(x1 - cw * pad)); cy1 = max(0, int(y1 - ch * pad))
    cx2 = min(w, int(x2 + 1 + cw * pad)); cy2 = min(h, int(y2 + 1 + ch * pad))
    crop = bgr[cy1:cy2, cx1:cx2]
    cmask = mask[cy1:cy2, cx1:cx2]

    _lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    is_night = float(_lab[:, :, 0].mean()) < NIGHT_LUMA
    prompt = _NIGHT_PROMPT if is_night else _SDXL_PROMPT
    negative = (_SDXL_NEGATIVE + ", " + _NIGHT_NEGATIVE_EXTRA) if is_night \
        else _SDXL_NEGATIVE

    def _attempt(be):
        _cap = 2048.0 if be == "lama" else float(INPAINT_LONG_EDGE)
        s = min(1.0, _cap / float(max(crop.shape[0], crop.shape[1])))
        if be == "sdxl":
            tw = max(64, int(round(crop.shape[1] * s)) // 8 * 8)
            th = max(64, int(round(crop.shape[0] * s)) // 8 * 8)
        else:
            tw = max(32, int(round(crop.shape[1] * s)))
            th = max(32, int(round(crop.shape[0] * s)))
        crop_r = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_LANCZOS4) \
            if (tw, th) != (crop.shape[1], crop.shape[0]) else crop
        mask_r = cv2.resize(cmask, (tw, th), interpolation=cv2.INTER_NEAREST) \
            if (tw, th) != (crop.shape[1], crop.shape[0]) else cmask
        pil = Image.fromarray(cv2.cvtColor(crop_r, cv2.COLOR_BGR2RGB))
        mpil = Image.fromarray(mask_r).convert("L")
        if be == "sdxl":
            pipe = _get_sdxl_pipe()
            if pipe is None:
                return None
            _unload_ollama()
            try:
                result = pipe(
                    prompt=prompt, negative_prompt=negative,
                    image=pil, mask_image=mpil,
                    strength=strength, guidance_scale=SDXL_GUIDANCE,
                    num_inference_steps=SDXL_STEPS,
                ).images[0]
            except Exception:
                return None
        else:
            _, lama = _get_models()
            if lama is None:
                return None
            try:
                result = lama(pil, mpil)
            except Exception:
                return None
        out = cv2.cvtColor(np.asarray(result.convert("RGB")), cv2.COLOR_RGB2BGR)
        if (out.shape[1], out.shape[0]) != (crop.shape[1], crop.shape[0]):
            out = cv2.resize(out, (crop.shape[1], crop.shape[0]),
                             interpolation=cv2.INTER_LANCZOS4)
        return out

    def _paste(out_crop):
        canvas = bgr.copy()
        canvas[cy1:cy2, cx1:cx2] = out_crop
        # hard_paste 回 PIL（唯讀 buffer）→ 複製成可寫 numpy
        merged = np.array(hard_paste(bgr, canvas, mask))
        # 修復痕跡消除（2026-12-16 用戶回報「修復太差」）：硬邊界＋過滑貼片是主要「奇怪」來源。
        # 1) 邊界羽化：遮罩內緣 5px 由原圖漸變到修補圖（遮罩已膨脹，緣環原像素多為背景，不會 resurrection 人影）
        # 2) 噪點匹配：以遮罩外圍環的高頻噪聲 sigma 幫修補區加同量級噪點，讓糊片紋理與周圍一致
        try:
            m_bin = (mask > 0).astype(np.uint8)
            if int(m_bin.sum()) >= 200:
                dist = cv2.distanceTransform(m_bin, cv2.DIST_L2, 5)
                alpha = np.clip(dist / 5.0, 0.0, 1.0)[:, :, None]
                ring = (cv2.dilate(m_bin, np.ones((21, 21), np.uint8)) > 0) & (m_bin == 0)
                if int(ring.sum()) >= 200:
                    blur = cv2.GaussianBlur(bgr, (0, 0), 1.2)
                    hf = bgr.astype(np.float32) - blur.astype(np.float32)
                    sigma = float(hf[ring].std())
                    sigma = min(max(sigma, 0.0), 6.0)
                    if sigma >= 0.8:
                        rng = np.random.default_rng(42)
                        noise = rng.normal(0.0, sigma, merged.shape).astype(np.float32)
                        merged = np.clip(merged.astype(np.float32) + noise * alpha * m_bin[:, :, None],
                                         0, 255).astype(np.uint8)
                # 註（2026-12-16 用戶回報整張變模糊）：曾試 LAB L 低頻場置換抹人影，實測把修補區壓平霧化、整體更糟，已退回；只留羽化＋適量噪點。
                blended = bgr.astype(np.float32) * (1.0 - alpha) + merged.astype(np.float32) * alpha
                merged = merged.copy()
                merged[m_bin > 0] = blended[m_bin > 0].astype(np.uint8)
        except Exception as _pe:
            _dlog(f"貼回羽化/噪點匹配跳過: {_pe}")
        return merged

    out = _attempt(backend)
    if out is None:
        return None
    merged = _paste(out)
    _dlog(f"hard_paste 硬貼回：{int((mask > 0).sum())}px 全覆蓋替換（無 alpha 混合）")

    # 貼回自檢：遮罩區像素差（<8 = 幾乎沒修到，需重修）
    _md = _diff_in_mask(bgr, merged, mask)
    _dlog("遮罩區像素差：%.2f" % _md)
    if _md < 8.0:
        alt = "sdxl" if backend == "lama" else "lama"
        out2 = _attempt(alt)
        if out2 is not None:
            merged2 = _paste(out2)
            _md2 = _diff_in_mask(bgr, merged2, mask)
            if _md2 > _md:
                _dlog("遮罩區差過小 → 以 %s 重修並採用（%.2f→%.2f）" % (alt, _md, _md2))
                merged = merged2
            else:
                _dlog("遮罩區差過小且備援無改善，保留原結果")
        else:
            _dlog("遮罩區差過小且備援後端不可用，保留原結果")

    merged, notes = _match_region_brightness(bgr, merged, mask)
    for nt in notes:
        _dlog(nt)
    return merged


# ---------------------------------------------------------------------------
# 4) 差異檢查
# ---------------------------------------------------------------------------

def _diff_in_mask(bgr: np.ndarray, out: np.ndarray, mask: np.ndarray) -> float:
    """修復前後遮罩內的平均像素差（0-255）。"""
    if out is None or out.shape != bgr.shape:
        return 0.0
    d = np.abs(out.astype(np.float32) - bgr.astype(np.float32)).mean(axis=2)
    sel = d[mask > 0]
    return float(sel.mean()) if sel.size else 0.0


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def _split_mask_batches(mask: np.ndarray, cap: float) -> list[np.ndarray]:
    """遮罩太大時 → 按「相鄰關係」分組，每組 ≤cap 佔比，逐組多次 inpainting。

    2026-12-12 v6（Muse 規格）：單次 >25% 就拆；每次只修一組相鄰物件
    （union-find：連通域中心距離 < 兩域尺寸和 → 同組）。
    單一連通域本身就超標 → 按列切成橫條。
    """
    h, w = mask.shape[:2]
    total = float(h * w)
    binmask = (mask > 0).astype(np.uint8)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(binmask)
    comps = []
    for i in range(1, n):
        area = float(stats[i, cv2.CC_STAT_AREA])
        if area < total * 0.0003:
            continue
        comps.append({
            "id": i, "area": area,
            "cx": stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] / 2.0,
            "cy": stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] / 2.0,
            "hw": stats[i, cv2.CC_STAT_WIDTH] / 2.0,
            "hh": stats[i, cv2.CC_STAT_HEIGHT] / 2.0,
        })
    if not comps:
        return [mask]

    # union-find：相鄰（中心距 < 兩域半寬/半高之和再乘 1.2 鬆弛）→ 同組
    parent = list(range(len(comps)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a in range(len(comps)):
        for b in range(a + 1, len(comps)):
            ca, cb = comps[a], comps[b]
            dx = abs(ca["cx"] - cb["cx"]) - (ca["hw"] + cb["hw"])
            dy = abs(ca["cy"] - cb["cy"]) - (ca["hh"] + cb["hh"])
            if dx < (ca["hw"] + cb["hw"]) * 0.4 and dy < (ca["hh"] + cb["hh"]) * 0.4:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[ra] = rb
    groups: dict[int, list[dict]] = {}
    for idx, comp in enumerate(comps):
        groups.setdefault(find(idx), []).append(comp)

    # 每組建遮罩；組太大 → 按列切橫條；再貪婪装箱到 ≤cap 的批次
    group_masks = []
    for g in groups.values():
        gmask = np.zeros((h, w), np.uint8)
        for comp in g:
            gmask[labels == comp["id"]] = 255
        if (gmask > 0).sum() > cap * total:
            ys, _ = np.where(gmask > 0)
            y1, y2 = int(ys.min()), int(ys.max())
            k = int(np.ceil((gmask > 0).sum() / (cap * total)))
            band = max(1, (y2 - y1) // k)
            for yy in range(y1, y2 + 1, band):
                slab = np.zeros_like(gmask)
                slab[yy:min(h, yy + band + 8)] = gmask[yy:min(h, yy + band + 8)]
                if (slab > 0).any():
                    group_masks.append(slab)
        else:
            group_masks.append(gmask)

    # 貪婪装箱：小塊先（Muse 2026-12-13：逐塊修、小塊先），每批總佔比 ≤ cap(8%)
    batches: list[np.ndarray] = []
    cur, cur_area = None, 0.0
    for gm in sorted(group_masks, key=lambda m: (m > 0).sum()):
        a = float((gm > 0).sum())
        if cur is not None and cur_area + a > cap * total:
            batches.append(cur)
            cur, cur_area = None, 0.0
        cur = gm if cur is None else np.maximum(cur, gm)
        cur_area += a
    if cur is not None:
        batches.append(cur)
    return batches or [mask]


def _pick_backend(found: list[dict], mask_ratio: float, force: str | None = None) -> str:
    """Muse v9：LaMa（純背景延續）為預設；SDXL 只在 LaMa 不可用/失敗時備援。
    force_backend 明確指定時尊重之（ig04 lama 模式等）。"""
    if force:
        return force
    if _get_models()[1] is not None:
        # Muse 19:11：大遮罩塊（≥8%）優先 LaMa，避免 SDXL 重建人形
        if mask_ratio >= BATCH_MASK_RATIO_CAP:
            _dlog(f"大遮罩 {mask_ratio*100:.1f}% → 後端優先 LaMa")
        return "lama"
    return "sdxl"


def _patch_darkness(bgr: np.ndarray, box: list[float]) -> Optional[float]:
    """量測 box 區域相對外圍環的亮度差。回傳相對暗度（正=偏暗）。"""
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = [int(max(0, v)) for v in box]
    x2, y2 = min(x2, w), min(y2, h)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    ring_w = max(6, int((x2 - x1) * 0.35))
    rx1, ry1 = max(0, x1 - ring_w), max(0, y1 - ring_w)
    rx2, ry2 = min(w, x2 + ring_w), min(h, y2 + ring_w)
    inner = float(lab[y1:y2, x1:x2, 0].mean())
    ring = float(lab[ry1:ry2, rx1:rx2, 0].mean())
    if ring < 1e-6:
        return None
    return (ring - inner) / ring


def _ghost_repair(bgr: np.ndarray, out: np.ndarray, mask: np.ndarray,
                  backend: str = "lama",
                  protect_masks: list | None = None) -> np.ndarray:
    """自檢重修迴圈（Muse v9/v10）：相似度過高（鬼影）/區內再偵測到人車/修復區過糊
    → 擴大遮罩重修，最多 2 次並計數（ghost_repairs）。模糊修復改走備援後端。"""
    global ghost_repairs
    h, w = out.shape[:2]
    for attempt in range(2):
        # ???????????????? = ??
        diffmap = np.abs(out.astype(np.float32) - bgr.astype(np.float32)).mean(axis=2)
        sel = diffmap[mask > 0]
        frac_low = float((sel < 12).mean()) if sel.size else 0.0
        try:
            ghosts = find_clutter(out, ["person", "car", "truck", "bus", "motorcycle", "bicycle"], conf=0.10)
        except Exception:
            ghosts = []
        cx_mask = cv2.dilate((mask > 0).astype(np.uint8), np.ones((15, 15), np.uint8))
        inside = []
        for f in (ghosts or []):
            cx = (f["box"][0] + f["box"][2]) / 2.0
            cy = (f["box"][1] + f["box"][3]) / 2.0
            xi, yi = int(max(0, min(w - 1, cx))), int(max(0, min(h - 1, cy)))
            if cx_mask[yi, xi]:
                inside.append(f)
        # 清晰度檢查（Muse v10 #1）：修復區拉普拉斯能量 vs 周圍環，過糊 = 模糊色塊
        _gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        _lap = cv2.Laplacian(_gray, cv2.CV_64F)**2
        _ring = cv2.dilate((mask > 0).astype(np.uint8), np.ones((21, 21), np.uint8))
        _ring = (_ring > 0) & (mask == 0)
        _in_e = float(_lap[mask > 0].mean()) if (mask > 0).any() else 0.0
        _ring_e = float(_lap[_ring].mean()) if _ring.any() else 0.0
        _sharp_ratio = _in_e / (_ring_e + 1e-6)
        _mask_area = float((mask > 0).mean())
        blur_only = (not inside) and frac_low <= 0.35 and _sharp_ratio < 0.40 \
            and _mask_area > 0.003
        if not inside and frac_low <= 0.35 and not blur_only:
            return out
        if inside:
            sub = build_mask(out, inside)
            _dlog(f"自檢未過（第{attempt+1}次）：遮罩區內仍有 {len(inside)} 項人/車偵測")
        elif blur_only:
            sub = mask.copy()
            _dlog(f"自檢未過（第{attempt+1}次）：修復區清晰度過低（能量比 {_sharp_ratio:.2f}）= 模糊色塊")
        else:
            sub = ((diffmap < 20) & (mask > 0)).astype(np.uint8) * 255
            _dlog(f"自檢未過（第{attempt+1}次）：遮罩區相似度過高（{frac_low*100:.0f}%像素幾乎未變）= 鬼影")
        dil = 14 + attempt * 10  # 逐次擴大（吃掉遮罩邊緣殘影輪廓）
        sub = cv2.dilate(sub, np.ones((dil, dil), np.uint8))
        # 主體保護：重修遮罩不得與任何受保護主體（外擴 40px）重疊（Muse v12 #3 / 19:11）
        _gsb = []
        for _p in (last_protected or []):
            _bp = _p.get("box_pct") or []
            if len(_bp) >= 4:
                _gsb.append([_bp[0] / 100 * w, _bp[1] / 100 * h,
                             _bp[2] / 100 * w, _bp[3] / 100 * h])
        _gsb = _gsb or None
        _pad = max(10, int(w * 40.0 / 1080.0))
        for _p in (last_protected or []):
            _bp = _p.get("box_pct") or []
            if len(_bp) < 4:
                continue
            _x1 = max(0, int(_bp[0] / 100 * w) - _pad); _y1 = max(0, int(_bp[1] / 100 * h) - _pad)
            _x2 = min(w, int(round(_bp[2] / 100 * w)) + _pad)
            _y2 = min(h, int(round(_bp[3] / 100 * h)) + _pad)
            sub[_y1:_y2, _x1:_x2] = 0
        # 2026-12-13 20:13：keep_people 模式的人形遮罩保護（重修不得壓到人）
        if protect_masks:
            _pm_all = np.zeros((h, w), np.uint8)
            for _pm in protect_masks:
                if _pm is None:
                    continue
                if _pm.shape[:2] != (h, w):
                    _pm = cv2.resize(_pm, (w, h), interpolation=cv2.INTER_NEAREST)
                _pm_all = np.maximum(_pm_all, (_pm > 127).astype(np.uint8) * 255)
            if _pm_all.sum() > 0:
                _pm_pad = max(3, int(w * 4.0 / 1080.0))
                _pm_all = cv2.dilate(_pm_all, np.ones((_pm_pad * 2 + 1,) * 2, np.uint8))
                sub[_pm_all > 0] = 0
        # 主體 bbox 外擴 20px（全局保護）
        sub, _ = _apply_protect_boxes(sub, h, w, f"鬼影重修#{attempt+1}")
        # 臉部零容忍：重修遮罩 dilation 之後才扣，絕不侵入臉（Muse 2026-12-14）
        sub, _ = _apply_face_protection(sub, h, w, f"鬼影重修#{attempt+1}")
        if (sub > 0).sum() < 30:
            return out
        # 防膨脹（ig87 複驗）：重修子遮罩不得膨脹超過原遮罩 2 倍且 >8%——
        # 區內誤偵測（欄杆被當人/車）+ build_mask 影子/膨脹曾把 2.4% 遮罩膨成 10.2% 欲抹掉整片欄杆區。
        _sub_ratio_pre = float((sub > 0).sum()) / float(sub.size)
        if _sub_ratio_pre > BATCH_MASK_RATIO_CAP and _sub_ratio_pre > 2.0 * _mask_area:
            _dlog(f"自檢重修跳過：子遮罩膨脹過大（{_sub_ratio_pre*100:.1f}% > 原遮罩 2 倍）保留原修復")
            return out
        # 模糊修復改走備援後端（LaMa 糊 → SDXL 原生；反之亦然）
        # Muse 19:11：大遮罩塊優先 LaMa（SDXL 高強度會把人形重建回來）
        _sub_ratio = float((sub > 0).sum()) / float(sub.size)
        use_backend = ("sdxl" if backend == "lama" else "lama") if blur_only \
            else (backend or "lama")
        if _sub_ratio >= BATCH_MASK_RATIO_CAP and _get_models()[1] is not None:
            use_backend = "lama"
            _dlog(f"大遮罩塊（{_sub_ratio*100:.1f}%）優先 LaMa 重修")
        out2 = _inpaint_region(out, sub, backend=use_backend, strength=GHOST_STRENGTH, subject_bbox=_gsb)
        if out2 is None or _diff_in_mask(out, out2, sub) < DIFF_GUARD_MIN:
            alt = "sdxl" if use_backend == "lama" else "lama"
            _dlog(f"自檢重修（{use_backend}）無效 → 試 {alt}")
            out2 = _inpaint_region(out, sub, backend=alt, strength=GHOST_STRENGTH, subject_bbox=_gsb)
        if out2 is None or _diff_in_mask(out, out2, sub) < DIFF_GUARD_MIN:
            _dlog("自檢重修失敗或無差異，保留原修復結果")
            return out
        ghost_repairs += 1
        if (sub > 0).sum() / float(sub.size) <= BATCH_MASK_RATIO_CAP:
            last_masks.append(sub)
        _dlog(f"自檢重修完成（第{attempt+1}次，累計 {ghost_repairs} 次）")
        out = out2
    return out


def declutter(bgr: np.ndarray, allowed_types: list[str],
              max_removed: int = 30,
              aggressive_people: bool = False,
              conf: float = YOLO_CONF,
              force_backend: str | None = None,
              protect_boxes_pct: list | None = None,
              protect_masks: list | None = None) -> tuple[Optional[np.ndarray], list[dict]]:
    """Single pass: detect(yolo11l-seg) → mask(seg合併+膨脹+影子) → inpaint(SDXL/LaMa)
    → 差異檢查。任何一步失敗回 (None, []) 並把原因寫進 last_error。

    protect_boxes_pct：呼叫端指定的受保護主體框（百分比），外擴 40px 從遮罩扣除（Muse v12 #3）。
    protect_masks：受保護主體的分割遮罩（全圖 uint8）。團體/家庭/情侶照只清雜物時，
    用實際人形遮罩（外擴 4px）扣除，避免清背包/行李箱時把人體一起抹掉。
    """
    global last_error
    last_error = ""
    t0 = time.time()

    found = find_clutter(bgr, allowed_types, conf=conf)
    if not found:
        last_error = "偵測不到目標"
        return None, []
    _dlog(f"偵測 {len(found)} 項 ({time.time()-t0:.1f}s)")

    found = _filter_removable(
        found, bgr.shape,
        min_area=(AGGR_MIN_AREA if aggressive_people else MIN_BOX_AREA_RATIO),
        min_dim=(AGGR_MIN_DIM if aggressive_people else MIN_BOX_DIM_PX))
    if not found:
        last_error = "目標都被安全上限過濾（太大/太小）"
        return None, []

    # Muse 2026-12-14：受保護主體（bbox 外擴 20px）不列入移除目標
    if protect_boxes_px:
        _padf = max(10, int(bgr.shape[1] * 20.0 / 1080.0))
        _kept = []
        for f in found:
            if any(_box_inter_frac(f["box"], pb) > 0.35 for pb in protect_boxes_px):
                continue
            _kept.append(f)
        if len(_kept) != len(found):
            _dlog(f"主體保護：排除 {len(found)-len(_kept)} 個落在保護區的偵測目標")
        found = _kept
        if not found:
            last_error = "全數目標皆為受保護主體，不移除"
            return None, []

    # 人數上限：保守模式只清極少數小路人；明確干擾時可清較多人
    person_items = [f for f in found if f.get("cls") == 0]
    other_items = [f for f in found if f.get("cls") != 0]
    person_limit = MAX_PERSON_REMOVE_DISTRACTING if (aggressive_people and "person" in allowed_types) else MAX_PERSON_REMOVE
    if (not aggressive_people) and len(person_items) > MAX_PERSON_REMOVE:
        person_items = []
    else:
        person_items = sorted(
            person_items,
            key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1])
        )[:person_limit]
    other_items = sorted(other_items, key=lambda d: -d["conf"])[:MAX_OBJECT_REMOVE]
    found = other_items + person_items
    if not found:
        last_error = "人數超過保守上限，保留不動"
        return None, []
    found = sorted(found, key=lambda d: -d["conf"])[:max_removed]

    # 主體保護（Muse v9 #2）：最大 1-2 個前景人物（≥4% 畫面）與最大車輛（≥8%）
    # 視為主體——從移除清單排除，且其 bbox 外擴 20px 禁止進遮罩（防手被抹掉）。
    global last_protected
    last_protected = []
    _hh, _ww = bgr.shape[:2]
    _frame = float(_hh * _ww)
    _by_area = lambda f: -((f["box"][2]-f["box"][0]) * (f["box"][3]-f["box"][1]))
    _persons_sorted = sorted([f for f in found if f.get("cls") == 0], key=_by_area)
    _protected = []
    # 人物保護只在保守模式（非 aggressive）：積極清人模式下前景路人大也不保
    # （ig04 市場前景路人豁免會造成鬼影殘留；ig06/ig10 由 runner 逐張保護）
    if not aggressive_people:
        for _f in _persons_sorted[:2]:
            _a = (_f["box"][2]-_f["box"][0]) * (_f["box"][3]-_f["box"][1])
            if _a >= _frame * 0.04:
                _protected.append(_f)
    _vehicles_sorted = sorted(
        [f for f in found if f.get("cls") in (2, 3, 5, 7)], key=_by_area)
    if _vehicles_sorted:
        _vf = _vehicles_sorted[0]
        _va = (_vf["box"][2]-_vf["box"][0]) * (_vf["box"][3]-_vf["box"][1])
        if _va >= _frame * 0.08:
            _protected.append(_vf)
    if _protected:
        _pids = {id(f) for f in _protected}
        found = [f for f in found if id(f) not in _pids]
        for _f in _protected:
            last_protected.append({
                "label": _f["label"],
                "box_pct": [_f["box"][0] / _ww * 100, _f["box"][1] / _hh * 100,
                            _f["box"][2] / _ww * 100, _f["box"][3] / _hh * 100],
                "area_pct": round((_f["box"][2]-_f["box"][0]) *
                                  (_f["box"][3]-_f["box"][1]) / _frame * 100, 1),
            })
        _dlog(f"主體保護：{[(p['label'], str(p['box_pct'])) for p in last_protected]}"
              f"（bbox 外擴 20px 禁入遮罩）")
    if not found:
        last_error = "全數目標皆為受保護主體，不移除"
        return None, []

    # 遮罩（seg 合併 + 膨脹 1.5% 圖寬 + 腳下影子）
    mask = build_mask(bgr, found)
    # 主體保護區：bbox 外擴 40px（1080 基準）從遮罩扣除
    if last_protected:
        _pad = max(10, int(_ww * 40.0 / 1080.0))
        for _p in _protected:
            _x1 = max(0, int(_p["box"][0]) - _pad); _y1 = max(0, int(_p["box"][1]) - _pad)
            _x2 = min(_ww, int(round(_p["box"][2])) + _pad)
            _y2 = min(_hh, int(round(_p["box"][3])) + _pad)
            mask[_y1:_y2, _x1:_x2] = 0
    # 呼叫端指定保護區（ig06/ig10 逐張保護）：同樣外擴 40px 扣除
    if protect_boxes_pct:
        _pad2 = max(10, int(_ww * 40.0 / 1080.0))
        for _bp in protect_boxes_pct:
            _x1 = max(0, int(_bp[0] / 100 * _ww) - _pad2); _y1 = max(0, int(_bp[1] / 100 * _hh) - _pad2)
            _x2 = min(_ww, int(round(_bp[2] / 100 * _ww)) + _pad2)
            _y2 = min(_hh, int(round(_bp[3] / 100 * _hh)) + _pad2)
            mask[_y1:_y2, _x1:_x2] = 0
        _dlog(f"呼叫端主體保護區扣除：{protect_boxes_pct}")
    # 主體 bbox 外擴 20px（全局保護，含大型前景人物）
    mask, _ = _apply_protect_boxes(mask, _hh, _ww, "declutter")
    # 呼叫端指定保護「分割遮罩」（2026-12-13 20:13 第二批：團體照只清雜物）
    if protect_masks:
        _pm_all = np.zeros((_hh, _ww), np.uint8)
        for _pm in protect_masks:
            if _pm is None:
                continue
            if _pm.shape[:2] != (_hh, _ww):
                _pm = cv2.resize(_pm, (_ww, _hh), interpolation=cv2.INTER_NEAREST)
            _pm_all = np.maximum(_pm_all, (_pm > 127).astype(np.uint8) * 255)
        if _pm_all.sum() > 0:
            _pm_pad = max(3, int(_ww * 4.0 / 1080.0))
            _pm_all = cv2.dilate(_pm_all, np.ones((_pm_pad * 2 + 1,) * 2, np.uint8))
            mask[_pm_all > 0] = 0
            _dlog(f"呼叫端主體分割遮罩保護：{len(protect_masks)} 個，外擴 {_pm_pad}px")
    # 臉部零容忍：所有 dilation 完成後才扣（Muse 2026-12-14）
    mask, _face_ov = _apply_face_protection(mask, _hh, _ww, "declutter")
    mask_ratio = float((mask > 0).sum()) / float(mask.size)
    # 全部受保護主體框（Muse 19:11：不只第一位；ig06 兩位前景人物都要保護）
    _subj_box = [list(_p["box"]) for _p in _protected] or None
    _dlog(f"遮罩佔畫面 {mask_ratio*100:.2f}%")
    if mask_ratio < MASK_RATIO_MIN:
        last_error = f"遮罩異常地小（{mask_ratio*100:.2f}%）"
        return None, []
    if mask_ratio > BATCH_MASK_RATIO_CAP:
        # 2026-12-13 v7：單塊 >8% → 按相鄰關係分組逐塊修（防整條走道一次修幻覺出車輛/怪物）
        backend = force_backend or _pick_backend(found, mask_ratio)
        # Muse 19:11：大遮罩塊優先 LaMa（純背景延續，不會重建人形）
        if backend != "lama" and _get_models()[1] is not None:
            _dlog(f"大遮罩塊優先 LaMa（原 {backend}）")
            backend = "lama"
        _dlog(f"遮罩 {mask_ratio*100:.1f}% 超過單塊上限 {BATCH_MASK_RATIO_CAP*100:.0f}% → 分區逐塊修復（後端={backend}）")
        batches = _split_mask_batches(mask, BATCH_MASK_RATIO_CAP)
        current = bgr
        ok_any = False
        for bi, bm in enumerate(batches):
            ratio_b = float((bm > 0).sum()) / float(bm.size)
            _dlog(f"分區 {bi+1}/{len(batches)}：佔比 {ratio_b*100:.1f}%，修復中…")
            out_b = _inpaint_region(current, bm, backend=backend, subject_bbox=_subj_box)
            diff_b = _diff_in_mask(current, out_b, bm) if out_b is not None else -1.0
            if out_b is None or diff_b < DIFF_GUARD_MIN:
                # Muse v9：LaMa 失敗/無差異才用 SDXL 備援（反之亦然）
                alt = "sdxl" if backend == "lama" else "lama"
                out_alt = _inpaint_region(current, bm, backend=alt, subject_bbox=_subj_box)
                if out_alt is not None:
                    d_alt = _diff_in_mask(current, out_alt, bm)
                    if out_b is None or d_alt > diff_b:
                        out_b, diff_b = out_alt, d_alt
                        _dlog(f"分區 {bi+1} 改用備援後端 {alt}（差異={d_alt:.2f}）")
            if out_b is None:
                _dlog(f"⚠ 分區 {bi+1} 修復失敗，跳過（其他分區繼續）")
                continue
            _dlog(f"分區 {bi+1} 差異={diff_b:.2f}")
            if diff_b < DIFF_GUARD_MIN:
                _dlog(f"⚠ 分區 {bi+1} 差異不足，跳過")
                continue
            current = out_b
            ok_any = True
            last_masks.append(bm)
        if not ok_any:
            last_error = "遮罩太大且全部分區修復失敗"
            return None, []
        current = _ghost_repair(bgr, current, mask, backend=backend, protect_masks=protect_masks)
        _dlog(f"完成，移除 {len(found)} 項（分區 {len(batches)} 批，{time.time()-t0:.1f}s）")
        return current, found

    backend = force_backend or _pick_backend(found, mask_ratio)
    _dlog(f"後端={backend}，開始修復…")
    t1 = time.time()
    out = _inpaint_region(bgr, mask, backend=backend, subject_bbox=_subj_box)
    if out is None:
        alt = "sdxl" if backend == "lama" else "lama"
        _dlog(f"{backend} 失敗 → 備援 {alt}")
        backend = alt
        out = _inpaint_region(bgr, mask, backend=backend, subject_bbox=_subj_box)
    if out is None:
        last_error = "修復引擎執行失敗（LaMa 與 SDXL 都沒產出）"
        return None, []

    # 差異檢查：遮罩內幾乎沒差 = 修復沒作用 → 備援後端再試（Muse v9）
    diff = _diff_in_mask(bgr, out, mask)
    _dlog(f"修復前後差異：遮罩內平均像素差={diff:.2f} ({time.time()-t1:.1f}s)")
    if diff < DIFF_GUARD_MIN:
        alt = "sdxl" if backend == "lama" else "lama"
        out_alt = _inpaint_region(bgr, mask, backend=alt, subject_bbox=_subj_box)
        if out_alt is not None:
            d_alt = _diff_in_mask(bgr, out_alt, mask)
            if d_alt > diff:
                out, diff, backend = out_alt, d_alt, alt
                _dlog(f"改用備援 {alt} 差異={d_alt:.2f}")
    if diff < DIFF_GUARD_MIN:
        last_error = f"差異檢查失敗：遮罩內像素差只有 {diff:.2f}（修復沒執行或貼回失敗）"
        return None, []
    last_masks.append(mask)

    # 鬼影檢查：修復區內仍有人形殘影 → 高強度重修該區（Muse ig02 修正）
    out = _ghost_repair(bgr, out, mask, backend=backend, protect_masks=protect_masks)

    # LaMa 補暗斑：修補區明顯比外圍暗 → 用原圖周邊重修一次
    if backend == "lama":
        dark_boxes = []
        for f in found:
            d = _patch_darkness(out, f["box"])
            if d is not None and d > 0.20:
                dark_boxes.append(f["box"])
        if dark_boxes:
            try:
                bigger = [_expand_box_ground(bx, bgr.shape) for bx in dark_boxes]
                mask2 = _mask_union_rects(bgr.shape, bigger)
                # 2026-12-14 09:42 Muse：補暗斑也是實際修補，必須扣除主體保護區、
                # 不碰臉，並記錄進 last_masks（否則保護區會被矩形重修改到而驗收看不到）。
                if protect_masks:
                    _padm2 = max(10, int(_ww * 40.0 / 1080.0))
                    _k2 = np.ones((_padm2 * 2 + 1, _padm2 * 2 + 1), np.uint8)
                    for _pm in protect_masks:
                        if _pm is None:
                            continue
                        _pmk2 = ((np.asarray(_pm) > 0).astype(np.uint8)) * 255
                        if _pmk2.shape[:2] != (_hh, _ww):
                            _pmk2 = cv2.resize(_pmk2, (_ww, _hh), interpolation=cv2.INTER_NEAREST)
                        mask2[cv2.dilate(_pmk2, _k2) > 0] = 0
                mask2, _ = _apply_protect_boxes(mask2, _hh, _ww, "補暗斑")
                mask2, _ = _apply_face_protection(mask2, _hh, _ww, "補暗斑")
                if (mask2 > 0).sum() >= 30:
                    out2 = _inpaint_region(out, mask2, backend="lama")
                    if out2 is not None and _diff_in_mask(out, out2, mask2) >= DIFF_GUARD_MIN:
                        out = out2
                        last_masks.append(mask2)
            except Exception:
                pass

    _dlog(f"完成，移除 {len(found)} 項 ({time.time()-t0:.1f}s)")
    return out, found


def declutter_full(bgr: np.ndarray, allowed_types: list[str],
                    passes: int = 2,
                    aggressive_people: bool = False,
                    force_backend: str | None = None,
                    protect_boxes_pct: list | None = None,
                    protect_masks: list | None = None) -> tuple[Optional[np.ndarray], list[dict]]:
    """Multi-pass：修完再偵測殘留，補刀到乾淨。回傳 (final_bgr, all_removed)。

    第 2+ 輪偵測門檻降到 _LATER_PASS_CONF（抓殘留的小/遠目標）。
    force_backend="lama"：市場/室內地板等易幻覺場景強制紋理填補（不會無中生有）。
    """
    global last_error, ghost_repairs
    last_masks.clear()  # 每輪 full 清空，累計本張照片的實際修補遮罩
    ghost_repairs = 0
    current = bgr
    all_removed: list[dict] = []
    for i in range(max(1, passes)):
        c = YOLO_CONF if i == 0 else min(YOLO_CONF, _LATER_PASS_CONF)
        cleaned, removed = declutter(current, allowed_types,
                                     aggressive_people=aggressive_people, conf=c,
                                     force_backend=force_backend,
                                     protect_boxes_pct=protect_boxes_pct,
                                     protect_masks=protect_masks)
        if cleaned is None:
            break
        current = cleaned
        all_removed.extend(removed)
        if len(removed) < 1:
            break

    # 遠處小人群掃尾（2026-12-12 v6）：低門檻 conf 0.10 只抓「小」人，
    # LaMa 小塊填補（無幻覺風險）；總遮罩 >6% 跳過（防壁畫誤報場景）。
    if aggressive_people and "person" in allowed_types:
        swept, s_found = _sweep_tiny_people(current)
        if swept is not None:
            current = swept
            all_removed.extend(s_found)

    if not all_removed:
        if not last_error:
            last_error = "多輪清理沒有任何移除"
        return None, []
    return current, all_removed


def _sweep_tiny_people(bgr: np.ndarray) -> tuple[Optional[np.ndarray], list[dict]]:
    """遠處小人掃尾：conf 0.10、只收 <0.6% 畫面的小人、LaMa 修補。"""
    global last_error
    h, w = bgr.shape[:2]
    area_total = float(h * w)
    found = find_clutter(bgr, ["person"], conf=0.10)
    found = _filter_removable(found, bgr.shape,
                              min_area=AGGR_MIN_AREA, min_dim=AGGR_MIN_DIM)
    tiny = [f for f in found
            if (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]) < area_total * 0.006]
    if not tiny:
        return None, []
    mask = build_mask(bgr, tiny)
    mask, _ = _apply_face_protection(mask, bgr.shape[0], bgr.shape[1], "小人掃尾")
    ratio = float((mask > 0).sum()) / float(mask.size)
    if ratio > 0.06:
        _dlog(f"小人掃尾跳過：遮罩 {ratio*100:.1f}% 過大（誤報風險）")
        return None, []
    if ratio < MASK_RATIO_MIN:
        return None, []
    _dlog(f"遠處小人掃尾：{len(tiny)} 個小目標，遮罩 {ratio*100:.2f}%（LaMa）")
    out = _inpaint_region(bgr, mask, backend="lama")
    if out is None:
        return None, []
    diff = _diff_in_mask(bgr, out, mask)
    if diff < DIFF_GUARD_MIN:
        return None, []
    _dlog(f"小人掃尾完成（差異 {diff:.2f}）")
    last_masks.append(mask)
    return out, tiny


def remove_object_at(bgr: np.ndarray, bbox_pct: list[float],
                     down: float = 0.10,
                     protect_boxes_px: list | None = None,
                     protect_masks: list | None = None,
                     mask_px: np.ndarray | None = None) -> tuple[Optional[np.ndarray], list[float]]:
    """VLM 指認的任意雜物：百分比 bbox → 小幅擴張的框遮罩 → LaMa 預設/SDXL 備援。

    protect_boxes_px：受保護主體像素框清單，其外擴 40px 區域從遮罩扣除（Muse v9 #2）。
    protect_masks：受保護主體的實際分割遮罩（全圖 uint8）；有提供時優先用它（外擴 40px），
    只遮真正的主體像素，不會把旁邊路人一起保護掉（Muse 19:11）。
    mask_px：目標本身的實際分割遮罩（全圖 uint8）。有提供時只修這個人的輪廓，
    不再用 bbox 矩形（避免矩形蓋到主體的臉或旁邊被保留的路人；2026-12-14 09:42）。
    """
    global last_error
    last_error = ""
    h, w = bgr.shape[:2]
    box = [bbox_pct[0] * w / 100.0, bbox_pct[1] * h / 100.0,
           bbox_pct[2] * w / 100.0, bbox_pct[3] * h / 100.0]
    bw, bh = max(0.0, box[2] - box[0]), max(0.0, box[3] - box[1])
    area_ratio = (bw * bh) / float(h * w)
    if area_ratio > MAX_SINGLE_BOX_RATIO:
        last_error = "指認區域過大（主體風險）"
        return None, []
    if mask_px is not None:
        mk = ((np.asarray(mask_px) > 0).astype(np.uint8)) * 255
        if mk.shape[:2] != (h, w):
            mk = cv2.resize(mk, (w, h), interpolation=cv2.INTER_NEAREST)
        if int((mk > 0).sum()) < 30:
            last_error = "目標分割遮罩為空"
            return None, []
        # 修復品質（2026-12-16 用戶回報「人有移除但修復太差」）：舊法只膨脹 2px，邊緣殘影與腳下影子
        # 留在遮罩外形成半透明鬼影。改：膨脹至 1080 基準約 15px（半徑7）＋向下延伸約 4% 高度吃掉腳影；
        # 主體/臉部保護照舊在後方扣除段執行，不會擴進保護區。
        _dk = max(5, int(w * 15.0 / 1080.0) | 1)
        mask = cv2.dilate(mk, np.ones((_dk, _dk), np.uint8))
        _ys, _xs = np.where(mk > 0)
        if _ys.size:
            _mh = int(_ys.max() - _ys.min() + 1)
            _dy = min(48, int(_mh * 0.04))
            if _dy > 0:
                _shifted = np.zeros_like(mask)
                _shifted[_dy:, :] = mask[:-_dy, :]
                mask = np.maximum(mask, _shifted)
        # 連影子一起移除（ig87：人清掉但黃板上長影殘留）：併入 box 下方實際暗區（斜向 ±2 倍框寬、
        # 向下 85% 框高，鏈式接續被板縫切斷的影子尖端），只蓋實際暗像素；
        # 後方主體/臉部扣除照常，保護區 ∩ 遮罩仍為 0。只在有分割遮罩時併入——
        # box 矩形路徑（欄杆/路障等目標）併影子曾把鄰近欄杆影一併吃進造成透影（ig87 複驗）。
        try:
            _sm = _shadow_strip_mask(bgr, box, PERSON_SHADOW_EXT)
            if _sm is not None:
                # 影子半影邊緣也要吃掉（只蓋最暗芯會留淡影輪廓＋填補被半影染色，ig87 複驗）
                _sm = cv2.dilate(_sm, np.ones((9, 9), np.uint8))
                # 安全閥：影子面積 > 本體 2 倍多半是吃到旁邊設施的影子（ig87 誤判目標影子達 2.7 倍）→ 不併
                if int((_sm > 0).sum()) <= 2.0 * max(1, int((mk > 0).sum())):
                    mask = np.maximum(mask, _sm)
                else:
                    _dlog(f"影子跳過併入：影子面積 {int((_sm > 0).sum())}px > 本體 2 倍（疑似誤吃鄰近影子）")
        except Exception:
            pass
    else:
        exp = _expand_box_ground(box, bgr.shape, down=down, side=0.03, up=0.03)
        mask = _mask_union_rects(bgr.shape, [exp])
    # 主體保護：優先使用主體實際分割遮罩（外擴 40px），否則退回 bbox（1080 基準 40px）
    if protect_masks:
        _padm = max(10, int(w * 40.0 / 1080.0))
        _k = np.ones((_padm * 2 + 1, _padm * 2 + 1), np.uint8)
        for _pm in protect_masks:
            if _pm is None:
                continue
            _pmk = ((np.asarray(_pm) > 0).astype(np.uint8)) * 255
            if _pmk.shape[:2] != (h, w):
                _pmk = cv2.resize(_pmk, (w, h), interpolation=cv2.INTER_NEAREST)
            mask[cv2.dilate(_pmk, _k) > 0] = 0
        if (mask > 0).sum() < 30:
            last_error = "遮罩全在主體保護區內，跳過"
            return None, []
    elif protect_boxes_px:
        _pad = max(10, int(w * 40.0 / 1080.0))
        for _pb in protect_boxes_px:
            _x1 = max(0, int(_pb[0]) - _pad); _y1 = max(0, int(_pb[1]) - _pad)
            _x2 = min(w, int(round(_pb[2])) + _pad)
            _y2 = min(h, int(round(_pb[3])) + _pad)
            mask[_y1:_y2, _x1:_x2] = 0
        if (mask > 0).sum() < 30:
            last_error = "遮罩全在主體保護區內，跳過"
            return None, []
    # 臉部零容忍：遮罩碰到任何受保護人物的臉 → 整塊跳過（該人物視為保護）
    # 2026-12-14 09:42：有主體分割遮罩時只用分割遮罩扣（避免 bbox 矩形把旁邊路人
    # 誤保護成半截鬼影）；沒有分割遮罩才退回 bbox 外擴 20px。
    if not protect_masks:
        mask, _ = _apply_protect_boxes(mask, h, w, "remove_object_at")
    mask, _face_ov = _apply_face_protection(mask, h, w, "remove_object_at")
    if _face_ov > 0:
        last_error = "遮罩與臉重疊，整塊改為保護（臉部零容忍）"
        return None, []
    mask_ratio = float((mask > 0).sum()) / float(mask.size)
    if mask_ratio > MASK_RATIO_MAX:
        last_error = f"遮罩太大（{mask_ratio*100:.1f}%）"
        return None, []
    # Muse v9：LaMa 預設，小區域優先；失敗才 SDXL
    _, lama = _get_models()
    if lama is not None:
        backend = "lama"
    else:
        backend = "sdxl" if _get_sdxl_pipe() is not None else "lama"
    # 已用主體分割遮罩扣除時，不再用 bbox 二次扣除（否則旁邊路人會被一起保護住）
    _sb = None if protect_masks else (
        [list(b) for b in protect_boxes_px] if protect_boxes_px else None)
    _dlog(f"remove_object_at：遮罩 {mask_ratio*100:.2f}% 後端={backend}"
          f"{'（大遮罩優先 LaMa）' if mask_ratio >= BATCH_MASK_RATIO_CAP else ''}"
          f"，主體保護={'分割遮罩' if protect_masks else ('bbox' if protect_boxes_px else '無')}")
    out = _inpaint_region(bgr, mask, backend=backend, subject_bbox=_sb)
    if out is None or _diff_in_mask(bgr, out, mask) < DIFF_GUARD_MIN:
        alt = "sdxl" if backend == "lama" else "lama"
        out_alt = _inpaint_region(bgr, mask, backend=alt, subject_bbox=_sb)
        if out_alt is not None and (out is None or
                                    _diff_in_mask(bgr, out_alt, mask) >
                                    _diff_in_mask(bgr, out, mask)):
            out = out_alt
    if out is None:
        last_error = "修復引擎執行失敗"
        return None, []
    if _diff_in_mask(bgr, out, mask) < DIFF_GUARD_MIN:
        last_error = "差異檢查失敗（修復沒作用）"
        return None, []
    # 鬼影自檢重修（2026-12-16）：remove_object_at 以前直接交貨，半透明殘影/再偵測到人/糊塊都沒被抓；
    # 補上與 declutter() 相同的 _ghost_repair（相似度過高/區內再偵測/過糊 → 擴大遮罩換備援後端重修）。
    try:
        out = _ghost_repair(bgr, out, mask, backend=backend, protect_masks=protect_masks)
    except Exception as _ge:
        _dlog(f"鬼影自檢異常（保留原修復）: {_ge}")
    last_masks.append(mask)
    return out, box


# VLM 定位 → 區域框（相對座標）
_REGION_MAP = {
    "左邊": (0.00, 0.00, 0.45, 1.00),
    "右邊": (0.55, 0.00, 1.00, 1.00),
    "上面": (0.00, 0.00, 1.00, 0.45),
    "下面": (0.00, 0.55, 1.00, 1.00),
    "中間": (0.00, 0.00, 1.00, 1.00),
}


def region_sweep(bgr: np.ndarray, allowed_types: list[str],
                 location: str,
                 aggressive_people: bool = False) -> tuple[Optional[np.ndarray], list[dict]]:
    """區域強攻：VLM 指出殘留位置後，把該區域放大 2 倍、低門檻重偵測。"""
    global last_error
    last_error = ""
    _get_models()

    h, w = bgr.shape[:2]
    rx0, ry0, rx1, ry1 = _REGION_MAP.get(location, _REGION_MAP["中間"])
    x0, y0 = int(w * rx0), int(h * ry0)
    x1, y1 = int(w * rx1), int(h * ry1)
    strip = bgr[y0:y1, x0:x1]
    if strip.size == 0:
        return None, []
    sh, sw = strip.shape[:2]
    up = cv2.resize(strip, (sw * 2, sh * 2), interpolation=cv2.INTER_LINEAR)

    found = find_clutter(up, allowed_types, conf=0.15, tiles=False)
    if not found:
        return None, []
    for f in found:
        b = f["box"]
        f["box"] = [b[0] / 2 + x0, b[1] / 2 + y0, b[2] / 2 + x0, b[3] / 2 + y0]
        if f.get("mask") is not None:
            f["mask"] = cv2.resize(f["mask"], (w, h), interpolation=cv2.INTER_NEAREST)

    found = _filter_removable(found, bgr.shape)
    person_items = [f for f in found if f.get("cls") == 0]
    other_items = [f for f in found if f.get("cls") != 0]
    limit = MAX_PERSON_REMOVE_DISTRACTING if aggressive_people else MAX_PERSON_REMOVE
    if (not aggressive_people) and len(person_items) > MAX_PERSON_REMOVE:
        person_items = []
    else:
        person_items = sorted(
            person_items,
            key=lambda f: (f["box"][2]-f["box"][0]) * (f["box"][3]-f["box"][1])
        )[:limit]
    found = other_items[:MAX_OBJECT_REMOVE] + person_items
    if not found:
        return None, []

    mask = build_mask(bgr, found)
    mask_ratio = float((mask > 0).sum()) / float(mask.size)
    if mask_ratio > MASK_RATIO_MAX:
        last_error = f"遮罩太大（{mask_ratio*100:.1f}%）"
        return None, []
    backend = _pick_backend(found, mask_ratio)
    out = _inpaint_region(bgr, mask, backend=backend)
    if out is None and backend == "sdxl":
        out = _inpaint_region(bgr, mask, backend="lama")
    if out is None:
        last_error = "修復引擎執行失敗"
        return None, []
    if _diff_in_mask(bgr, out, mask) < DIFF_GUARD_MIN:
        last_error = "差異檢查失敗（修復沒作用）"
        return None, []
    return out, found


def cv2_bgr_to_rgb(bgr: np.ndarray) -> np.ndarray:
    return bgr[:, :, ::-1].copy()


def cv2_rgb_to_bgr(rgb: np.ndarray) -> np.ndarray:
    return rgb[:, :, ::-1].copy()
