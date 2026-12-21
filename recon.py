# -*- coding: utf-8 -*-
"""生成式重構驗證（Muse 12-21 20:14）：SDXL img2img + ControlNet(depth) 保結構，
strength 0.35-0.55，qwen 看圖生成 prompt（場景/主體/光線，大眾喜歡取向），
主體人臉用原圖貼回保護。先驗證 5 張品質，LINE 入口之後再接。

用法：python recon.py ig911 ig910 ig915 ig902 ig912
產出：out/recon_<tag>_before.jpg（原圖）、out/recon_<tag>_after.jpg（重構後）、
      out/recon_log.jsonl（每張一行：strength/耗時/prompt/尺寸）
VRAM 策略：先 ollama stop qwen 釋放顯存再載入 SDXL；ControlNet depth 用
diffusers/controlnet-depth-sdxl-1.0（首次執行自動下載 ~2.5GB）。
人臉貼回：YuNet（OpenCV zoo 快取）偵測人臉框＋擴張，羽化貼回原圖臉部區域。
"""
import sys, os, io, json, time
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
from PIL import Image, ImageOps

SDXL_ID = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
CONTROLNET_ID = "diffusers/controlnet-depth-sdxl-1.0"
# Muse #198：strength 降回 0.35 保結構（0.60 會把神像雕刻重畫變形）；
# 提亮不再靠生成，改生成後 Leica 調色＋曝光補償。ControlNet 權重拉高保結構。
STRENGTH_BY_TAG = {
    "ig911": 0.35,
    "ig910": 0.35,
    "ig915": 0.35,
    "ig902": 0.35,
    "ig912": 0.35,
}
DEFAULT_STRENGTH = 0.35
GUIDANCE = 5.0
STEPS = 30
CONTROLNET_SCALE = 1.2  # 拉高保結構（原 0.9）
MAX_SIDE = 1024  # SDXL 原生工作尺寸（長邊），完成後放回原尺寸

PROMPT_SYSTEM = (
    "你是攝影眼的修圖提示詞助手。看照片後，只輸出 JSON："
    '{"positive": "...", "negative": "..."}。'
    "positive 依序描述：場景、主體、光線、色調（大眾喜歡、明亮自然、藍天白雲柔和陽光優先），60字內英文。"
    "negative 列出要避免的：blurry, deformed faces, extra limbs, distorted text, watermark, noisy, dark underexposed。"
)
# Muse #196 驗收修正：強制藍天白雲柔光提亮 + 負向禁變暗禁灰（原版太保守幾乎沒變）
FORCE_POSITIVE_PREFIX = ("bright blue sky with white clouds, soft warm sunlight, "
                         "subject brightly lit, vibrant saturated colors, clean detailed photography, people love this photo; ")
FORCE_NEGATIVE_SUFFIX = (", dark, underexposed, gloomy, gray, desaturated, dull, shadowy, "
                         "overcast muted light, low exposure")


def qwen_prompt(raw: bytes) -> tuple[str, str]:
    import scoring
    try:
        out = scoring._ollama_chat([{"role": "user", "content": PROMPT_SYSTEM}], model="qwen2.5vl:7b") if hasattr(scoring, "_ollama_chat") else None
    except Exception:
        out = None
    # scoring 的 VLM 介面以 analyze_* 為主；改用最接近的多模態呼叫（看圖 JSON）
    try:
        import base64
        b64 = base64.b64encode(raw).decode()
        import requests
        r = requests.post(
            "http://127.0.0.1:11434/api/chat",
            json={"model": "qwen2.5vl:7b", "stream": False,
                  "messages": [{"role": "user", "content": PROMPT_SYSTEM +
                                "\n\n請看這張照片，輸出 JSON。",
                                "images": [b64]}]},
            timeout=180)
        txt = (r.json() or {}).get("message", {}).get("content", "") or ""
        s, e = txt.find("{"), txt.rfind("}")
        if s >= 0 and e > s:
            d = json.loads(txt[s:e + 1])
            pos = str(d.get("positive", "")).strip()
            neg = str(d.get("negative", "")).strip()
            if pos:
                return pos, neg or "blurry, deformed, distorted text, watermark"
    except Exception as ex:
        print(f"[recon] qwen prompt 失敗（{ex}），用通用 positive")
    return ("beautiful natural light, soft sunlight, blue sky with white clouds, "
            "vibrant colors, clean detailed photography, people like it"), \
           "blurry, deformed faces, extra limbs, distorted text, watermark, noisy, dark"


def load_bgr(raw: bytes) -> np.ndarray:
    pil = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def _yunet_path() -> str:
    """YuNet 模型路徑：repo 內路徑含中文時 OpenCV DNN 讀不到，改用 TEMP ASCII 副本。"""
    import shutil, tempfile
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yunet.onnx")
    if not os.path.exists(src):
        import urllib.request
        urllib.request.urlretrieve(
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            src)
    try:
        src.encode("ascii")
        return src
    except Exception:
        dst = os.path.join(tempfile.gettempdir(), "pe_yunet.onnx")
        if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(src):
            shutil.copyfile(src, dst)
        return dst


def face_boxes(bgr: np.ndarray):
    """YuNet 人臉框。失敗回 []。"""
    try:
        p = _yunet_path()
        det = cv2.FaceDetectorYN.create(p, "", (bgr.shape[1], bgr.shape[0]), 0.7, 0.3, 5000)
        _, faces = det.detect(bgr)
        if faces is None:
            return []
        return [[float(v) for v in f[:4]] for f in faces]
    except Exception as e:
        print(f"[recon] 人臉偵測略過（{e}）")
        return []


def paste_faces(orig_bgr, recon_bgr, boxes):
    out = recon_bgr.copy()
    H, W = orig_bgr.shape[:2]
    for (x, y, w, h) in boxes:
        pad_x, pad_y = int(w * 0.35), int(h * 0.45)
        x1, y1 = max(0, int(x) - pad_x), max(0, int(y) - pad_y)
        x2, y2 = min(W, int(x + w) + pad_x), min(H, int(y + h) + pad_y)
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue
        m = np.zeros((y2 - y1, x2 - x1), np.float32)
        m[8:-8, 8:-8] = 1.0
        m = cv2.GaussianBlur(m, (0, 0), 12)
        patch_o = orig_bgr[y1:y2, x1:x2].astype(np.float32)
        patch_r = out[y1:y2, x1:x2].astype(np.float32)
        out[y1:y2, x1:x2] = np.clip(patch_r * (1 - m[:, :, None]) + patch_o * m[:, :, None], 0, 255).astype(np.uint8)
    return out


_pipe = None


def get_pipe():
    global _pipe
    if _pipe is not None:
        return _pipe
    import torch, subprocess
    try:
        subprocess.run(["ollama", "stop", "qwen2.5vl:7b"], capture_output=True, timeout=20)
        time.sleep(2)
    except Exception:
        pass
    from diffusers import StableDiffusionXLInpaintPipeline, ControlNetModel
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    cn = ControlNetModel.from_pretrained(CONTROLNET_ID, torch_dtype=dtype)
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        SDXL_ID, torch_dtype=dtype, controlnet=cn)
    if torch.cuda.is_available():
        try:
            pipe.enable_model_cpu_offload()
        except Exception:
            pipe = pipe.to("cuda")
        try:
            pipe.enable_attention_slicing(); pipe.vae.enable_tiling(); pipe.vae.enable_slicing()
        except Exception:
            pass
    else:
        pipe = pipe.to("cpu")
    _pipe = pipe
    return pipe


def depth_map(bgr_small):
    """簡易深度控制圖：以灰階＋邊緣合成的近似 depth（ControlNet 吃結構圖即可保構圖；
    精確深度估計需 ZoeDepth 額外權重，驗證版先用 canny+亮度合成）。"""
    gray = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    depth = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    depth[edges > 0] = (255, 255, 255)
    return depth


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def _face_dir_check(bgr, boxes):
    """貼回後自檢：原臉框在成品上仍能偵測到臉且 IoU>0.5、方向未轉 90°
    （成品臉框寬高比應與原框同向：w<h 的直框貼回後仍應 w<h）。回 (ok, notes)。"""
    try:
        det_boxes = face_boxes(bgr)
    except Exception:
        return False, "detect_failed"
    if not boxes:
        return True, "no_faces"
    notes = []
    ok = True
    for (x, y, w, h) in boxes:
        orig_rect = (x, y, x + w, y + h)
        best_iou, best = 0.0, None
        for (dx, dy, dw, dh) in det_boxes:
            iou = _iou(orig_rect, (dx, dy, dx + dw, dy + dh))
            if iou > best_iou:
                best_iou, best = iou, (dx, dy, dw, dh)
        if best is None or best_iou < 0.5:
            ok = False
            notes.append(f"low_iou={best_iou:.2f}")
            continue
        # 方向：原框直立 (w<h) 時貼回框也應直立，否則疑似轉置
        if w < h and best[2] >= best[3] * 1.15:
            ok = False
            notes.append(f"dir_suspect orig_w/h={w/h:.2f} new_w/h={best[2]/best[3]:.2f}")
    return ok, ";".join(notes) if notes else f"faces={len(boxes)} all_iou>0.5"


def _text_boxes_work(bgr_work):
    """EasyOCR 文字框（工作座標像素）。失敗回 []（守衛退回只保護人臉）。"""
    try:
        import ig_batch as _igb
        reader = _igb._get_ocr_reader()
        if reader is None:
            return []
        out = []
        for _bbox, _txt, _conf in reader.readtext(bgr_work):
            if float(_conf) < 0.30 or not str(_txt).strip():
                continue
            xs = [float(p[0]) for p in _bbox]
            ys = [float(p[1]) for p in _bbox]
            out.append((min(xs), min(ys), max(xs), max(ys)))
        return out
    except Exception as e:
        print(f"[recon] OCR 文字框略過（{e}）")
        return []


def _subject_mask(bgr):
    """主體遮罩（神像/雕刻/人像）：GDINO 大框提示＋SAM 分割，取最大連通域並膨脹。
    回全圖 uint8（0/255，主體=255）或 None（偵測失敗）。Muse #200：主體整區排除只重構背景。"""
    try:
        import ig_batch as _igb
        H, W = bgr.shape[:2]
        got = _igb._get_gdino()
        if got is None:
            return None
        processor, model, device = got
        import torch
        from PIL import Image as _PILImage
        pil = _PILImage.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        best_mask, best_area = None, 0.0
        for prompt in ["golden statue of a deity holding a staff", "large golden statue", "statue sculpture"]:
            try:
                inp = processor(images=pil, text=prompt, return_tensors="pt")
                inp = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inp.items()}
                with torch.no_grad():
                    out = model(**inp)
                post = processor.post_process_grounded_object_detection
                try:
                    res = post(out, inp["input_ids"], threshold=0.15, text_threshold=0.12, target_sizes=[(H, W)])[0]
                except TypeError:
                    res = post(out, threshold=0.15, text_threshold=0.12, target_sizes=[(H, W)])[0]
                for _s, box in zip(res.get("scores", []), res.get("boxes", [])):
                    if float(_s) < 0.18:
                        continue
                    x1, y1, x2, y2 = [float(v) for v in box.tolist()]
                    if (x2 - x1) < W * 0.15 or (y2 - y1) < H * 0.15:
                        continue  # 小框（只到頭）不要，必須是大主體框
                    m = _igb._sam_mask_for_box(bgr, [x1, y1, x2, y2])
                    if m is None:
                        continue
                    area = float((m > 0).mean())
                    if area > best_area:
                        best_area, best_mask = area, m
            except Exception:
                continue
        if best_mask is None or best_area < 0.03 or best_area > 0.70:
            return None
        m = (np.asarray(best_mask) > 0).astype(np.uint8)
        # 只保留最大連通域（去掉下方溢出碎塊）
        n, lab, stats, _c = cv2.connectedComponentsWithStats(m, 8)
        if n > 2:
            big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            m = (lab == big).astype(np.uint8) * 255
        m = cv2.dilate(m, np.ones((15, 15), np.uint8))
        return m
    except Exception as e:
        print(f"[recon] 主體遮罩略過（{e}）")
        return None


def reconstruct(raw: bytes, strength: float = DEFAULT_STRENGTH, tag: str = "line"):
    """重構核心（bot LINE 入口共用）：回 (jpeg_bytes, info_dict)。
    人臉遮罩排除＋貼回、文字區遮罩排除保護；失敗拋例外由呼叫方只回第一張。"""
    t_all = time.time()
    orig_bgr = load_bgr(raw)  # 已 exif_transpose，統一座標
    H0, W0 = orig_bgr.shape[:2]
    t0 = time.time()
    pos, neg = qwen_prompt(raw)
    pos = FORCE_POSITIVE_PREFIX + pos
    neg = (neg + FORCE_NEGATIVE_SUFFIX) if neg else "blurry, deformed faces, extra limbs, distorted text, watermark, noisy" + FORCE_NEGATIVE_SUFFIX
    t_prompt = time.time() - t0

    # 工作尺寸：全程只用 (W,H) 顯式尺寸，避免 (H,W) 混用導致人臉框轉置（#192 bug 根因）
    scale = min(1.0, MAX_SIDE / max(H0, W0))
    WW = max(64, int(W0 * scale) // 8 * 8)
    HH = max(64, int(H0 * scale) // 8 * 8)
    work = cv2.resize(orig_bgr, (WW, HH), interpolation=cv2.INTER_AREA) if scale < 1.0 else orig_bgr.copy()
    depth = depth_map(work)

    t0 = time.time()
    pipe = get_pipe()
    t_load = time.time() - t0

    import torch
    gen = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(42)
    # 人臉＋文字保護：mask=0 保留原圖，只重畫背景區
    boxes_full = face_boxes(orig_bgr)
    mask_work = np.full((HH, WW), 255, dtype=np.uint8)
    sx, sy = WW / max(W0, 1), HH / max(H0, 1)
    if boxes_full:
        for (x, y, w, h) in boxes_full:
            px, py = int(w * sx * 0.35), int(h * sy * 0.45)
            x1 = max(0, int(x * sx) - px); y1 = max(0, int(y * sy) - py)
            x2 = min(WW, int((x + w) * sx) + px); y2 = min(HH, int((y + h) * sy) + py)
            if x2 > x1 and y2 > y1:
                mask_work[y1:y2, x1:x2] = 0
    for (tx1, ty1, tx2, ty2) in _text_boxes_work(work):
        ix1, iy1 = max(0, int(tx1) - 4), max(0, int(ty1) - 4)
        ix2, iy2 = min(WW, int(tx2) + 4), min(HH, int(ty2) + 4)
        if ix2 > ix1 and iy2 > iy1:
            mask_work[iy1:iy2, ix1:ix2] = 0
    # 主體整區排除（Muse #200）：神像/雕刻主體不重畫，只重構天空等背景
    subj_mask_full = _subject_mask(orig_bgr)
    if subj_mask_full is not None:
        sm = cv2.resize(subj_mask_full, (WW, HH), interpolation=cv2.INTER_NEAREST)
        mask_work[sm > 0] = 0
        print(f"[recon] {tag} 主體遮罩排除 {float((sm>0).mean()*100):.1f}%（只重構背景）")
    t0 = time.time()
    res = pipe(
        prompt=pos, negative_prompt=neg,
        image=Image.fromarray(cv2.cvtColor(work, cv2.COLOR_BGR2RGB)),
        mask_image=Image.fromarray(mask_work),
        control_image=Image.fromarray(cv2.cvtColor(depth, cv2.COLOR_BGR2RGB)),
        controlnet_conditioning_scale=CONTROLNET_SCALE,
        strength=float(strength), guidance_scale=GUIDANCE, num_inference_steps=STEPS,
        generator=gen,
    ).images[0]
    t_gen = time.time() - t0
    recon_small = cv2.cvtColor(np.asarray(res.convert("RGB")), cv2.COLOR_RGB2BGR)
    if recon_small.shape[:2] != (HH, WW):
        recon_small = cv2.resize(recon_small, (WW, HH))

    # 放回原尺寸（小圖拉回；大圖原圖貼臉需對齊到原尺寸）
    recon_full = cv2.resize(recon_small, (W0, H0), interpolation=cv2.INTER_CUBIC)

    t0 = time.time()
    boxes = boxes_full
    final = paste_faces(orig_bgr, recon_full, boxes) if boxes else recon_full
    # 高頻細節貼回（Muse #200）：主體區以原圖高頻（拉普拉斯）補回生成結果，保臉與雕刻紋理
    if subj_mask_full is not None:
        try:
            _sm = (cv2.resize(subj_mask_full, (W0, H0), interpolation=cv2.INTER_NEAREST) > 0)
            _og = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            _rg = cv2.cvtColor(final, cv2.COLOR_BGR2GRAY).astype(np.float32)
            _oh = _og - cv2.GaussianBlur(_og, (0, 0), 2)
            _rh = _rg - cv2.GaussianBlur(_rg, (0, 0), 2)
            _f = final.astype(np.float32)
            _add = (_oh - _rh)[:, :, None]
            final = np.clip(_f + np.where(_sm[:, :, None], _add, 0.0), 0, 255).astype(np.uint8)
        except Exception as _e:
            print(f"[recon] 高頻貼回略過（{_e}）")
    # 提亮改走生成後處理（Muse #198）：Leica LUT＋曝光補償，不靠生成提亮避免雕刻變形
    t_grade = time.time()
    lut_name = None
    try:
        ok0, buf0 = cv2.imencode(".jpg", final, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if ok0:
            import polish as _polish
            graded, lut_name = _polish.apply_scene_lut(buf0.tobytes(), strength=0.7)
            qc_fixed, lum0, lum1 = _polish.qc_brightness(graded)
            if qc_fixed is not None:
                graded = qc_fixed
            _g = cv2.imdecode(np.frombuffer(graded, np.uint8), cv2.IMREAD_COLOR)
            if _g is not None and _g.shape == final.shape:
                final = _g
    except Exception as _e:
        print(f"[recon] 後處理略過（{_e}）")
        lut_name = f"skip:{_e}"
    t_grade_s = round(time.time() - t_grade, 1)
    # 貼回自驗：IoU + 方向（#192）
    _ok, _note = _face_dir_check(final, boxes)
    print(f"[recon] {tag} face-check ok={_ok} {_note} lut={lut_name}")
    t_face = time.time() - t0
    ok_enc, buf = cv2.imencode(".jpg", final, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok_enc:
        raise RuntimeError("recon encode failed")
    info = {"tag": tag, "strength": float(strength), "controlnet_scale": CONTROLNET_SCALE,
            "prompt": pos, "negative": neg, "lut": lut_name,
            "subject_masked": subj_mask_full is not None,
            "faces_pasted": len(boxes), "face_check_ok": bool(_ok), "face_check_note": _note,
            "orig": [W0, H0], "work": [WW, HH],
            "t_prompt_s": round(t_prompt, 1), "t_load_s": round(t_load, 1),
            "t_gen_s": round(t_gen, 1), "t_face_s": round(t_face, 1), "t_grade_s": t_grade_s,
            "t_total_s": round(time.time() - t_all, 1)}
    return buf.tobytes(), info


def run_one(tag: str) -> dict:
    t_all = time.time()
    raw = open(f"out/line_{tag}_orig.jpg", "rb").read()
    strength = float(STRENGTH_BY_TAG.get(tag, DEFAULT_STRENGTH))
    jpeg, info = reconstruct(raw, strength=strength, tag=tag)
    orig_bgr = load_bgr(raw)
    final = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    H0, W0 = orig_bgr.shape[:2]
    WW, HH = info["work"]
    pos, neg = info["prompt"], info["negative"]
    boxes = [None] * info["faces_pasted"]
    _ok, _note = info["face_check_ok"], info["face_check_note"]
    t_prompt, t_load, t_gen, t_face = info["t_prompt_s"], info["t_load_s"], info["t_gen_s"], info["t_face_s"]

    os.makedirs("out", exist_ok=True)
    cv2.imwrite(f"out/recon_{tag}_before.jpg", orig_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(f"out/recon_{tag}_after.jpg", final, [cv2.IMWRITE_JPEG_QUALITY, 92])
    rec = {"tag": tag, "strength": strength, "prompt": pos, "negative": neg,
           "faces_pasted": len(boxes), "face_check_ok": bool(_ok), "face_check_note": _note,
           "orig": [W0, H0], "work": [WW, HH],
           "t_prompt_s": round(t_prompt, 1), "t_load_s": round(t_load, 1),
           "t_gen_s": round(t_gen, 1), "t_face_s": round(t_face, 1),
           "t_total_s": round(time.time() - t_all, 1)}
    with open("out/recon_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[recon] {tag} strength={strength} faces={len(boxes)} "
          f"prompt={t_prompt:.0f}s load={t_load:.0f}s gen={t_gen:.0f}s total={rec['t_total_s']:.0f}s")
    print(f"  positive: {pos[:140]}")
    return rec


def main():
    tags = sys.argv[1:] or ["ig911", "ig910", "ig915", "ig902", "ig912"]
    for t in tags:
        try:
            run_one(t)
        except Exception as e:
            import traceback
            print(f"!! {t} 失敗: {e}\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    main()
