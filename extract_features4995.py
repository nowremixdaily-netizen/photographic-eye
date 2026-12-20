# -*- coding: utf-8 -*-
"""4995 真標籤特徵擷取（Muse 12-20 真重訓前置）。

逐筆：下載 IG 原圖（media/?size=l，重試 3 次）→ CLIP ViT-B/32 embedding（批次 32）
→ YOLO11-seg 單次推理指標（n 人數 / crowd_ratio 聯集% / max_person_ratio 最大單人%）。
存 features4995.npz（codes/labels/emb/ind_n/ind_crowd/ind_max）與 extract_progress.json（可續跑）。
注意：推論期 scoring._crowd_indicators 用分片版（較準），訓練用單次版（速度取捨）；
兩者同義、數值略異，CV 在訓練特徵內評估。下載失敗/解碼失敗自動略過並記錄於 progress。
"""
import sys, os, io, json, time, urllib.request
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np

LABEL_ORDER = ["remove", "keep", "grade_only"]
LABELS = {v: i for i, v in enumerate(LABEL_ORDER)}

def load_labels(path="labels4995.txt"):
    codes, labels = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            code, lab = line.rsplit(":", 1)
            if lab not in LABELS:
                continue
            codes.append(code.strip())
            labels.append(LABELS[lab])
    return codes, np.array(labels, dtype=np.int64)

def download(code, tries=3):
    url = f"https://www.instagram.com/p/{code}/media/?size=l"
    last = None
    for _ in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
            raw = urllib.request.urlopen(req, timeout=60).read()
            if not raw.startswith(b"\xff\xd8"):
                raise ValueError(f"not jpeg head={raw[:8]!r} len={len(raw)}")
            return raw
        except Exception as e:
            last = e
            time.sleep(2)
    raise RuntimeError(f"download fail {code}: {last}")

def main():
    import scoring, declutter, cv2, torch
    from PIL import Image
    from ultralytics import YOLO

    codes, y = load_labels()
    print(f"labels={len(codes)} dist={ {LABEL_ORDER[i]: int((y==i).sum()) for i in range(3)} }", flush=True)

    PROG = "extract_progress.json"
    done = {}
    if os.path.exists(PROG):
        try:
            done = {k: v for k, v in json.load(open(PROG, encoding="utf-8")).items()}
            print(f"resume: {len(done)} already done", flush=True)
        except Exception:
            done = {}

    cm, cp, cdev = scoring._get_clip()
    yolo = YOLO(declutter.YOLO_WEIGHTS)
    BATCH = 32
    embs, inds = [], []
    kept_codes, kept_y, skipped = [], [], []
    t_start = time.time()

    todo = [(i, c) for i, c in enumerate(codes) if c not in done]
    print(f"todo={len(todo)}", flush=True)
    for bi in range(0, len(todo), BATCH):
        batch = todo[bi:bi + BATCH]
        raws, pil_imgs, ok_idx = [], [], []
        for idx, code in batch:
            if done.get(code) == "ok":
                continue
            try:
                raw = download(code)
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                raws.append(raw); pil_imgs.append(img); ok_idx.append(idx)
            except Exception as e:
                done[code] = f"err:{e}"[:120]
                skipped.append(code)
                print(f"SKIP {code}: {e}", flush=True)
        if not pil_imgs:
            continue
        # CLIP batch
        try:
            inp = cp(text=["a photo"] * len(pil_imgs), images=pil_imgs, return_tensors="pt", padding=True)
            inp = {k: v.to(cdev) for k, v in inp.items() if hasattr(v, "to")}
            with torch.no_grad():
                out = cm(**inp)
            ie = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
            emb_np = ie.float().cpu().numpy()
        except Exception as e:
            print(f"CLIP_BATCH_FAIL {e}", flush=True)
            emb_np = np.zeros((len(pil_imgs), 512), dtype=np.float32)
        # YOLO single-pass per image
        for j, idx in enumerate(ok_idx):
            code = codes[idx]
            try:
                bgr = cv2.imdecode(np.frombuffer(raws[j], np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError("decode none")
                H, W = bgr.shape[:2]
                res = yolo.predict(bgr, conf=0.25, imgsz=declutter.YOLO_IMGSZ,
                                   retina_masks=True, verbose=False)[0]
                n = 0; mx = 0.0
                union = np.zeros((H, W), dtype=bool)
                if res.boxes is not None and len(res.boxes):
                    cls = res.boxes.cls.cpu().numpy()
                    masks = res.masks.data.cpu().numpy() if res.masks is not None else None
                    boxes = res.boxes.xyxy.cpu().numpy()
                    for k in range(len(cls)):
                        if int(cls[k]) != 0:
                            continue
                        n += 1
                        if masks is not None:
                            m = masks[k] > 0.5
                            union |= m
                            mx = max(mx, float(m.mean() * 100))
                        else:
                            x1, y1, x2, y2 = boxes[k]
                            mx = max(mx, max(0, x2 - x1) * max(0, y2 - y1) / (H * W) * 100)
                crowd = float(union.mean() * 100) if union.size else 0.0
                embs.append(emb_np[j].astype(np.float32))
                inds.append([n, crowd, mx])
                kept_codes.append(code); kept_y.append(int(y[idx]))
                done[code] = "ok"
            except Exception as e:
                done[code] = f"err:{e}"[:120]
                skipped.append(code)
                print(f"SKIP {code}: {e}", flush=True)
        if (bi // BATCH) % 20 == 0 or bi + BATCH >= len(todo):
            el = time.time() - t_start
            rate = (len(kept_codes)) / max(el, 1)
            print(f"progress kept={len(kept_codes)} skipped={len(skipped)} elapsed={el:.0f}s rate={rate:.2f}/s eta={(len(todo)-len(kept_codes)-len(skipped))/max(rate,0.01)/60:.1f}min", flush=True)
            json.dump(done, open(PROG, "w", encoding="utf-8"))
    json.dump(done, open(PROG, "w", encoding="utf-8"))
    E = np.stack(embs).astype(np.float32) if embs else np.zeros((0, 512), np.float32)
    I = np.array(inds, dtype=np.float32) if inds else np.zeros((0, 3), np.float32)
    np.savez_compressed("features4995.npz", codes=np.array(kept_codes), y=np.array(kept_y, dtype=np.int64),
                        emb=E, ind=I)
    print(f"SAVED features4995.npz n={len(kept_codes)} skipped={len(skipped)} emb={E.shape} ind={I.shape}")
    print(f"dist={ {LABEL_ORDER[i]: int((np.array(kept_y)==i).sum()) for i in range(3)} }")

if __name__ == "__main__":
    main()
