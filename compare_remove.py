# -*- coding: utf-8 -*-
r"""Compare person-removal: run photography-eye declutter on an image, then
use local Ollama VLM (qwen2.5vl) to judge removal quality vs an optional
reference (e.g. Grok result). Produces a side-by-side image + text report.

Usage:
  C:\Users\V\.venvs\photography-eye-ai\Scripts\python.exe compare_remove.py <input.jpg> [reference.jpg] [--outdir DIR]

Outputs (in outdir, default: C:\Users\V\money):
  compare_pe_reprocessed.jpg   - our removal result
  compare_report.txt           - VLM check report
  compare_4panel.jpg           - montage (input/ref/ours-old?/ours-new) when possible
"""
import argparse
import base64
import io
import json
import os
import sys
import time
import urllib.request

from PIL import Image, ImageDraw, ImageFont
import numpy as np

WORKDIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, WORKDIR)
os.chdir(WORKDIR)

import scoring  # noqa: E402
import declutter  # noqa: E402

OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434/api/chat")
VLM_MODEL = os.environ.get("VLM_MODEL", scoring.DEFAULT_MODEL)


def vlm_ask(img_path: str, prompt: str) -> str:
    b = open(img_path, "rb").read()
    im = Image.open(io.BytesIO(b)).convert("RGB")
    im.thumbnail((1280, 1280))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode()
    payload = {
        "model": VLM_MODEL,
        "messages": [{"role": "user", "content": prompt, "images": [b64]}],
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 350},
    }
    req = urllib.request.Request(OLLAMA, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    resp = urllib.request.urlopen(req, timeout=180)
    data = json.loads(resp.read())
    return (data.get("message") or {}).get("content", "").strip()


def run_removal(raw: bytes, model: str):
    scene = scoring.analyze_scene(raw, model=model)
    bgr = declutter.cv2_rgb_to_bgr(np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")))
    clutter_types = list((scene or {}).get("clutter_classes") or [])
    is_about_people = bool((scene or {}).get("is_about_people", True))
    distracting_people = bool((scene or {}).get("distracting_people", False))
    if distracting_people and not is_about_people and "person" not in clutter_types:
        clutter_types.append("person")
    aggressive_people = bool((not is_about_people) and ("person" in clutter_types))
    info = {
        "scene": scene,
        "clutter_types": clutter_types,
        "is_about_people": is_about_people,
        "distracting_people": distracting_people,
        "aggressive_people": aggressive_people,
        "removed": [],
        "seconds": 0.0,
        "changed": False,
    }
    if clutter_types and not (is_about_people and all(t == "person" for t in clutter_types)):
        t0 = time.time()
        cleaned, removed = declutter.declutter_full(
            bgr, clutter_types,
            passes=3 if aggressive_people else 1,
            aggressive_people=aggressive_people)
        info["seconds"] = round(time.time() - t0, 2)
        info["removed"] = removed or []
        if cleaned is not None and removed:
            info["changed"] = True
            out = declutter.cv2_bgr_to_rgb(cleaned)
            buf = io.BytesIO()
            Image.fromarray(out).save(buf, "JPEG", quality=95)
            return buf.getvalue(), info
    return raw, info


def make_montage(items, out_path):
    # items: [(label, path)]
    loaded = []
    for label, p in items:
        if p and os.path.exists(p):
            loaded.append((label, Image.open(p).convert("RGB"), p))
    if not loaded:
        return None
    H = 820
    resized = []
    for label, im, p in loaded:
        w = int(im.size[0] * H / im.size[1])
        resized.append((label, im.resize((w, H), Image.LANCZOS), os.path.basename(p)))
    cols = 2 if len(resized) > 1 else 1
    rows = (len(resized) + cols - 1) // cols
    pad = 16
    label_h = 52
    col_ws = [max((resized[r * cols + c][1].size[0] if r * cols + c < len(resized) else 0) for r in range(rows)) for c in range(cols)]
    W = sum(col_ws) + pad * (cols + 1)
    Htot = rows * (H + label_h) + pad * (rows + 1)
    canvas = Image.new("RGB", (W, Htot), (28, 28, 28))
    draw = ImageDraw.Draw(canvas)
    font = None
    for fp in [r"C:\Windows\Fonts\msjh.ttc", r"C:\Windows\Fonts\arial.ttf"]:
        if os.path.exists(fp):
            try:
                font = ImageFont.truetype(fp, 22)
                break
            except Exception:
                pass
    if font is None:
        font = ImageFont.load_default()
    for idx, (label, im, name) in enumerate(resized):
        r = idx // cols
        c = idx % cols
        x = pad + sum(col_ws[:c]) + pad * c
        y = pad + r * (H + label_h + pad)
        cell_w = col_ws[c]
        ix = x + (cell_w - im.size[0]) // 2
        draw.text((x, y), f"{label}", fill=(255, 230, 120), font=font)
        draw.text((x, y + 26), name[:80], fill=(210, 210, 210), font=font)
        canvas.paste(im, (ix, y + label_h))
    canvas.save(out_path, "JPEG", quality=92)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="original/has-people image path")
    ap.add_argument("reference", nargs="?", help="reference result (e.g. Grok) path")
    ap.add_argument("--outdir", default=r"C:\Users\V\money")
    ap.add_argument("--model", default=VLM_MODEL)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    raw = open(args.input, "rb").read()
    print(f"[1/4] scene+remove: {args.input}")
    out_bytes, info = run_removal(raw, model=args.model)
    out_path = os.path.join(args.outdir, "compare_pe_reprocessed.jpg")
    open(out_path, "wb").write(out_bytes)
    labels = {}
    for f in info["removed"]:
        labels[f.get("label", "?")] = labels.get(f.get("label", "?"), 0) + 1
    print(" scene:", info["scene"])
    print(" clutter_types:", info["clutter_types"], "aggressive_people:", info["aggressive_people"])
    print(" removed:", len(info["removed"]), "labels:", labels, "seconds:", info["seconds"])
    print(" saved:", out_path)

    prompt = ("看這張照片，回答（繁中、條列）：\n"
              "1) 畫面裡還看得到人物/路人嗎？大約幾個？位置？\n"
              "2) 有沒有移除痕跡（糊塊、殘影、變形、重複紋理）？哪裡？\n"
              "3) 背景/地面補得自然嗎？1-10分\n"
              "4) 整體觀感：像『真的沒人拍到』還是『修圖修掉人』？一句話。")

    report_lines = []
    report_lines.append("== photography-eye remove compare ==")
    report_lines.append(f"input: {args.input}")
    report_lines.append(f"reference: {args.reference or '(none)'}")
    report_lines.append(f"scene: {json.dumps(info['scene'], ensure_ascii=False)}")
    report_lines.append(f"clutter_types: {info['clutter_types']} aggressive_people={info['aggressive_people']}")
    report_lines.append(f"removed: {len(info['removed'])} labels={labels} seconds={info['seconds']}")
    report_lines.append("")

    checks = [("INPUT", args.input), ("PE_REPROCESSED", out_path)]
    if args.reference:
        checks.insert(1, ("REFERENCE", args.reference))

    print("[2/4] local VLM checks")
    for name, p in checks:
        print(f" - {name}")
        try:
            ans = vlm_ask(p, prompt)
        except Exception as e:
            ans = f"ERROR: {e}"
        report_lines.append(f"---- {name} ----")
        report_lines.append(f"path: {p}")
        report_lines.append(ans)
        report_lines.append("")

    report_path = os.path.join(args.outdir, "compare_report.txt")
    open(report_path, "w", encoding="utf-8").write("\n".join(report_lines))
    print(" saved:", report_path)

    print("[3/4] montage")
    montage_items = [("1 原圖/輸入", args.input)]
    if args.reference:
        montage_items.append(("2 參考(Grok等)", args.reference))
    montage_items.append((f"{len(montage_items)+1} 攝影眼新邏輯", out_path))
    montage_path = os.path.join(args.outdir, "compare_4panel.jpg")
    make_montage(montage_items, montage_path)
    print(" saved:", montage_path)

    print("[4/4] done")
    print(json.dumps({"out": out_path, "report": report_path, "montage": montage_path,
                      "removed": len(info["removed"]), "labels": labels}, ensure_ascii=False))


if __name__ == "__main__":
    main()
