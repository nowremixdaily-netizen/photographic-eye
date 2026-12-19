# -*- coding: utf-8 -*-
"""生成 6 個 33^3 .cube LUT（GR 三個 + Leica 三個），存 luts/。

參數來源（Muse 12-18 佇列）：
- GR_PositiveFilm：Ricoh GR Positive Film，日光街景預設，Sat+3~4／Contrast+3~4／
  Highlight-2（高光壓縮）／Shadow+4（暗部提升）／WB 偏暖 A7G3 → 飽和+22% 對比+18%。
- GR_KodakChrome：Kodak Chrome 暖陽。
- GR_NaturalNegative：陰天/人像，飽和-8% 暗部提亮。
- Leica_Classic：中調提亮、高光偏暖、對比+12%、飽和+8%（街景人像）。
- Leica_Modern：中性乾淨、綠色收斂、對比略平（建築）。
- Leica_M9：紅藍加深變厚、曝光略壓、黑位扎實（夜景）。

執行：python make_luts.py
"""
from __future__ import annotations

import colorsys
from pathlib import Path

import numpy as np

SIZE = 33
OUT_DIR = Path(__file__).resolve().parent / "luts"

# gamma<1 中調提亮；lift 暗部提升；contrast 對比倍率；knee/knee_slope 高光壓縮；
# sat 飽和倍率；hue_shift 度；wb (R,G,B) 增益；exposure 曝光倍率；
# black_point 黑位（扎實）；red_blue_boost 紅藍加深倍率；highlight_warm 高光去藍量；
# green_converge 綠色收斂（G 為最大通道時拉向灰的比例）。
PRESETS = {
    "GR_PositiveFilm": dict(gamma=0.98, lift=0.015, contrast=1.18, knee=0.82,
                            knee_slope=0.55, sat=1.22, hue_shift=-2.0,
                            wb=(1.03, 1.00, 0.96), exposure=1.00, black_point=0.0,
                            red_blue_boost=1.00, highlight_warm=0.0, green_converge=0.0),
    "GR_KodakChrome": dict(gamma=0.96, lift=0.01, contrast=1.12, knee=0.80,
                           knee_slope=0.50, sat=1.18, hue_shift=-1.0,
                           wb=(1.06, 1.00, 0.93), exposure=1.00, black_point=0.0,
                           red_blue_boost=1.00, highlight_warm=0.0, green_converge=0.0),
    "GR_NaturalNegative": dict(gamma=0.94, lift=0.05, contrast=1.02, knee=0.88,
                               knee_slope=0.65, sat=0.92, hue_shift=0.0,
                               wb=(1.01, 1.00, 0.99), exposure=1.00, black_point=0.0,
                               red_blue_boost=1.00, highlight_warm=0.0, green_converge=0.0),
    "Leica_Classic": dict(gamma=0.90, lift=0.02, contrast=1.12, knee=0.83,
                          knee_slope=0.55, sat=1.08, hue_shift=0.0,
                          wb=(1.02, 1.00, 0.97), exposure=1.00, black_point=0.0,
                          red_blue_boost=1.00, highlight_warm=0.06, green_converge=0.0),
    "Leica_Modern": dict(gamma=1.00, lift=0.01, contrast=0.97, knee=0.88,
                         knee_slope=0.70, sat=1.00, hue_shift=0.0,
                         wb=(1.00, 1.00, 1.00), exposure=1.00, black_point=0.0,
                         red_blue_boost=1.00, highlight_warm=0.0, green_converge=0.35),
    "Leica_M9": dict(gamma=1.02, lift=0.0, contrast=1.10, knee=0.85,
                     knee_slope=0.60, sat=1.12, hue_shift=0.0,
                     wb=(1.00, 1.00, 1.00), exposure=0.96, black_point=0.03,
                     red_blue_boost=1.05, highlight_warm=0.0, green_converge=0.0),
}


def _apply(rgb: np.ndarray, p: dict) -> np.ndarray:
    """rgb: (N,3) float 0~1 → 套參數後 RGB。"""
    x = np.clip(rgb.astype(np.float64), 0.0, 1.0)
    # 曝光 + 黑位（M9 黑位扎實：扣掉黑點再拉滿）
    x = x * p["exposure"]
    bp = p["black_point"]
    if bp > 0:
        x = np.clip((x - bp) / max(1.0 - bp, 1e-6), 0.0, 1.0)
    # 色調曲線：gamma → 暗部 lift → 對比 S 曲線 → 高光壓縮
    # 對比以端點固定的 S 曲線實作（y=0/1 不動，避免線性對比把 <8% 暗部全壓黑）
    y = np.power(x, p["gamma"])
    if p["lift"] > 0:
        y = y + p["lift"] * (1.0 - y) ** 2
    _s = (p["contrast"] - 1.0) * 2.2
    y = y + _s * y * (1.0 - y) * (y - 0.5) * 2.0
    knee = p["knee"]
    y = np.where(y > knee, knee + (y - knee) * p["knee_slope"], y)
    y = np.clip(y, 0.0, 1.0)
    # WB 增益（GR A7G3 偏暖）
    y = y * np.asarray(p["wb"], dtype=np.float64)
    # 高光偏暖（Leica_Classic：亮部去藍）
    if p["highlight_warm"] > 0:
        luma = y.mean(axis=1, keepdims=True)
        f = np.clip((luma - 0.70) / 0.30, 0.0, 1.0)
        y[:, 2] = y[:, 2] * (1.0 - p["highlight_warm"] * f[:, 0])
    # 紅藍加深（Leica_M9）
    if p["red_blue_boost"] != 1.0:
        y[:, 0] *= p["red_blue_boost"]
        y[:, 2] *= p["red_blue_boost"]
    y = np.clip(y, 0.0, 1.0)
    # 飽和（相對 Rec601 luma）
    if p["sat"] != 1.0:
        luma = (0.299 * y[:, 0] + 0.587 * y[:, 1] + 0.114 * y[:, 2])[:, None]
        y = np.clip(luma + (y - luma) * p["sat"], 0.0, 1.0)
    # 綠色收斂（Leica_Modern：G 為最大通道時拉向灰）
    if p["green_converge"] > 0:
        gray = y.mean(axis=1)
        g_dom = (y[:, 1] > y[:, 0]) & (y[:, 1] > y[:, 2])
        y[g_dom, 1] = y[g_dom, 1] * (1.0 - p["green_converge"]) + gray[g_dom] * p["green_converge"]
    # Hue 微移（GR -1~-2°）
    if p["hue_shift"] != 0.0:
        d = p["hue_shift"] / 360.0
        out = np.empty_like(y)
        for i, (r, g, b) in enumerate(y):
            h, s, v = colorsys.rgb_to_hsv(float(r), float(g), float(b))
            out[i] = colorsys.hsv_to_rgb((h + d) % 1.0, s, v)
        y = out
    return np.clip(y, 0.0, 1.0)


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    axis = np.linspace(0.0, 1.0, SIZE)
    # .cube 順序：R 變化最快，其次 G，最後 B（b 外層）
    pts = np.array([(r, g, b) for b in axis for g in axis for r in axis], dtype=np.float64)
    for name, params in PRESETS.items():
        graded = _apply(pts, params)
        path = OUT_DIR / f"{name}.cube"
        lines = [
            f"TITLE \"{name}\"",
            f"LUT_3D_SIZE {SIZE}",
            "DOMAIN_MIN 0.0 0.0 0.0",
            "DOMAIN_MAX 1.0 1.0 1.0",
        ]
        lines += [f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in graded]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"wrote {path} ({len(graded)} entries)")


if __name__ == "__main__":
    main()
