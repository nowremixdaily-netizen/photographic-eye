# -*- coding: utf-8 -*-
"""攝影眼 — 照片修圖模組 v2

對症下藥（B1）：根據評分回饋的弱項維度，動態調整各運算的力道。
新增：
  B2 曝光自動校正 — 依平均亮度 gamma 拉到目標區間
  B3 vibrance 飽和（低飽和像素補多、高飽和保護、膚色保護）
     + 色彩氛圍保護（夕陽/暖色調場景不自動白平衡破壞意境）

管線順序：
  EXIF 校正 → 噪點抑制(必要時) → 氛圍感知白平衡 → 曝光 gamma 校正
  → 色階拉伸 → CLAHE → vibrance → 銳化
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps

# ---------------------------------------------------------------- 讀入
def _load_bgr(image_bytes: bytes) -> np.ndarray:
    pil = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes)))
    rgb = np.asarray(pil.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------- 基礎運算
def _gray_world_wb(bgr: np.ndarray, gain: float = 1.0) -> np.ndarray:
    """灰世界白平衡。gain=0 不做、1 全做、中間值做部分校正（氛圍保護）。"""
    if gain <= 0.02:
        return bgr
    f = bgr.astype(np.float64)
    means = f.reshape(-1, 3).mean(axis=0)
    gray = means.mean()
    if gray <= 1e-6:
        return bgr
    raw_gains = gray / np.maximum(means, 1e-3)
    full = np.clip(raw_gains, 0.5, 2.0).reshape(1, 1, 3)
    neutral = np.array([1.0, 1.0, 1.0]).reshape(1, 1, 3)
    g = full * gain + neutral * (1.0 - gain)  # 增益插值
    return np.clip(f * g, 0, 255).astype(np.uint8)


def _auto_exposure(bgr: np.ndarray, strength: float,
                   target: float = 0.48,
                   gamma_lo: float = 0.55, gamma_hi: float = 1.9) -> np.ndarray:
    """B2：量測平均亮度，gamma 拉到目標區間，保護高光不爆。"""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    mean_l = float(lab[:, :, 0].mean()) / 255.0  # 0~1
    if 0.42 <= mean_l <= 0.56:  # 已健康 → 不動
        return bgr
    eps = 1e-4
    gamma = np.log(max(target, eps)) / np.log(max(mean_l, eps))
    gamma = float(np.clip(gamma, gamma_lo, gamma_hi)) * (1.0 + 0.25 * (strength - 1.0))
    # 修正方向：new = old^gamma（gamma<1 提亮、>1 壓暗）
    # 舊版的 x^(1/gamma) 是反的——暗照愈救愈暗（2026-12-10 修正）
    lut = (np.linspace(0, 1, 256) ** max(gamma, 1e-3) * 255).astype(np.uint8)
    lab[:, :, 0] = cv2.LUT(lab[:, :, 0], lut)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _lift_shadows_only(bgr: np.ndarray, strength: float, target: float = 0.34,
                       _deep: bool = False) -> np.ndarray:
    """夜景專用（Muse 2026-12-15 維港夜景過曝修正）：只提陰影暗部，高光/燈光區不動。

    先以 _auto_exposure 算全圖提亮版，再依原圖逐像素亮度混合：L>=0.45 全保留原圖，
    L<=0.15 全用提亮版，中間平滑過渡。避免整體 gamma 拉亮把燈光/招牌高光推爆。
    極暗原圖（均亮度 <0.10，Muse 驗收 ig133）gamma 下限放寬至 0.55 並在首輪後仍 <0.16
    時再提一輪（target 0.42）；高光依舊由混合權重保護不拉亮。
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lum = lab[:, :, 0].astype(np.float64) / 255.0
    _mean0 = float(lum.mean())
    lifted = _auto_exposure(bgr, strength=strength, target=target,
                            gamma_lo=(0.70 if _deep else (0.55 if _mean0 < 0.12 else 0.75)),
                            gamma_hi=1.35)
    w = np.clip((0.45 - lum) / 0.30, 0.0, 1.0)[:, :, None]
    out = np.clip(bgr.astype(np.float64) * (1.0 - w) + lifted.astype(np.float64) * w,
                  0, 255).astype(np.uint8)
    if _mean0 < 0.10 and not _deep:
        _m2 = float(cv2.cvtColor(out, cv2.COLOR_BGR2LAB)[:, :, 0].mean()) / 255.0
        if _m2 < 0.16:
            return _lift_shadows_only(out, strength=strength, target=0.42, _deep=True)
    return out


def _levels_stretch(bgr: np.ndarray, lo_p: float, hi_p: float) -> np.ndarray:
    out = bgr.astype(np.float64)
    for c in range(3):
        ch = out[:, :, c]
        lo, hi = np.percentile(ch, lo_p), np.percentile(ch, hi_p)
        if hi - lo < 1:
            continue
        out[:, :, c] = np.clip((ch - lo) * (255.0 / (hi - lo)), 0, 255)
    return out.astype(np.uint8)


def _clahe_l(bgr: np.ndarray, clip: float) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=float(np.clip(clip, 0.8, 4.0)),
                        tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def _vibrance(bgr: np.ndarray, scale: float) -> np.ndarray:
    """B3：低飽和像素補多、高飽和保護 + 膚色區域半量保護。

    膚色保護 = 增量減半（1 + Δ*0.5），不是整體 boost 乘 0.5
    （後者會把 boost 壓到 <1 → 反而去飽和 → 變灰，2026-12-10 修正）。
    """
    if scale <= 0.01:
        return bgr
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float64)
    s = hsv[:, :, 1]
    # 低飽和的加得多（(255-S)/255 權重）、已經很飽的幾乎不動
    # 膚色（含暖色燈光誤判）只吃一半「增量」，永遠不會低於 1.0
    skin = _skin_mask(bgr)
    delta = (scale - 1.0) * ((255.0 - s) / 255.0) * (1.0 - 0.5 * skin)
    hsv[:, :, 1] = np.clip(s * (1.0 + delta), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _soft_highlights(bgr: np.ndarray, knee: float = 0.88) -> np.ndarray:
    """高光柔壓（Muse ig01 天空死白修正）：>knee 的亮部軟壓縮，
    把死白 255 拉回 ~245 附近保留雲層細節；中暗部完全不動（無 HDR 味）。"""
    x = bgr.astype(np.float64) / 255.0
    # 軟肩：y = x (x<=knee)；y = knee + (1-knee)*(1-exp(-(x-knee)/(1-knee)))
    over = np.maximum(x - knee, 0.0)
    y = np.where(x <= knee, x,
                 knee + (1.0 - knee) * (1.0 - np.exp(-over / max(1e-6, 1.0 - knee))))
    return np.clip(y * 255.0, 0, 255).astype(np.uint8)


def _sky_tone(bgr: np.ndarray) -> np.ndarray:
    """天空壓色（Muse v9 #6）：近白低飽和亮部（死白天空）→ 淡藍灰帶層次。
    只作用 V>230 且 S<45 的像素（BGR: 藍通道=0 加強、紅通道=2 微降），其餘不動。

    陰霧天守衛（Muse ig34 驗收 2026-12-15）：近白霧氣佔畫面 >30% 時整步跳過，
    禁止把霧天換成藍天、保留霧氣；一般情況遮罩經羽化混合，避免 JPEG 區塊邊界
    出現矩形色塊（ig34 天空藍色塊根因：硬門檻逐像素切換＋區塊雜訊）。
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float64)
    m = (hsv[:, :, 2] > 230) & (hsv[:, :, 1] < 45)
    if m.sum() < 200:
        return bgr
    if float(m.mean()) > 0.30:
        return bgr  # 大面積霧氣/陰天：保留霧氣，不換藍天
    tinted = bgr.astype(np.float64)
    tinted[m, 0] = np.clip(tinted[m, 0] * 1.07 + 4, 0, 255)   # B 藍 ↑
    tinted[m, 2] = np.clip(tinted[m, 2] * 0.97, 0, 255)       # R 微降
    mf = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3)[:, :, None]
    out = bgr.astype(np.float64) * (1.0 - mf) + tinted * mf
    return np.clip(out, 0, 255).astype(np.uint8)


def _unsharp(bgr: np.ndarray, amount: float, radius: int = 3) -> np.ndarray:
    blur = cv2.GaussianBlur(bgr, (0, 0), radius)
    return cv2.addWeighted(bgr, 1 + amount, blur, -amount, 0)


def _denoise(bgr: np.ndarray, h: float = 6.0) -> np.ndarray:
    """噪點抑制（只在技術評審說髒的時候用，避免糊掉細節）。"""
    return cv2.fastNlMeansDenoisingColored(bgr, None, h, h, 7, 21)


# ---------------------------------------------------------------- B4 風格
def _skin_mask(bgr: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    return ((ycrcb[:, :, 1] > 135) & (ycrcb[:, :, 1] < 180) &
            (ycrcb[:, :, 2] > 85) & (ycrcb[:, :, 2] < 135) &
            (ycrcb[:, :, 0] > 60)).astype(np.float64)


def _s_curve(bgr: np.ndarray, contrast: float) -> np.ndarray:
    """溫和的 S 曲線（亮部微提、暗部微壓）。"""
    lut = np.linspace(0, 1, 256)
    lut = 0.5 + (lut - 0.5) * (1 + contrast)
    lut = np.clip(lut, 0, 1) * 255
    return cv2.LUT(bgr, lut.astype(np.uint8))


def _style_vivid(bgr: np.ndarray) -> np.ndarray:
    """鮮豔版（收斂版）：溫和 vibrance + 輕對比。寧可不足，不要過頭。"""
    out = _vibrance(bgr, scale=1.28)
    out = _s_curve(out, contrast=0.07)
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float64)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.02 + 2, 0, 255)  # 微亮
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _style_cinema(bgr: np.ndarray) -> np.ndarray:
    """電影感版（收斂版）：輕 teal-orange 調色（膚色保護）。"""
    f = bgr.astype(np.float32)
    b, g, r = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
    shadow_w = np.clip(1.0 - lum * 1.5, 0, 1)   # 暗部權重
    high_w = np.clip(lum * 1.5 - 0.45, 0, 1)   # 亮部權重
    skin = _skin_mask(bgr).astype(np.float32)
    tint_scale = (1.0 - 0.6 * skin)            # 膚色只吃 40% 調色
    b = b + 7 * shadow_w * tint_scale          # 暗部 → teal
    r = r + 10 * high_w * tint_scale           # 亮部 → 暖
    g = g + 2 * high_w * tint_scale
    out = np.stack([b, g, r], axis=2)
    # 輕微降飽和（電影感中間調沉穩）
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(out_u8, cv2.COLOR_BGR2HSV).astype(np.float64)
    sat_scale = 0.96 + 0.04 * lum  # (h, w)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_scale, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return _s_curve(out, contrast=0.08)


STYLES = {
    "自然": lambda img: img,
    "鮮豔": _style_vivid,
    "電影感": _style_cinema,
}


def apply_style(jpeg_bytes: bytes, style_name: str) -> Optional[bytes]:
    """把已修好的照片套上指定風格，回傳 JPEG bytes。'自然' 原樣回傳。"""
    if style_name == "自然":
        return jpeg_bytes
    fn = STYLES.get(style_name)
    if fn is None:
        return None
    try:
        out = fn(_load_bgr(jpeg_bytes))
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return buf.tobytes() if ok else None
    except Exception:
        return None


def qc_brightness(jpeg_bytes: bytes,
                  min_lum: float = 0.36,
                  target: float = 0.42) -> tuple[Optional[bytes], float, float]:
    """輸出把關：量測成品亮度，偏暗就二次提亮。

    回傳 (新JPEG或None(不需提亮), 提亮前亮度, 提亮後亮度)。
    """
    try:
        bgr = _load_bgr(jpeg_bytes)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        lum = float(lab[:, :, 0].mean()) / 255.0
        if lum >= min_lum:
            return None, lum, lum
        # 夜景把關（2026-12-15）：平均偏暗但存在真高光（燈光/招牌/水面反光）→ 不整體拉亮，避免過曝
        if lum < 0.25 and float((lab[:, :, 0] > 204).mean()) > 0.004:
            return None, lum, lum
        lifted = _auto_exposure(bgr, strength=1.0, target=target,
                                gamma_lo=0.75, gamma_hi=1.5)
        lab2 = cv2.cvtColor(lifted, cv2.COLOR_BGR2LAB)
        lum2 = float(lab2[:, :, 0].mean()) / 255.0
        ok, buf = cv2.imencode(".jpg", lifted, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            return None, lum, lum
        return buf.tobytes(), lum, lum2
    except Exception:
        return None, -1.0, -1.0


# ---------------------------------------------------------------- 場景 LUT（Muse ig71-80）
# 依場景自動選檔：夜景通透（平均亮度<0.20）/ 日光暖陽（暖色偏重）/ 陰天清新（其餘）。
# LUT 以參數化曲線實作（每通道 gamma＋暗部提升＋高光柔肩），強度 60–80% 與原圖混合避免過飽和，
# 膚色區域混合再降（膚色保護）；黑白圖（平均飽和<10）改中性亮度曲線保留黑白。
_LUT_PRESETS = {
    # ig81-90 加強版（Muse：上批太保守看不出差異）：曲線對比加深、飽和幅度拉大，仍以混合強度控管不過飽和
    "日光暖陽": {"gamma_bgr": (1.12, 0.96, 0.88), "lift": 0.01, "sat": 1.22},
    "夜景通透": {"gamma_bgr": (0.92, 1.00, 1.02), "lift": 0.08, "sat": 1.15},
    "陰天清新": {"gamma_bgr": (0.90, 1.00, 1.05), "lift": 0.02, "sat": 0.88},
}


def _lut_curve(x: np.ndarray, gamma: float, lift: float, knee: float = 0.85) -> np.ndarray:
    y = np.power(np.clip(x, 0.0, 1.0), gamma)
    if lift > 0:
        y = y + lift * (1.0 - y) ** 2
    y = np.where(y > knee, knee + (y - knee) * 0.55, y)
    return np.clip(y, 0.0, 1.0)


# ---------------------------------------------------------------- GR / Leica 6 LUT（Muse 12-18）
# luts/*.cube 由 make_luts.py 生成（33^3）。規則選檔：夜景 Leica_M9／暖陽 GR_KodakChrome／
# 日光街景 GR_PositiveFilm 或 Leica_Classic／人像 Leica_Modern 或 GR_NaturalNegative／陰天 GR_NaturalNegative。
# 以 60–80% 強度與原圖混合、膚色保護（既有 _skin_mask 降混合）；強光（近白 >2%）時膝點壓縮＋強度上限 65%。
_LUT_DIR = Path(__file__).resolve().parent / "luts"
GR_LEICA_LUTS = ["GR_PositiveFilm", "GR_KodakChrome", "GR_NaturalNegative",
                 "Leica_Classic", "Leica_Modern", "Leica_M9"]
_CUBE_CACHE: dict = {}


def _load_cube(name: str):
    """讀 luts/<name>.cube，回 (size,size,size,3) 陣列（索引 [b,g,r]，RGB 值）；缺檔回 None。"""
    if name in _CUBE_CACHE:
        return _CUBE_CACHE[name]
    path = _LUT_DIR / f"{name}.cube"
    cube = None
    if path.is_file():
        try:
            size = None
            vals = []
            for line in path.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                if s.upper().startswith("LUT_3D_SIZE"):
                    size = int(s.split()[-1])
                    continue
                if s[0].isdigit() or s[0] in "+-.":
                    parts = s.split()
                    if len(parts) >= 3:
                        vals.append([float(parts[0]), float(parts[1]), float(parts[2])])
            if size and len(vals) == size ** 3:
                cube = np.asarray(vals, dtype=np.float32).reshape(size, size, size, 3)
        except Exception:
            cube = None
    _CUBE_CACHE[name] = cube
    return cube


def _apply_cube_rgb(x_rgb: np.ndarray, cube: np.ndarray) -> np.ndarray:
    """x_rgb (H,W,3) float 0~1 → 三線性插值套 LUT，回同形 float。"""
    size = cube.shape[0]
    pos = np.clip(x_rgb, 0.0, 1.0) * (size - 1)
    i0 = np.floor(pos).astype(np.int32)
    np.clip(i0, 0, size - 2, out=i0)
    f = pos - i0
    r0, g0, b0 = i0[:, :, 0], i0[:, :, 1], i0[:, :, 2]
    fr, fg, fb = f[:, :, 0][:, :, None], f[:, :, 1][:, :, None], f[:, :, 2][:, :, None]
    c000 = cube[b0, g0, r0]; c100 = cube[b0, g0, r0 + 1]
    c010 = cube[b0, g0 + 1, r0]; c110 = cube[b0, g0 + 1, r0 + 1]
    c001 = cube[b0 + 1, g0, r0]; c101 = cube[b0 + 1, g0, r0 + 1]
    c011 = cube[b0 + 1, g0 + 1, r0]; c111 = cube[b0 + 1, g0 + 1, r0 + 1]
    c00 = c000 * (1 - fr) + c100 * fr
    c10 = c010 * (1 - fr) + c110 * fr
    c01 = c001 * (1 - fr) + c101 * fr
    c11 = c011 * (1 - fr) + c111 * fr
    c0 = c00 * (1 - fg) + c10 * fg
    c1 = c01 * (1 - fg) + c11 * fg
    return np.clip(c0 * (1 - fb) + c1 * fb, 0.0, 1.0)


def apply_scene_lut(image_bytes: bytes, strength: float = 0.8, lut_name: Optional[str] = None) -> tuple[bytes, str]:
    """依場景選 LUT 混合原圖，回傳 (JPEG bytes, LUT 名稱@強度%)。失敗回原圖與「未套用」。"""
    try:
        bgr = _load_bgr(image_bytes)
    except Exception:
        import traceback
        traceback.print_exc()
        return image_bytes, "未套用(讀取失敗)"
    try:
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        lum = float(lab[:, :, 0].mean()) / 255.0
        means = bgr.reshape(-1, 3).mean(axis=0)  # B G R
        warm = float(means[2] - means[0])
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        sat_mean = float(hsv[:, :, 1].mean())
        dark_frac = float((lab[:, :, 0] < 38).mean())  # L<0.15 的暗像素佔比（夜景招牌亮、均值被拉高時的判準）
        _is_night = lum < 0.20 or (lum < 0.30 and dark_frac > 0.35)
        _neutral_pre = sat_mean < 10.0  # 黑白圖
        _hl_pre = float((lab[:, :, 0] > 235).mean())
        try:
            _skin_frac = float(_skin_mask(bgr).mean())
        except Exception:
            _skin_frac = 0.0
        # GR/Leica 6 LUT 規則選檔（Muse 12-18）：夜景→Leica_M9；暖陽→GR_KodakChrome；
        # 人像（膚色佔比高）→Leica_Modern；日光街景→GR_PositiveFilm 或 Leica_Classic（高飽和）；
        # 陰天/其餘→GR_NaturalNegative。lut_name 指定合法檔名時強制套用。
        if lut_name and lut_name in GR_LEICA_LUTS:
            _cube_name = lut_name
        elif _is_night:
            _cube_name = "Leica_M9"
        elif _neutral_pre:
            _cube_name = "Leica_Modern"
        elif warm > 18:
            _cube_name = "GR_KodakChrome"
        elif _skin_frac > 0.06:
            _cube_name = "Leica_Modern"
        elif lum > 0.34 and sat_mean > 55:
            _cube_name = "Leica_Classic"
        elif lum > 0.34:
            _cube_name = "GR_PositiveFilm"
        else:
            _cube_name = "GR_NaturalNegative"
        _cube = _load_cube(_cube_name)
        if _cube is not None:
            try:
                _x_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
                _graded = _apply_cube_rgb(_x_rgb, _cube)
                if _neutral_pre:  # 黑白圖：只取 LUT 亮度結果保黑白，不引入色偏
                    _g = _graded.mean(axis=2, keepdims=True)
                    _graded = np.repeat(_g, 3, axis=2)
                _s_eff = float(np.clip(strength, 0.0, 0.8))
                if _hl_pre > 0.08:  # 極亮場景（ig161 演唱會/招牌高光洗白修正）：大面積近白時強壓縮會洗成灰白、階調盡失
                    # → 僅溫和膝點（0.90/斜率0.7）＋強度上限 50%，保留原圖高光階調；2% 強光守衛不觸發其上
                    _graded = np.where(_graded > 0.90, 0.90 + (_graded - 0.90) * 0.7, _graded)
                    _s_eff = min(_s_eff, 0.5)
                elif _hl_pre > 0.02:  # 強光守衛：膝點壓縮高光＋強度上限 65%（ig110 太陽不放大）
                    _graded = np.where(_graded > 0.78, 0.78 + (_graded - 0.78) * 0.5, _graded)
                    _s_eff = min(_s_eff, 0.65)
                _sk = cv2.GaussianBlur(_skin_mask(bgr).astype(np.float32), (0, 0), 2)[:, :, None]
                _w = _s_eff * (1.0 - 0.65 * _sk)
                _out_rgb = np.clip(_x_rgb * (1.0 - _w) + _graded * _w, 0.0, 1.0) * 255.0
                _out_bgr = cv2.cvtColor(_out_rgb.astype(np.uint8), cv2.COLOR_RGB2BGR)
                _ok, _buf = cv2.imencode(".jpg", _out_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if _ok:
                    return _buf.tobytes(), (_cube_name + "(黑白中性)" if _neutral_pre else _cube_name) + f"@{int(round(_s_eff * 100))}%"
            except Exception:
                import traceback
                traceback.print_exc()
        if _is_night:
            name = "夜景通透"
        elif warm > 18:
            name = "日光暖陽"
        else:
            name = "陰天清新"
        preset = _LUT_PRESETS[name]
        # 強光守衛（Muse 驗收 ig110 太陽過曝變大）：近白裁切像素 >2% 時 LUT 不拉亮、
        # 膝點降至 0.72 壓高光，避免太陽/燈光光暈被曲線推大
        _hl_frac = float((lab[:, :, 0] > 235).mean())
        _knee = 0.72 if _hl_frac > 0.02 else 0.85
        _lift = 0.0 if _hl_frac > 0.02 else preset["lift"]
        x = bgr.astype(np.float64) / 255.0
        graded = np.empty_like(x)
        neutral = sat_mean < 10.0  # 黑白圖：所有通道同曲線，不引入色偏
        for c in range(3):
            g = preset["gamma_bgr"][1] if neutral else preset["gamma_bgr"][c]
            graded[:, :, c] = _lut_curve(x[:, :, c], g, _lift, knee=_knee)
        if not neutral and preset["sat"] != 1.0:
            gray = graded.mean(axis=2, keepdims=True)
            graded = np.clip(gray + (graded - gray) * preset["sat"], 0.0, 1.0)
        skin = cv2.GaussianBlur(_skin_mask(bgr).astype(np.float32), (0, 0), 2)[:, :, None]
        w = float(np.clip(strength, 0.0, 1.0)) * (1.0 - 0.65 * skin)
        out = np.clip(x * (1.0 - w) + graded * w, 0.0, 1.0) * 255.0
        ok, buf = cv2.imencode(".jpg", out.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            return image_bytes, "未套用(編碼失敗)"
        return buf.tobytes(), (name + "(黑白中性)" if neutral else name) + f"@{int(round(float(np.clip(strength, 0.0, 1.0)) * 100))}%"
    except Exception:
        import traceback
        traceback.print_exc()
        return image_bytes, "未套用(套用失敗)"


# ---------------------------------------------------------------- B5 AI 超解析
_TOOLS_DIR = Path(__file__).resolve().parent / "tools"
_SR_EXE = _TOOLS_DIR / "realesrgan-ncnn-vulkan.exe"
_SR_MODEL = "realesrgan-x4plus"


def sr_restore(image_bytes: bytes, max_side: int = 2048) -> Optional[bytes]:
    """Real-ESRGAN 超解析修復（ncnn-vulkan，走 GPU）。

    4 倍超解析後縮回 max_side，兼具：雜訊/壓縮劣化移除、細節重建、銳利度。
    執行檔不存在時回傳 None（優雅降級）。
    """
    import subprocess
    import tempfile

    if not _SR_EXE.exists():
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="pe_sr_") as td:
            in_path = Path(td) / "in.png"
            out_path = Path(td) / "out.png"
            Image.open(io.BytesIO(image_bytes)).convert("RGB").save(in_path, "PNG")
            subprocess.run(
                [str(_SR_EXE), "-i", str(in_path), "-o", str(out_path),
                 "-n", _SR_MODEL, "-m", "models"],
                cwd=str(_TOOLS_DIR), timeout=120,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                check=True,
            )
            if not out_path.exists():
                return None
            bgr = cv2.imdecode(np.fromfile(out_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        h, w = bgr.shape[:2]
        if max(h, w) > max_side:
            ratio = max_side / max(h, w)
            bgr = cv2.resize(bgr, (max(1, int(w * ratio)), max(1, int(h * ratio))),
                            interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return buf.tobytes() if ok else None
    except Exception:
        return None


# ---------------------------------------------------------------- 主流程
def polish_image(image_bytes: bytes, feedback: Optional[dict] = None,
                strength: int = 2, max_side: int = 2048,
                jpeg_quality: int = 92) -> Optional[bytes]:
    """依回饋對症修圖。

    feedback: scoring.analyze_photo() 的結果；None 時用均衡預設。
    strength: 1 輕 / 2 標準 / 3 加強（整體乘數）。
    """
    try:
        bgr = _load_bgr(image_bytes)
    except Exception:
        import traceback
        traceback.print_exc()
        return None

    st = min(1.5, max(0.6, strength / 2.0))  # 1→0.5, 2→1.0, 3→1.5
    fb = feedback or {}
    weak = set(fb.get("weak", []))
    healthy = len(weak) == 0

    def need(dim: str) -> float:
        """大眾審美檔：好照片也吃 0.85 力道（現代通透感）；
        有弱項的照片：弱項 1.0、其他 0.7。"""
        if healthy:
            return 0.85
        return 1.0 if dim in weak else 0.7

    try:
        h, w = bgr.shape[:2]
        if max(h, w) > max_side:
            ratio = max_side / max(h, w)
            bgr = cv2.resize(bgr, (max(1, int(w * ratio)),
                                   max(1, int(h * ratio))), interpolation=cv2.INTER_AREA)

        # 0) 噪點抑制（技術評審覺得偏髒就做；暗照提亮後雜訊會現形）
        noise_score = fb.get("noise", 70)
        if noise_score < 65:
            bgr = _denoise(bgr, h=4.0 + (65 - noise_score) * 0.12)

        # 1) 氛圍感知白平衡：好照片完全不動（gray-world 會把暖色調洗成灰）
        means = bgr.reshape(-1, 3).mean(axis=0)  # B G R
        warm_cast = float(means[2] - means[0])   # R - B
        if healthy:
            wb_gain = 0.0
        elif warm_cast > 22:  # 有意境的暖色調（夕陽/黃昏/燈光）只做 25% 校正
            wb_gain = 0.25
        elif "exposure" in weak or "color" in weak:
            wb_gain = 0.85 * need("color")
        else:
            wb_gain = 0.45
        bgr = _gray_world_wb(bgr, gain=wb_gain)

        # 2) 大眾風陰影微開（現代通透感）— 所有偏暗照片都提亮
        #    （舊的 moody_dark 封鎖已移除：灰化真兇是 vibrance bug，已修；
        #     現在提亮+vibrance 補償 = 鮮活不灰）
        lab_chk = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        lum_mean = float(lab_chk[:, :, 0].mean()) / 255.0
        # 強光場景（Muse 驗收 ig110：太陽過曝變大）：近白裁切像素 >2% 時不整體拉亮，
        # 只提陰影＋後段壓高光，避免過曝光暈被提亮放大
        _hl_frac = float((lab_chk[:, :, 0] > 235).mean())
        _strong_light = _hl_frac > 0.02
        if "exposure" in weak:
            if lum_mean < 0.20 or _strong_light:
                bgr = _lift_shadows_only(bgr, strength=st, target=0.36)  # 夜景/強光：只提陰影保高光
            else:
                bgr = _auto_exposure(bgr, strength=st)  # 目標 0.48 全額
        elif lum_mean < 0.42:
            if lum_mean < 0.20 or _strong_light:
                # 夜景（維港夜景過曝修正 2026-12-15）：壓高光保燈光細節，不整體拉亮
                bgr = _lift_shadows_only(bgr, strength=st, target=0.34)
            else:
                # 大眾風：一律提亮到現代通透感（深夜目標略低防爆噪）
                tgt = 0.42 if lum_mean >= 0.25 else 0.40
                bgr = _auto_exposure(bgr, strength=st, target=tgt,
                                      gamma_lo=0.80, gamma_hi=1.45)

        # 3) 色階拉伸（曝光真的弱才做；夜景會被拉成灰）
        if "exposure" in weak and lum_mean < 0.12:
            stretch = need("exposure")
            bgr = _levels_stretch(bgr,
                                  lo_p=0.7 - 0.2 * stretch,
                                  hi_p=99.4 - 0.1 * stretch)

        # 4) CLAHE — 2026-12-12 診斷：CLAHE 會做出「HDR 味」，好照片完全不做；
        #    只有曝光弱項才補一點局部對比（clip ≤ 1.0），避免壓黑陰影/路面黑斑
        over_bright = lum_mean > 0.56
        if healthy or over_bright:
            clahe_clip = 0.0
        else:
            clahe_clip = 0.6 + 0.4 * need("exposure")
        if clahe_clip > 0:
            bgr = _clahe_l(bgr, clip=clahe_clip * st)

        # 4.5) 輕 S 曲線 — 柔和對比（2026-12-12：0.07→0.04→0.02，不壓黑）
        if not over_bright:
            bgr = _s_curve(bgr, contrast=0.02 * st)

        # 4.7) 高光柔壓（Muse ig01：天空死白拉回細節；只壓 >0.88 亮部；強光 2–8% 膝點 0.82，
        # 極亮 >8%（ig161 演唱會/招牌）只用預設 0.88——大面積近白再強壓只會洗成灰白失階調）
        bgr = _soft_highlights(bgr, knee=(0.82 if (_strong_light and _hl_frac <= 0.08) else 0.88))
        # 4.8) 天空壓色：死白低飽和亮部 → 淡藍灰（陰天也要有層次）
        bgr = _sky_tone(bgr)

        # 5) vibrance — 2026-12-12：鮮明boost 0.28→0.18（約 -36%，紅燈籠不溢色）
        sat_scale = (1.0 + 0.18 * st) if healthy else \
            (1.0 + 0.22 * need("color") * st)
        bgr = _vibrance(bgr, scale=sat_scale)

        # 6) 銳化 — 大眾風乾淨銳利；噪點多時收斂
        sharp_amt = (0.45 * st) if healthy else \
            (0.25 + 0.45 * need("sharpness")) * st
        if fb.get("noise", 70) < 55:
            sharp_amt *= 0.7
        bgr = _unsharp(bgr, amount=sharp_amt)

        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        if not ok:
            return None
        return buf.tobytes()
    except Exception:
        import traceback
        traceback.print_exc()
        return None
