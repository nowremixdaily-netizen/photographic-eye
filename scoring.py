# -*- coding: utf-8 -*-
"""攝影眼 — AI 照片評分模組 v2

雙評審制（A2）＋ 維度化評分（A1）＋ Ollama 強制 JSON（A3）：

- 大眾評審 pop   ：曝光 / 構圖 / 色彩 / 清晰 / 吸睛 五維度 + 總評
- 技術評審 tech  ：曝光 / 色彩 / 清晰 / 噪點 四維度 + 總評

合併 → 加權總分 + 各維度分數 +「待加強維度」清單（給修圖對症下藥）。
"""
from __future__ import annotations

import base64
import io
import json
import urllib.error
import urllib.request
from typing import Optional

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_MODEL = "qwen2.5vl:7b"
TIMEOUT = 180  # 秒

POP_PROMPT = """你是一位精通「大眾審美」的攝影評審，請從一般大眾的眼光評估這張照片。
請依「攝影眼構圖十則」評分（2026 構圖標準）：
一、唯一主體：先找到唯一主體，主體要第一眼可見；兩個同等強的興趣點搶戲要扣分。
二、減法優先：路人、車輛、路障、雜物、主體頭上長出的桿子/傘/招牌邊緣，凡搶注意力又與主體無關的都算干擾。
三、不預設居中：主體偏置三分交點最佳；居中只適合對稱建築、單一強主體、孤獨氛圍，無理由的居中要扣分。
四、視線留白：人物/動物/車輛面朝或移動方向的前方要留白；視線是隱形引導線，視線撞牆（前方貼邊）要扣分。
五、引導線：路、河岸、欄杆、影子、建築邊緣、曲線應把視線送到主體；把視線帶出畫面的線條是扣分項。
六、負空間：天空/水面/素牆比例要與主體平衡，有透氣感；過空或過擠都扣分。
七、層次深度：前景—中景—背景分明、前景框取增縱深；遠層應自然變淡（修得跟前景一樣銳利反而假）。
八、背景安靜：主體背後無穿頭線（線條從頭/身穿過）、無與主體同亮同色的干擾。
九、視覺重量：小而暗或鮮豔的元素重量大；左右上下配平才穩。
十、光線色彩：側光有立體感、光質柔和漸層；頂光平面化、硬光死白要扣分。
請給以下五個維度各一個 0-100 的整數分數。評分務必有鑑別度（大多數手機隨手拍落在 40-65，不要因禮貌給高分）：
- exposure：曝光與光線（嚴重偏暗/過曝、死黑爆白扣分；硬光平面、無立體感扣分）
- composition：構圖與主體（依十則一到九逐條檢視：唯一主體、三分偏置、視線留白、引導線、負空間、層次、背景安靜、重量平衡；干擾雜物多要扣分）
- color：色彩表現（單調灰暗扣分；有意境的色調不算扣分）
- sharpness：清晰度（模糊、抖動扣分）
- appeal：第一眼吸睛度（主體是否一眼聚焦、畫面是否乾淨有透氣感；路人滑到會不會停下來看）
reasons 用 30 字內繁體中文總評（點出最大的構圖問題）。
只輸出 JSON：{"exposure":n,"composition":n,"color":n,"sharpness":n,"appeal":n,"reasons":"..."}"""

TECH_PROMPT = """你是一位嚴格的影像技術審查員，只看技術品質、不管題材美醜。
請給以下四個維度各一個 0-100 的整數分數：
- exposure：曝光技術（直方圖健康度、是否欠曝/過曝、反差是否不足）
- color：色彩技術（白平衡準確度、飽和是否適當、有無嚴重色偏）
- sharpness：清晰度技術（實際銳利程度、有無手震）
- noise：乾淨度（雜訊、顆粒、壓縮劣化；100=非常乾淨）
reasons 用 30 字內繁體中文。
只輸出 JSON：{"exposure":n,"color":n,"sharpness":n,"noise":n,"reasons":"..."}"""

SCENE_PROMPT = """分析這張照片的拍攝意圖與干擾元素（攝影眼標準：先定唯一主體、減法優先），只輸出 JSON：
{"main_subject": "唯一主體，10字內繁體中文（若畫面有兩個同等強的興趣點搶戲，填第一眼看到的那個）",
 "is_about_people": <true 或 false，照片的主角/重點是不是「這些人本身」。人像、團體照、婚禮、家庭合照、刻意拍的人物紀念照=true。密集人群判準（Hugh 核准，優先於一般路人移除）：①有明確單一主體時，主體外的人才是干擾→false；②人群佔畫面 >40% 且無單一主體，人群即主題=true；③人群有共同行為（排隊/逛夜市/逛街/用餐/看表演）=氛圍=true，方向雜亂路過才是干擾→false；④清掉人後畫面會變空（夜市只剩空攤位/空街道）→true；⑤圖上有「人山人海」等文字線索→true。總原則：清掉人後照片變更好才算干擾，變空就是主題。旅遊景點/建築/風景/美食照裡「順便入鏡的路人遊客」→false>,
 "distracting_people": <true 或 false，畫面中是否有「非主角的路人/遊客/背影路人」干擾主體（就算主體是建築或風景也算）。沒有則 false>,
 "clutter_classes": <列出實際出現且「遮擋/干擾主體」的類型，從 person,car,bus,truck,bicycle,motorcycle,backpack,handbag,umbrella,suitcase。只要是干擾主體的路人/遊客就要列 person（旅遊照、街景照很常見）；路人手持物（背包/手提包/雨傘/行李箱）跟著人一起列入；車輛路障若搶注意力也列入。只有當照片主題就是這些人本身（合照/人像）時才不要列 person。沒有干擾就空陣列>,
 "distracting_objects": <列出主體周圍搶注意力的非類別干擾物，繁體中文短詞，例如：頭上長出的電線桿/招牌邊緣突出的鐵條/垃圾桶/交通錐/安全帽。沒有則空陣列>,
 "wide_angle": <true 或 false，照片邊緣的直線是否被廣角鏡拉彎（桶狀失真）>,
 "has_horizon": <true 或 false，是否有明顯的地平線或水平參考物（海面、湖面、平原、筆直街道、建築水平橫樑）。人像、室內、動物特寫=false>}"""

# 總分權重（A1）
WEIGHTS = {
    "exposure": 0.20,
    "composition": 0.25,
    "color": 0.20,
    "sharpness": 0.15,
    "appeal": 0.20,
}

DIMS = ("exposure", "composition", "color", "sharpness", "appeal")
WEAK_THRESHOLD = 62  # 低於此分視為「待加強維度」

# 場景判定允許的雜物類型（與 declutter 模組對應）
ALLOW_KEYS = ["person", "car", "bus", "truck", "bicycle", "motorcycle",
              "backpack", "handbag", "umbrella", "suitcase"]


def _prep_b64(image_bytes: bytes, max_side: int) -> bytes:
    """太大張先縮小，加快推論。失敗就回傳原 bytes。"""
    try:
        from PIL import Image
        img = ImageOps_exif_transpose(Image.open(io.BytesIO(image_bytes)))
        if max(img.size) > max_side:
            ratio = max_side / max(img.size)
            img = img.resize((max(1, int(img.width * ratio)),
                              max(1, int(img.height * ratio))), Image.LANCZOS)
        buf = io.BytesIO()
        img.convert("RGB").save(buf, "JPEG", quality=90)
        return buf.getvalue()
    except Exception:
        return image_bytes


def _ask(image_bytes: bytes, prompt: str, model: str) -> Optional[dict]:
    """呼叫 Ollama（format=json 強制 JSON），回傳 dict 或 None。"""
    b64 = base64.b64encode(_prep_b64(image_bytes, 1280)).decode("ascii")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt, "images": [b64]}],
        "stream": False,
        "format": "json",  # A3：強制 JSON 輸出
        "options": {"temperature": 0.4, "num_predict": 512},  # 截斷會炸 JSON 解析
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            out = json.load(resp)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None
    content = (out.get("message") or {}).get("content", "")
    if isinstance(content, list):  # 某些版本回 list
        content = "".join(str(x) for x in content)
    try:
        data = json.loads(content)
        if isinstance(data, dict):
            return data
    except (json.JSONDecodeError, TypeError):
        pass
    # 保險：regex 抽 JSON
    import re
    m = re.search(r"\{.*\}", content, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None


def _clamp(v, default=50) -> int:
    try:
        n = int(round(float(v)))
    except (TypeError, ValueError):
        return default
    return min(100, max(0, n))


def analyze_photo(image_bytes: bytes, model: str = DEFAULT_MODEL) -> Optional[dict]:
    """雙評審合併分析。回傳：
    {"total", "exposure", "composition", "color", "sharpness", "appeal",
     "noise", "reasons", "weak":[維度,…]}
    失敗回傳 None。
    """
    if not image_bytes:
        return None
    pop = _ask(image_bytes, POP_PROMPT, model)
    if pop is None:
        return None
    tech = _ask(image_bytes, TECH_PROMPT, model) or {}

    merged = {
        "exposure": round(0.5 * _clamp(pop.get("exposure")) + 0.5 * _clamp(tech.get("exposure"))),
        "color": round(0.5 * _clamp(pop.get("color")) + 0.5 * _clamp(tech.get("color"))),
        "sharpness": round(0.5 * _clamp(pop.get("sharpness")) + 0.5 * _clamp(tech.get("sharpness"))),
        "composition": _clamp(pop.get("composition")),
        "appeal": _clamp(pop.get("appeal")),
        "noise": _clamp(tech.get("noise"), default=70),
        "reasons": str(pop.get("reasons", "")).strip()[:120],
    }
    merged["total"] = round(sum(WEIGHTS[d] * merged[d] for d in DIMS))
    merged["weak"] = [d for d in DIMS if merged[d] < WEAK_THRESHOLD]
    return merged


def analyze_scene(image_bytes: bytes, model: str = DEFAULT_MODEL) -> Optional[dict]:
    """場景判定：主體 / 人物是否主體 / 雜物類型 / 廣角失真。失敗回傳 None。"""
    data = _ask(image_bytes, SCENE_PROMPT, model)
    if not data:
        return None
    is_about_people = _as_bool(data.get("is_about_people"), default=True)
    clutter = [c for c in (data.get("clutter_classes") or [])
               if isinstance(c, str) and c in ALLOW_KEYS]
    distracting_people = _as_bool(data.get("distracting_people"), default=False)
    # 大眾需求推斷：主體不是人，但有路人/遊客干擾 → 應移除 person
    if (not is_about_people) and distracting_people and "person" not in clutter:
        clutter.append("person")
    # 保守：照片主題就是人（人像/合照）→ 絕不把人當雜物
    if is_about_people:
        clutter = [c for c in clutter if c != "person"]
    return {
        "main_subject": str(data.get("main_subject", "")).strip()[:20],
        "is_about_people": is_about_people,
        "distracting_people": distracting_people,
        "clutter_classes": clutter,
        # 攝影眼減法（2026 構圖二）：主體周圍的非類別干擾物（頭上桿子/招牌邊緣/帽…）
        # 進 log 供殘留補刀（VLM bbox 路徑）與人工檢查參考
        "distracting_objects": [
            str(o).strip()[:12] for o in (data.get("distracting_objects") or [])
            if isinstance(o, str) and o.strip()
        ][:5],
        "wide_angle": _as_bool(data.get("wide_angle"), default=False),
        "has_horizon": _as_bool(data.get("has_horizon"), default=False),
    }


# --- 密集人群保留/清除判定（Hugh 核准標準，2026-12-16；取代無條件清人）---
# 判準：1 先問主體是誰（有明確單一主體→主體外的人是干擾）；2 人群 >40% 且無單一主體→人群即主題保留；
# 3 人群有共同行為（排隊/逛夜市/看演唱會）=氛圍保留，方向雜亂路過=干擾；
# 4 清掉後畫面變空（夜市剩空攤位）=不該清；5 圖上文字線索（人山人海）=作者要人群。
# 總原則：清掉人後照片變更好還是變空？變空不要清。
CROWD_JUDGE_PROMPT = """你是攝影眼的人群判讀員。先問：這張照片的主體是誰？再依 Hugh 五項判準判斷人群，輸出 verdict 只能是「清人」「保留人群」「只調色」三選一，只輸出 JSON：
【硬規則（V2 調校，準確率 43% 教訓：不要什麼都判保留）】
A. 有明確單一主體，且主體之外有人群/路人干擾→判「清人」。不要用「保留氛圍」合理化背景路人——背景路人不是主體的同伴就是干擾。
B. 「保留人群」僅限人群即主題：夜市逛街/排隊/演唱會觀眾等共同行為，且「沒有單一主體」時才成立。有明確單一主體時一律不得判保留人群（只能清人或只調色）。
C. 「只調色」定義：畫面無人（人群佔比\\u2248 0）、或主體即全部（畫面就是主體本身，沒有可清的客體人群）、或插畫/海報/縮圖（帶大字、播放符號、設計排版）→只調色，不移除任何人。
D. 清掉後畫面會變空（夜市剩空攤位）→不得判清人。
判準：1 有明確單一主體→主體外的人是干擾（見硬規則A）；2 人群>40%且無單一主體→人群即主題保留；3 有共同行為（排隊/逛夜市/看演唱會）且無單一主體=氛圍保留，方向雜亂路過=干擾；4 清掉後畫面變空=不該清；5 圖上文字線索（人山人海）=作者要人群（海報縮圖除外，見C）。
YOLO11-seg 指標（輔助參考）：{indicators}
範例：
【清人】例1 建築主體（東京巨蛋）前散場人潮方向雜亂、擋住入口，清掉後建築完整→清人。例2 人像主體背後路人行走搶戲、與主體無關→清人。例3 車輛主體前行人穿越馬路、方向與主體無關→清人。例4 景點主體（教堂/古蹟）前遊客路人散布遮擋、與景點無關→清人。例5 人像特寫背景他人入鏡搶焦→清人。例6 建築主體（高塔/城堡）前遊客群擋住視線→清人。
【保留人群】例1 夜市攤位前逛街人群、無單一主體、清掉剩空攤位→保留人群。例2 夜間排隊買小事人龍（共同行為排隊、無單一主體）→保留人群。例3 演唱會台下觀眾共同看表演、無單一主體→保留人群。
【只調色】例1 帶「人山人海」大字的影片縮圖海報→只調色。例2 光軌拖影的抽象人群夜景（主體即全部氛圍光）→只調色。例3 無人建築/風景照（人群佔比\\u2248 0）→只調色。
輸出 JSON：
{"main_subject": "主體，10字內繁中（無單一主體填「無（人群即主題）」）",
 "has_single_subject": <true=有明確單一主體（人物/建築/物品）且第一眼可辨；false=沒有>,
 "crowd_ratio_pct": <人群佔畫面比例估計，整數 0-100>,
 "crowd_behavior": "<共同行為：排隊/逛夜市逛街/用餐/看表演演唱會/散場離場/方向雜亂路過/無>",
 "common_behavior": <true=有共同行為；方向雜亂路過=false>,
 "text_clue": "<圖上與人群主題相關的文字，沒有就空字串>",
 "is_poster": <true=插畫/海報/影片縮圖等設計圖；一般照片=false>,
 "removing_would_empty": <true=清掉人後畫面會變空；false=清後主體仍完整、畫面更好>,
 "verdict": "<清人 或 保留人群 或 只調色>",
 "reason": "<50字內繁中，依五項判準說明判定理由>"}"""

_crowd_judge_cache: dict = {}


def _crowd_indicators(image_bytes: bytes) -> dict:
    """YOLO11-seg 人群指標（Muse 22:23 規格）：n 偵測人數、crowd_ratio 聯集遮罩%、max 最大單人佔比%。
    失敗回全 0（不阻斷 qwen 判斷）。"""
    try:
        import cv2 as _cv2
        import numpy as _np
        import declutter as _dc
        from PIL import Image as _PI
        _img = _PI.open(io.BytesIO(image_bytes)).convert("RGB")
        _bgr = _dc.cv2_rgb_to_bgr(_np.asarray(_img))
        _H, _W = _bgr.shape[:2]
        _found = _dc.find_clutter(_bgr, ["person"])
        _found = _dc._filter_removable(_found, _bgr.shape, max_ratio=0.75,
                                        min_area=_dc.AGGR_MIN_AREA, min_dim=_dc.AGGR_MIN_DIM)
        # 去重：與 ig_batch._collect 相同邏輯（交集/較小框 >0.75 視為同一人）
        _found.sort(key=lambda f: -((f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1])))
        _uniq = []
        for _f in _found:
            _dup = False
            for _u in _uniq:
                _a, _b = _f["box"], _u["box"]
                _ix = max(0.0, min(_a[2], _b[2]) - max(_a[0], _b[0]))
                _iy = max(0.0, min(_a[3], _b[3]) - max(_a[1], _b[1]))
                _inter = _ix * _iy
                _min_area = min((_a[2] - _a[0]) * (_a[3] - _a[1]), (_b[2] - _b[0]) * (_b[3] - _b[1]))
                if _min_area > 0 and _inter / _min_area > 0.75:
                    _dup = True
                    break
            if not _dup:
                _uniq.append(_f)
        _union = _np.zeros((_H, _W), dtype=_np.uint8)
        _maxr = 0.0
        for _f in _uniq:
            _mk = _f.get("mask")
            if _mk is not None:
                _m = (_np.asarray(_mk) > 0)
                if _m.shape[:2] != (_H, _W):
                    _m = _cv2.resize(_m.astype(_np.uint8), (_W, _H),
                                     interpolation=_cv2.INTER_NEAREST) > 0
                _union[_m] = 255
                _maxr = max(_maxr, float(_m.mean() * 100))
            else:
                _x1, _y1, _x2, _y2 = [int(v) for v in _f["box"]]
                _union[max(0, _y1):max(1, _y2), max(0, _x1):max(1, _x2)] = 255
                _maxr = max(_maxr, float((max(0, _x2 - _x1) * max(0, _y2 - _y1)) / float(_H * _W) * 100))
        return {"n": len(_uniq), "crowd_ratio": round(float((_union > 0).mean() * 100), 1),
                "max_person_ratio": round(_maxr, 1)}
    except Exception:
        return {"n": 0, "crowd_ratio": 0.0, "max_person_ratio": 0.0}


def analyze_crowd_judgment(image_bytes: bytes, model: str = DEFAULT_MODEL) -> dict:
    """密集人群判定（qwen2.5vl:7b + YOLO11-seg 指標，Muse 22:23 規格）。
    verdict 三分類：清人(remove)／保留人群(keep)／只調色(grade_only)；解析失敗保守保留人群。
    程式硬規則：清後變空→保留；>40%無單一主體→保留；海報→只調色；人山人海文字→保留（海報除外）。"""
    import hashlib
    key = hashlib.md5(image_bytes or b"").hexdigest()
    if key in _crowd_judge_cache:
        return dict(_crowd_judge_cache[key])
    _ind = _crowd_indicators(image_bytes) if image_bytes else {"n": 0, "crowd_ratio": 0.0, "max_person_ratio": 0.0}
    _ind_txt = (f"偵測人數 n={_ind['n']}，人群遮罩佔比 crowd_ratio={_ind['crowd_ratio']}%，"
                f"最大單人佔比 max={_ind['max_person_ratio']}%")
    _prompt = CROWD_JUDGE_PROMPT.replace("{indicators}", _ind_txt)
    data = _ask(image_bytes, _prompt, model) if image_bytes else None
    _base = {"main_subject": "", "has_single_subject": False, "crowd_ratio_pct": 0,
             "crowd_behavior": "", "common_behavior": False, "text_clue": "",
             "is_poster": False, "removing_would_empty": True, "indicators": _ind}
    if not data:
        out = {**_base, "verdict": "保留人群", "verdict_code": "keep",
               "reason": "人群判定失敗（qwen 無回應），保守保留人群"}
        _crowd_judge_cache[key] = out
        return dict(out)
    _raw = str(data.get("verdict", "")).strip()
    if "只調色" in _raw:
        _code, _label = "grade_only", "只調色"
    elif "清人" in _raw and "保留" not in _raw:
        _code, _label = "remove", "清人"
    elif _raw.lower().startswith("remove"):
        _code, _label = "remove", "清人"
    elif _raw.lower().startswith("grade"):
        _code, _label = "grade_only", "只調色"
    else:
        _code, _label = "keep", "保留人群"
    out = {**_base,
           "verdict": _label, "verdict_code": _code,
           "reason": str(data.get("reason", "")).strip()[:160],
           "main_subject": str(data.get("main_subject", "")).strip()[:20],
           "has_single_subject": _as_bool(data.get("has_single_subject"), default=False),
           "crowd_ratio_pct": _clamp(data.get("crowd_ratio_pct"), default=0),
           "crowd_behavior": str(data.get("crowd_behavior", "")).strip()[:20],
           "common_behavior": _as_bool(data.get("common_behavior"), default=False),
           "text_clue": str(data.get("text_clue", "")).strip()[:30],
           "is_poster": _as_bool(data.get("is_poster"), default=False),
           "removing_would_empty": _as_bool(data.get("removing_would_empty"), default=False)}
    # V2 調校程式硬規則（Muse 22:04：V1 準確率 43%，qwen 不敢清人 keep 27/27、清人僅 1/29）
    # 只調色定義：無人（YOLO n=0 且 qwen 佔比<5%）→只調色；有明確單一主體＋非共同行為＋背景有其他人（n>=2）
    # →清人（硬規則A）。兩者都註明覆寫理由，供標註對照時區分 qwen 原判與程式改判。
    if out["verdict_code"] == "keep" and _ind.get("n", 0) == 0 and out["crowd_ratio_pct"] < 5:
        out["verdict"], out["verdict_code"] = "只調色", "grade_only"
        out["reason"] = (out["reason"] + "｜程式覆寫：無人（YOLO n=0）依定義只調色").strip("｜")[:160]
    elif (out["verdict_code"] == "keep" and out["has_single_subject"]
          and not out["common_behavior"] and _ind.get("n", 0) >= 2):
        out["verdict"], out["verdict_code"] = "清人", "remove"
        out["reason"] = (out["reason"] + "｜程式覆寫：有明確單一主體＋背景人群非共同行為（硬規則A）").strip("｜")[:160]
    # 程式端硬規則覆寫（只把「清人」往保守方向改，絕不把保留改清人）
    if out["verdict_code"] == "remove":
        _override = ""
        if out["is_poster"]:
            _override, out["verdict"], out["verdict_code"] = "插畫/海報排除", "只調色", "grade_only"
        elif out["removing_would_empty"]:
            _override, out["verdict"], out["verdict_code"] = "清後變空（判準4）", "保留人群", "keep"
        elif not out["has_single_subject"] and out["crowd_ratio_pct"] > 40:
            _override = f"人群{out['crowd_ratio_pct']}%且無單一主體（判準2）"
            out["verdict"], out["verdict_code"] = "保留人群", "keep"
        elif out["text_clue"] and any(k in out["text_clue"] for k in ("人山人海", "人潮", "人海")):
            _override = f"圖上文字線索「{out['text_clue']}」（判準5）"
            out["verdict"], out["verdict_code"] = "保留人群", "keep"
        if _override:
            out["reason"] = (out["reason"] + f"｜程式覆寫：{_override}").strip("｜")[:160]
    _crowd_judge_cache[key] = out
    return dict(out)


# --- 混合判斷（Muse 12-17 22:37 Hugh 核准）：本機分類器當底→信心高直接採用→低信心交 qwen→仍不確定保守保留 ---
# 本機無 Muse 的 4995 張標註集與訓練權重（本機驗證：規則 61-70%、訓練分類器 81.5%），
# 故第一階段用 CLIP 零樣本三分類（圖文相似度）＋ YOLO11-seg 指標調整，先驗證路由與分佈；
# Muse 提供訓練資料/權重後可換成訓練好的分類器本體（介面不變）。
_CLIP_MODEL_ID = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
_clip_cache: dict = {}
_hybrid_cache: dict = {}
CLIP_CLASS_TEXTS = {
    "remove": ["a single clear main subject with distracting passersby in the background",
               "tourists walking in front of a famous landmark blocking the view",
               "one person portrait with strangers passing behind"],
    "keep": ["a dense crowd strolling through a night market, the crowd is the subject",
             "a long queue of people waiting in line at night",
             "concert audience watching a performance together"],
    "grade_only": ["a landscape or building photo with no people",
                   "a poster or thumbnail graphic with large text",
                   "abstract light trails photo at night"],
}
HYBRID_CONF_THRESHOLD = 0.60  # 分類器信心 >= 此值直接採用，低於才交 qwen
REMOVE_CONF_THRESHOLD = 0.50  # Muse 12-20：分類器判清人信心 <0.50 不直採，改交 qwen 二判／保守保留（壓危險誤判）


def _get_clip():
    if _clip_cache:
        return _clip_cache.get("m")
    try:
        import torch as _t
        from transformers import CLIPModel as _CM, CLIPProcessor as _CP
        _m = _CM.from_pretrained(_CLIP_MODEL_ID)
        _p = _CP.from_pretrained(_CLIP_MODEL_ID)
        _dev = "cuda" if _t.cuda.is_available() else "cpu"
        _m = _m.to(_dev).eval()
        _clip_cache["m"] = (_m, _p, _dev)
        return _clip_cache["m"]
    except Exception:
        _clip_cache["m"] = None
        return None


def _clip_probs(image_bytes: bytes, ind: dict):
    """CLIP 零樣本三分類機率（logit = cosine*30 + YOLO 指標調整）。失敗回 None。"""
    got = _get_clip()
    if got is None:
        return None
    try:
        import torch as _t
        import numpy as _np
        from PIL import Image as _PI
        _m, _p, _dev = got
        _img = _PI.open(io.BytesIO(image_bytes)).convert("RGB")
        _codes = ["remove", "keep", "grade_only"]
        # transformers v5: get_*_features 回 BaseModelOutput 且單獨餵 pixel_values 會壞；
        # 改用單次聯合 forward（圖+全部類別文字）取 image_embeds/text_embeds（已投影 512 維）
        _texts = [t for c in _codes for t in CLIP_CLASS_TEXTS[c]]
        _inp = _p(text=_texts, images=_img, return_tensors="pt", padding=True)
        _inp = {k: v.to(_dev) for k, v in _inp.items() if hasattr(v, "to")}
        with _t.no_grad():
            _out = _m(**_inp)
        _ie = _out.image_embeds / _out.image_embeds.norm(dim=-1, keepdim=True)
        _te = _out.text_embeds / _out.text_embeds.norm(dim=-1, keepdim=True)
        with _t.no_grad():
            _sims = (_ie @ _te.T)[0].cpu().numpy()
        _logits = []
        for _ci in range(3):
            _logits.append(float(_sims[_ci * 3:(_ci + 1) * 3].mean()) * 30.0)
        # YOLO 指標調整（logit 加成）：n=0→只調色；crowd>40→保留；max>15（大型單一主體）→清人；n>=10且crowd>20→保留
        _n = int(ind.get("n", 0)); _cr = float(ind.get("crowd_ratio", 0)); _mx = float(ind.get("max_person_ratio", 0))
        if _n == 0:
            _logits[2] += 1.2; _logits[1] -= 0.8
        if _cr > 40:
            _logits[1] += 0.7
        if _mx > 15:
            _logits[0] += 0.7; _logits[1] -= 0.7
        if _n >= 10 and _cr > 20:
            _logits[1] += 0.5
        _lg = _np.array(_logits, dtype=_np.float32)
        _e = _np.exp(_lg - _lg.max())
        _pr = _e / _e.sum()
        return {"remove": float(_pr[0]), "keep": float(_pr[1]), "grade_only": float(_pr[2])}
    except Exception:
        return None


def _clip_image_emb(image_bytes: bytes):
    """CLIP 圖像 embedding（512 維、L2 正規化）。失敗回 None。v5 模型需圖文聯合 forward。"""
    got = _get_clip()
    if got is None:
        return None
    try:
        import torch as _t
        from PIL import Image as _PI
        _m, _p, _dev = got
        _img = _PI.open(io.BytesIO(image_bytes)).convert("RGB")
        _inp = _p(text=["a photo"], images=_img, return_tensors="pt", padding=True)
        _inp = {k: v.to(_dev) for k, v in _inp.items() if hasattr(v, "to")}
        with _t.no_grad():
            _out = _m(**_inp)
        _ie = _out.image_embeds / _out.image_embeds.norm(dim=-1, keepdim=True)
        return _ie[0].float().cpu().numpy()
    except Exception:
        return None


def _tfidf_tokenize(text: str):
    """summary TF-IDF token：英文詞＋中英字元 2-3 gram（中文意圖摘要適用）。"""
    import re as _re
    from collections import Counter as _Counter
    _t = (text or "").lower()
    _toks = _re.findall(r"[a-z0-9]+", _t)
    _chars = _re.sub(r"\s+", "", _t)
    for _n in (2, 3):
        for _i in range(len(_chars) - _n + 1):
            _toks.append(_chars[_i:_i + _n])
    return _Counter(_toks)


def _tfidf_build(summaries: list, max_features: int = 1500, min_df: int = 2):
    """從訓練 summaries 建詞彙/idf。回傳 (vocab dict, idf np.array)。"""
    import numpy as _np
    from collections import Counter as _Counter
    _df = _Counter()
    _docs = [_tfidf_tokenize(s) for s in summaries]
    for _d in _docs:
        for _tok in _d:
            _df[_tok] += 1
    _vocab = [t for t, c in _df.items() if c >= min_df]
    _vocab.sort(key=lambda t: -_df[t])
    _vocab = _vocab[:max_features]
    _index = {t: i for i, t in enumerate(_vocab)}
    _N = max(1, len(_docs))
    _idf = _np.array([__import__("math").log((1 + _N) / (1 + _df[t])) + 1.0 for t in _vocab],
                     dtype=_np.float32)
    return _index, _idf


def _tfidf_transform(text: str, vocab: dict, idf):
    import numpy as _np
    _vec = _np.zeros(len(vocab), dtype=_np.float32)
    for _tok, _c in _tfidf_tokenize(text).items():
        if _tok in vocab:
            _vec[vocab[_tok]] = (1.0 + _np.log(_c)) * idf[vocab[_tok]]
    _nrm = float(_np.linalg.norm(_vec))
    return _vec / _nrm if _nrm > 0 else _vec


def _feature_assemble(clip_emb, tfidf_vec, ind: dict):
    """特徵拼接：[CLIP emb ×1.0, TF-IDF ×0.7, YOLO(n/crowd/max)]（訓練/推論共用）。"""
    import numpy as _np
    _yolo = _np.array([_np.log1p(max(0, int(ind.get("n", 0)))),
                       float(ind.get("crowd_ratio", 0)) / 100.0,
                       float(ind.get("max_person_ratio", 0)) / 100.0], dtype=_np.float32)
    return _np.concatenate([_np.asarray(clip_emb, dtype=_np.float32),
                            _np.asarray(tfidf_vec, dtype=_np.float32) * 0.7,
                            _yolo]).astype(_np.float32)


_summary_cache: dict = {}


def _summary_text(image_bytes: bytes) -> str:
    """推論期 summary：qwen 場景判定欄位拼成文字（主體＋干擾物＋是否人物主題）。
    以影像 md5 快取（同圖在 bot 批次多次呼叫只打一次 qwen scene）。"""
    import hashlib as _hl
    _k = _hl.md5(image_bytes or b"").hexdigest()
    if _k in _summary_cache:
        return _summary_cache[_k]
    try:
        _s = analyze_scene(image_bytes) or {}
        _parts = [str(_s.get("main_subject", ""))]
        _parts += [str(o) for o in (_s.get("distracting_objects") or [])]
        if _s.get("is_about_people"):
            _parts.append("people crowd")
        _out = " ".join(p for p in _parts if p).strip()
    except Exception:
        _out = ""
    if len(_summary_cache) > 512:
        _summary_cache.clear()
    _summary_cache[_k] = _out
    return _out


_trained_cache: dict = {}


def _load_trained():
    if "v" in _trained_cache:
        return _trained_cache["v"]
    _v = None
    try:
        import os as _os
        import torch as _t
        _path = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "crowd_classifier.pt")
        if _os.path.exists(_path):
            _v = _t.load(_path, map_location="cpu", weights_only=False)
    except Exception:
        _v = None
    _trained_cache["v"] = _v
    return _v


def _trained_probs(image_bytes: bytes, ind: dict):
    """訓練好的分類器（CLIP emb＋TF-IDF＋YOLO 特徵）：
    - arch='mlp'：兩層 MLP（crowd_classifier.pt 內含 W1/b1/W2/b2），remove_bias 已併入 b2；
    - 其餘（linear）：softmax 邏輯回歸（舊權重相容）。
    無權重/失敗回 None。"""
    _tm = _load_trained()
    if _tm is None:
        return None
    try:
        import numpy as _np
        _emb = _clip_image_emb(image_bytes)
        if _emb is None:
            return None
        # 現行權重 vocab 為空（TF-IDF 已停用）：直接零向量，跳過每張一次的 qwen summary（Muse #202 加速）
        _vocab = _tm.get("vocab") or {}
        if _vocab:
            _summ = _summary_text(image_bytes)
            _tf = _tfidf_transform(_summ, _vocab, _np.asarray(_tm["idf"], dtype=_np.float32))
        else:
            _tf = _np.zeros(0, dtype=_np.float32)
        _x = _feature_assemble(_emb, _tf, ind)
        _xs = (_x - _np.asarray(_tm["mean"], dtype=_np.float32)) / _np.asarray(_tm["std"], dtype=_np.float32)
        if _tm.get("arch") == "mlp":
            _h = _xs @ _np.asarray(_tm["W1"], dtype=_np.float32).T + _np.asarray(_tm["b1"], dtype=_np.float32)
            _h = _np.maximum(_h, 0.0)  # ReLU（訓練端 Dropout 推論期停用）
            _logits = _h @ _np.asarray(_tm["W2"], dtype=_np.float32).T + _np.asarray(_tm["b2"], dtype=_np.float32)
        else:
            _logits = _xs @ _np.asarray(_tm["W"], dtype=_np.float32).T + _np.asarray(_tm["b"], dtype=_np.float32)
        # 溫度縮放校準：小樣本訓練 logits 過大（機率≈1.0），除以 T 拉回可路由的信心範圍（不改 argmax）
        _logits = _logits / float(_tm.get("temperature", 6.0))
        _e = _np.exp(_logits - float(_logits.max()))
        _pr = _e / _e.sum()
        _codes = _tm.get("label_order", ["remove", "keep", "grade_only"])
        return {c: float(_pr[i]) for i, c in enumerate(_codes)}
    except Exception:
        return None


def analyze_crowd_hybrid(image_bytes: bytes, model: str = DEFAULT_MODEL) -> dict:
    """混合人群判斷：分類器(CLIP+YOLO指標)信心>=0.60直接採用；低信心交 qwen(V3 prompt)；
    qwen 與分類器衝突且分類器有相當信心時保守保留人群。回傳必含 verdict/verdict_code/source。"""
    import hashlib
    key = hashlib.md5(image_bytes or b"").hexdigest()
    if key in _hybrid_cache:
        return dict(_hybrid_cache[key])
    _ind = _crowd_indicators(image_bytes) if image_bytes else {"n": 0, "crowd_ratio": 0.0, "max_person_ratio": 0.0}
    # 第一階段：訓練好的 softmax 分類器優先（CLIP emb＋summary TF-IDF＋YOLO）；
    # 無權重檔/失敗才退回 CLIP 零樣本（source 註明 trained_classifier / classifier_zs）
    _probs = _trained_probs(image_bytes, _ind) if image_bytes else None
    _src_name = "trained_classifier"
    if _probs is None:
        _probs = _clip_probs(image_bytes, _ind) if image_bytes else None
        _src_name = "classifier_zs"
    _label = {"remove": "清人", "keep": "保留人群", "grade_only": "只調色"}
    out = {"indicators": _ind, "classifier_probs": _probs, "source": "fallback_keep",
           "confidence": None}
    if _probs:
        _top_code = max(_probs, key=_probs.get)
        out["confidence"] = round(float(_probs[_top_code]), 3)
        # 規則3路由：分類器判保留但信心未達 0.70 且畫面有大型單一主體（max>=10%）時不直採，
        # 交 qwen 依「單一主體＋小背景人＝清人」裁決（ig10 驗收修正）
        _weak_keep_single = (_top_code == "keep" and _probs[_top_code] < 0.70
                             and float(_ind.get("max_person_ratio", 0)) >= 10)
        # 清人門檻（Muse 12-20）：判清人且信心 <0.50 不直採，落入下方 qwen 二判／保守保留
        _weak_remove = (_top_code == "remove" and float(_probs.get("remove", 0)) < REMOVE_CONF_THRESHOLD)
        if _probs[_top_code] >= HYBRID_CONF_THRESHOLD and not _weak_keep_single and not _weak_remove:
            out.update({"verdict": _label[_top_code], "verdict_code": _top_code, "source": _src_name,
                        "reason": f"{'訓練分類器' if _src_name=='trained_classifier' else 'CLIP零樣本分類器'}信心{out['confidence']:.2f}"
                                  f"（清人{_probs['remove']:.2f}/保留{_probs['keep']:.2f}/只調色{_probs['grade_only']:.2f}）"
                                  f"＋YOLO n={_ind.get('n')} crowd={_ind.get('crowd_ratio')}% max={_ind.get('max_person_ratio')}%"})
            _hybrid_cache[key] = out
            return dict(out)
    _q = analyze_crowd_judgment(image_bytes, model)
    out.update({"qwen_verdict": _q.get("verdict"), "qwen_verdict_code": _q.get("verdict_code"),
                "qwen_reason": _q.get("reason", "")})
    # 不確定保守保留：qwen 判清人但分類器中等信心偏保留/只調色（衝突）→ 保守保留人群
    # 例外（Muse 驗收規則3）：單一主體（max>=10%）+小背景人、分類器保留信心弱（<0.55）→ 依 qwen 清人清乾淨
    _rule3_flip = (_probs and _probs.get("keep", 0) < 0.55
                   and float(_ind.get("max_person_ratio", 0)) >= 10)
    if _q.get("verdict_code") == "remove" and _probs and _probs.get("keep", 0) >= 0.45 and not _rule3_flip:
        out.update({"verdict": "保留人群", "verdict_code": "keep", "source": "fallback_keep",
                    "reason": f"不確定保守保留：qwen判清人但分類器保留信心{_probs['keep']:.2f}（qwen理由：{_q.get('reason', '')}）"})
    else:
        out.update({"verdict": _q.get("verdict", "保留人群"), "verdict_code": _q.get("verdict_code", "keep"),
                    "source": "qwen", "reason": _q.get("reason", "")})
        # Muse 驗收規則2：煙火/夜景主體保護——主體為煙火時遮罩不得覆蓋主體光源，改只調色
        if out["verdict_code"] == "remove" and any(k in (_q.get("main_subject") or "") for k in ("煙火", "煙花")):
            out.update({"verdict": "只調色", "verdict_code": "grade_only",
                        "reason": out["reason"] + "｜規則2煙火主體保護改只調色（遮罩不得覆蓋光源）"})
    _hybrid_cache[key] = out
    return dict(out)


VERIFY_PROMPT = """這張照片裡還有任何 person(人)、car(汽車)、bus、truck、bicycle、motorcycle 殘留嗎？
注意：畫面邊緣只露出一半的車輛或人物也要算！只輸出 JSON：
{"remaining": ["實際殘留的類型，沒有則空陣列"], "location": "主要殘留位置：左邊/右邊/上面/下面/中間/無", "desc": "20字內繁中描述"}"""


VERIFY_OBJECTS_PROMPT = """這張照片裡還有什麼「擋住主體或干擾畫面」的東西嗎？
包括：人物、汽機車、以及任何雜物（垃圾桶、交通錐、消防栓、招牌、雜物堆、設備…）；
也包括主體頭上「長出來」的桿子/電線、招牌邊緣突出物、被丟棄的傘/帽子（攝影眼減法標準）。
只輸出 JSON：
{"items": [{"desc": "干擾物描述（15字內繁中）", "bbox": [x1, y1, x2, y2]}]}
bbox = 該物體的邊界框，用照片寬高的「百分比 0-100」表示，盡量框準。
完全沒有干擾物就輸出 {"items": []}"""


QUAD_PROMPT = """列出這張照片裡「所有」屬於以下類別的東西：
圍籬、路障、警示欄、交通錐、垃圾桶、水桶、機車、腳踏車、施工設備、電箱、廢棄物、障礙物、
被丟棄的傘、帽子、主體頭上長出的桿子或電線。
寧可多報不可漏報！主體建築、雕像裝飾、人物不算。
只輸出 JSON：
{"items": [{"desc": "東西的名稱", "bbox": [x1, y1, x2, y2]}]}
bbox 是該東西的邊界框（左上到右下），沒有就輸出 {"items": []}"""


CROP_PROMPT = """你是攝影眼構圖師，任務：判斷照片是否該裁切來改善構圖。嚴格按兩個步驟想，所有欄位必填，只輸出 JSON：
第一步（必做）：框出唯一主體的完整邊界框（含頭頂/手腳/建築尖頂，不可切到）。
第二步（必做）：檢查四個邊的留白——哪一邊的留白/負空間明顯過多（超過主體大小的 1.5 倍、或明顯死空間），就裁那一邊；主體面朝或移動方向的那一側是「視線留白」，禁止裁；畫面已平衡就全部 0。
構圖五原則一併檢查：1減法優先，主體理想占畫面約60%、或留白占1/3–1/2，多餘邊緣直接裁；2檢查四邊四角的半截元素（被切的路人/車輛/招牌/柱子），有就裁掉該邊；3主體面朝/視線方向保留呼吸空間；4非主體顏色若過搶眼，在理由註明（調色步降非主體飽和、保主體色）；5全圖只留一個視覺錨點，其餘出框元素優先裁。
輸出 JSON：
{"subject_bbox": [x1,y1,x2,y2],  <主體完整框，百分比 0-100，必填>
 "subject_kind": "person"|"animal"|"vehicle"|"scene",  <主體類型；建築/招牌/風景=scene>,
 "subject_faces": "left"|"right"|"none",  <僅 person/animal/vehicle 填面朝；scene 填 none>,
 "needs_crop": <true=有任何一邊該裁；false=畫面已平衡>,
 "crop": {"left":n,"top":n,"right":n,"bottom":n},  <各邊裁掉百分比 0-25；全 0=不裁>,
 "reason": "30字內繁中理由"}
鐵則：每邊最多 25%；裁切框不可碰到主體；寧少勿多；只要任何一邊 ≥2 就必須 needs_crop=true。"""


def analyze_crop(image_bytes: bytes, model: str = DEFAULT_MODEL) -> Optional[dict]:
    """攝影眼構圖裁切判定（Muse 09:37）：qwen 給裁切框 + 主體框，本函式做硬性安全夾。

    回傳 {"needs_crop", "crop": {l,t,r,b}, "subject_bbox", "reason", "clamped": [...]}
    保證：每邊 ≤25%；裁切後主體 bbox 完整保留（含 2% 邊距）；
    面朝側不裁；「有實際裁切值」即視為 needs_crop（7B 常把 flag 寫錯）；
    subject_bbox 缺漏時重試一次；再缺則保守不裁。
    """
    data = None
    for _attempt in range(2):
        data = _ask(image_bytes, CROP_PROMPT, model)
        if data and isinstance(data.get("subject_bbox"), (list, tuple)) \
                and len(data["subject_bbox"]) >= 4:
            break
    if not data:
        return None
    # 主體框：qwen 常無視「百分比」指示回像素座標（本輪實測）→ 用 _norm_bbox_pct 統一
    from PIL import Image as _PIL
    try:
        _w, _h = _PIL.open(io.BytesIO(image_bytes)).size
    except Exception:
        _w = _h = 0
    sb = data.get("subject_bbox")
    subject_bbox = None
    if isinstance(sb, (list, tuple)) and len(sb) >= 4 and _w and _h:
        subject_bbox = _norm_bbox_pct(sb[:4], _w, _h)
    if subject_bbox is None:
        return {"needs_crop": False,
                "crop": {"left": 0, "top": 0, "right": 0, "bottom": 0},
                "subject_bbox": None,
                "reason": "主體框缺漏，保守不裁",
                "clamped": [], "faces": "none"}
    needs = _as_bool(data.get("needs_crop"), default=False)
    crop = data.get("crop") or {}
    if not isinstance(crop, dict):
        crop = {}
    l = max(0.0, min(25.0, float(crop.get("left", 0) or 0)))
    t = max(0.0, min(25.0, float(crop.get("top", 0) or 0)))
    r = max(0.0, min(25.0, float(crop.get("right", 0) or 0)))
    b = max(0.0, min(25.0, float(crop.get("bottom", 0) or 0)))

    # qwen crop 數字不穩（語義說要裁、數字給 0）→ 三分點幾何規則接管
    # （只用 qwen 可靠給出的 subject_bbox + faces 計算；死空間量測已棄用：
    #  天空/素牆低細節是負空間、模糊前景可能是框景，不能以細節低就裁。）
    used_thirds = False
    if max(l, t, r, b) < 1.5 and subject_bbox is not None:
        tc = _thirds_suggested_crop(subject_bbox)
        if max(tc.values()) >= 1.5:
            l, t, r, b = tc["left"], tc["top"], tc["right"], tc["bottom"]
            used_thirds = True

    clamped = []
    if used_thirds:
        clamped.append("三分點規則計算（qwen 主體框+面朝）")
    MARGIN = 2.0  # 主體與畫邊最小留白（%）
    if subject_bbox is not None:
        x1, y1, x2, y2 = subject_bbox
        # 左裁不可超過主體左緣-邊距；右/上/下同理
        for side, val, edge in (("left", l, x1), ("top", t, y1),
                                ("right", r, 100 - x2), ("bottom", b, 100 - y2)):
            limit = max(0.0, edge - MARGIN)
            if val > limit:
                clamped.append(f"{side} {val:.0f}%→{limit:.0f}%（保主體）")
                if side == "left":
                    l = limit
                elif side == "top":
                    t = limit
                elif side == "right":
                    r = limit
                else:
                    b = limit

    # 面朝方向側不裁（留白保留）：只適用 person/animal/vehicle 主體；
    # scene（建築/招牌/風景）無面朝概念，不夾（否則會把正確裁切誤殺歸零）
    faces = str(data.get("subject_faces", "none") or "none").strip().lower()
    kind = str(data.get("subject_kind", "") or "").strip().lower()
    if kind in ("person", "animal", "vehicle"):
        if faces in ("left", "左") and l > 0:
            clamped.append(f"left {l:.0f}%→0%（面朝側留白）")
            l = 0.0
        elif faces in ("right", "右") and r > 0:
            clamped.append(f"right {r:.0f}%→0%（面朝側留白）")
            r = 0.0

    # 面積保底：至少保留 55% 畫面——不足時等比縮小裁切（不全拒）
    keep = (100 - l - r) * (100 - t - b) / 100.0
    if keep < 55.0:
        clamped.append("面積保底：裁切等比縮小")
        for _ in range(10):
            if keep >= 55.0:
                break
            l, t, r, b = l * 0.8, t * 0.8, r * 0.8, b * 0.8
            keep = (100 - l - r) * (100 - t - b) / 100.0
        if keep < 55.0:
            return {"needs_crop": False,
                    "crop": {"left": 0, "top": 0, "right": 0, "bottom": 0},
                    "subject_bbox": subject_bbox, "reason": "裁切後畫面不足55%，保守不裁",
                    "clamped": clamped + ["全部還原（面積保底）"], "faces": faces}

    meaningful = max(l, t, r, b) >= 1.5
    # 7B 常把 needs_crop flag 寫錯（理由描述要裁、flag 卻 false）
    # → 「有實際裁切值」即視為需要裁
    return {
        "needs_crop": bool(meaningful),
        "crop": {"left": round(l, 1), "top": round(t, 1),
                 "right": round(r, 1), "bottom": round(b, 1)},
        "subject_bbox": subject_bbox,
        "reason": str(data.get("reason", "")).strip()[:40],
        "clamped": clamped,
        "faces": faces,
        "kind": kind,
    }


def _thirds_suggested_crop(subject_bbox: list[float]) -> dict:
    """三分點規則：主體中心偏離最近三分交點 >6%（百分點）才建議裁切。

    原理：裁對側把主體推向目標三分點。解聯立方程式：
      crop right R: cx/(100-R) = tx/100 → R = 100 - 100*cx/tx
      crop left  L: (cx-L)/(100-L) = tx/100 → L = (cx-tx)/(1-tx/100)
    每邊上限 25%。回傳 {left, top, right, bottom}。
    """
    x1, y1, x2, y2 = subject_bbox
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    tx = 33.0 if cx < 50 else 67.0
    ty = 33.0 if cy < 50 else 67.0
    out = {"left": 0.0, "top": 0.0, "right": 0.0, "bottom": 0.0}
    if cx < tx - 6.0:        # 主體太靠左 → 裁右邊把主體推到右三分點
        out["right"] = min(25.0, max(0.0, 100.0 - 100.0 * cx / tx))
    elif cx > tx + 6.0:      # 主體太靠右 → 裁左邊
        out["left"] = min(25.0, max(0.0, (cx - tx) / (1.0 - tx / 100.0)))
    if cy < ty - 6.0:        # 主體太靠上 → 裁下邊
        out["bottom"] = min(25.0, max(0.0, 100.0 - 100.0 * cy / ty))
    elif cy > ty + 6.0:      # 主體太靠下 → 裁上邊（含 headroom 過多）
        out["top"] = min(25.0, max(0.0, (cy - ty) / (1.0 - ty / 100.0)))
    return out


def _dead_border_runs(image_bytes: bytes, dead_std: float = 3.5,
                      min_run: float = 20.0, max_cut: float = 25.0) -> dict:
    """量測下/左/右三邊的「死空間」：從邊界往內逐 5% 帶掃描，局部細節(std)過低就算死帶。

    qwen 7B 給得出主體框/面朝，但 crop 數字不穩（語義說要裁、數字給 0）。
    這裡客觀量測：某邊死帶連續 ≥20% 且細節極低(std<3.5) → 裁 min(死帶, 25%)。
    注意：上邊（headroom/天空負空間）不在此列——天空平滑是構圖意圖，亂裁會傷畫面；
    上裁一律由 qwen 數字決定（且受主體框保護夾限制）。
    實測門檻依據：合成模糊死前景帶 std≈2.8-3.3；正常路面帶 std≈14-22。
    """
    import cv2 as _cv2
    import numpy as _np
    from PIL import Image as _PIL
    try:
        arr = _np.asarray(_PIL.open(io.BytesIO(image_bytes)).convert("L"))
    except Exception:
        return {"left": 0, "top": 0, "right": 0, "bottom": 0}
    h, w = arr.shape[:2]
    g = arr.astype(_np.float32)
    m = _cv2.blur(g, (9, 9))
    m2 = _cv2.blur(g * g, (9, 9))
    std = _np.sqrt(_np.maximum(m2 - m * m, 0))

    def clampi(v, hi):
        return max(0, min(hi, int(v)))

    def strip_std(y0, y1, x0, x1):
        return float(std[clampi(y0, h):clampi(y1, h),
                          clampi(x0, w):clampi(x1, w)].mean())

    def scan(horiz_from_edge, horiz_inner, vert_dim, is_left_or_top):
        """horiz_*: 沿掃描方向的維度資訊；回傳死帶長度(%)."""
        run = 0.0
        step = 5.0
        while run + step <= max_cut + 5.0:
            a, b = run, run + step
            if is_left_or_top:
                y0, y1 = 0, h
                x0 = a / 100.0 * vert_dim
                x1 = b / 100.0 * vert_dim
            else:
                y0, y1 = 0, h
                x1 = vert_dim - a / 100.0 * vert_dim
                x0 = vert_dim - b / 100.0 * vert_dim
            s = strip_std(y0, y1, x0, x1)
            if s > dead_std:
                break
            run += step
        if run < min_run:
            return 0.0
        return min(run, max_cut)

    left = scan(None, None, w, True)
    right = scan(None, None, w, False)

    def scan_v(is_top):
        run = 0.0
        step = 5.0
        while run + step <= max_cut + 5.0:
            a, b = run, run + step
            if is_top:
                y0, y1 = a / 100.0 * h, b / 100.0 * h
            else:
                y1 = h - a / 100.0 * h
                y0 = h - b / 100.0 * h
            s = strip_std(y0, y1, 0, w)
            if s > dead_std:
                break
            run += step
        if run < min_run:
            return 0.0
        return min(run, max_cut)

    top = 0.0  # 上邊不自動裁（見 docstring）：headroom 交給 qwen
    bottom = scan_v(False)
    return {"left": round(left, 1), "top": round(top, 1),
            "right": round(right, 1), "bottom": round(bottom, 1)}


def apply_crop_pct(bgr, crop: dict):
    """crop 百分比 → 實際裁切（回傳 (新bgr, 實際各邊px) 或 (None, None)。"""
    import cv2 as _cv2
    h, w = bgr.shape[:2]
    l = int(round(crop.get("left", 0) / 100.0 * w))
    t = int(round(crop.get("top", 0) / 100.0 * h))
    r = int(round(crop.get("right", 0) / 100.0 * w))
    b = int(round(crop.get("bottom", 0) / 100.0 * h))
    if (w - l - r) < w * 0.4 or (h - t - b) < h * 0.4:
        return None, None
    out = bgr[t:h - b, l:w - r]
    if out.size == 0:
        return None, None
    return out.copy(), (l, t, r, b)


def _norm_bbox_pct(bbox, crop_w: int, crop_h: int) -> Optional[list[float]]:
    """bbox 可能是百分比(0-100)也可能是像素——自動偵測並統一成百分比。

    qwen2.5vl 常無視格式指示回像素座標（本輪實測），必須相容。
    """
    try:
        x1, y1, x2, y2 = (float(bbox[0]), float(bbox[1]),
                          float(bbox[2]), float(bbox[3]))
    except (TypeError, ValueError, IndexError):
        return None
    # 像素特徵：任一值 > 100（百分比不可能）
    if x2 > 100 or y2 > 100 or x1 > 100 or y1 > 100:
        x1, y1 = x1 / crop_w * 100, y1 / crop_h * 100
        x2, y2 = x2 / crop_w * 100, y2 / crop_h * 100
    if not (0 <= x1 < x2 <= 100 and 0 <= y1 < y2 <= 100):
        return None
    if (x2 - x1) * (y2 - y1) > 70 * 70:
        return None  # 太大：八成框到主體
    # 長寬比過濾：VLM 常幻覺出「蓋在主體上的長條圍籬」
    bw, bh = x2 - x1, y2 - y1
    if max(bw, bh) / max(min(bw, bh), 0.5) > 4.5 and bw * bh > 40:
        return None
    return [x1, y1, x2, y2]


def verify_objects_quadrants(image_bytes: bytes,
                             model: str = DEFAULT_MODEL) -> Optional[dict]:
    """四象限放大複查：全圖探測看不清的小雜物（圍籬/錐/桶…）。

    每象限裁切放大後送 VLM，bbox 統一換算回全圖百分比。回傳 {"items": [...]}。
    """
    from PIL import Image as _PIL

    try:
        img = _PIL.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        return None
    W, H = img.size
    quads = [
        (0, 0, int(W * 0.55), int(H * 0.55)),
        (int(W * 0.45), 0, W, int(H * 0.55)),
        (0, int(H * 0.45), int(W * 0.55), H),
        (int(W * 0.45), int(H * 0.45), W, H),
    ]
    items = []
    for qx1, qy1, qx2, qy2 in quads:
        crop = img.crop((qx1, qy1, qx2, qy2))
        scale = 2.0
        if max(crop.size) * scale > 1600:
            scale = 1600 / max(crop.size)
        crop = crop.resize((int(crop.width * scale), int(crop.height * scale)),
                           _PIL.LANCZOS)
        buf = io.BytesIO()
        crop.save(buf, "JPEG", quality=92)
        data = _ask(buf.getvalue(), QUAD_PROMPT, model)
        if not data:
            continue
        raw = data.get("items", [])
        if not isinstance(raw, list):
            continue
        for it in raw:
            if not isinstance(it, dict):
                continue
            bbox = _norm_bbox_pct(it.get("bbox"), crop.width, crop.height)
            if bbox is None:
                continue
            # 裁切座標 → 全圖百分比
            cw, ch = qx2 - qx1, qy2 - qy1
            fx1 = (qx1 + bbox[0] / 100 * cw) / W * 100
            fy1 = (qy1 + bbox[1] / 100 * ch) / H * 100
            fx2 = (qx1 + bbox[2] / 100 * cw) / W * 100
            fy2 = (qy1 + bbox[3] / 100 * ch) / H * 100
            # 去重（與已有項 IoU 高就跳過）
            dup = False
            for ex in items:
                ix1 = max(fx1, ex["bbox_pct"][0]); iy1 = max(fy1, ex["bbox_pct"][1])
                ix2 = min(fx2, ex["bbox_pct"][2]); iy2 = min(fy2, ex["bbox_pct"][3])
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                a1 = (fx2 - fx1) * (fy2 - fy1)
                a2 = (ex["bbox_pct"][2] - ex["bbox_pct"][0]) * \
                     (ex["bbox_pct"][3] - ex["bbox_pct"][1])
                if inter / (a1 + a2 - inter + 1e-9) > 0.4:
                    dup = True
                    break
            if not dup:
                items.append({"desc": str(it.get("desc", "雜物")).strip()[:15],
                              "bbox_pct": [fx1, fy1, fx2, fy2]})
    return {"items": items[:4]}


def verify_objects(image_bytes: bytes, model: str = DEFAULT_MODEL) -> Optional[dict]:
    """清場後的「任意干擾物」複查（VLM 指認+框）。回傳 {"items": [...]} 或 None。"""
    data = _ask(image_bytes, VERIFY_OBJECTS_PROMPT, model)
    if not data:
        return None
    items = []
    raw = data.get("items", data if isinstance(data, list) else [])
    if not isinstance(raw, list):
        raw = []
    for it in raw:
        if not isinstance(it, dict):
            continue
        bbox = it.get("bbox")
        if isinstance(bbox, str):
            import re as _re
            nums = _re.findall(r"[\d.]+", bbox)
            bbox = [float(n) for n in nums[:4]] if len(nums) >= 4 else None
        if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
            continue
        try:
            x1, y1, x2, y2 = (float(bbox[0]), float(bbox[1]),
                              float(bbox[2]), float(bbox[3]))
        except (TypeError, ValueError):
            continue
        # 合理性檢查：0-100、有面積、不超過全圖 90%
        if not (0 <= x1 < x2 <= 100 and 0 <= y1 < y2 <= 100):
            continue
        if (x2 - x1) * (y2 - y1) > 90 * 90:
            continue
        items.append({
            "desc": str(it.get("desc", "雜物")).strip()[:15],
            "bbox_pct": [x1, y1, x2, y2],
        })
    return {"items": items}


def verify_clutter(image_bytes: bytes, model: str = DEFAULT_MODEL) -> Optional[dict]:
    """清理後的殘留檢查（連邊緣半截物體都抓）。回傳：
    {"remaining": [...], "location": "...", "desc": "..."} 或 None。"""
    data = _ask(image_bytes, VERIFY_PROMPT, model)
    if not data:
        return None
    return {
        "remaining": [c for c in (data.get("remaining") or [])
                      if isinstance(c, str) and c in ALLOW_KEYS],
        "location": str(data.get("location", "無")).strip()[:6],
        "desc": str(data.get("desc", "")).strip()[:40],
    }


def _as_bool(v, default=False) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "yes", "1", "是"):
            return True
        if s in ("false", "no", "0", "否"):
            return False
    return default


def score_image(image_bytes: bytes, model: str = DEFAULT_MODEL) -> Optional[dict]:
    """相容舊介面：只回 {"score", "reasons"}。"""
    r = analyze_photo(image_bytes, model)
    if r is None:
        return None
    return {"score": r["total"], "reasons": r["reasons"]}


def ImageOps_exif_transpose(img):
    """EXIF 方向校正（Pillow 9.x 相容包裝）。"""
    try:
        from PIL import ImageOps
        return ImageOps.exif_transpose(img)
    except Exception:
        return img
