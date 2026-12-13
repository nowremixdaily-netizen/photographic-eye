# 攝影眼 — 流程文件（FLOW）v3

```
LINE 用戶
   │ 傳照片 (image message)
   ▼
ngrok 隧道 ── Console webhook 預設 https://aspect-subarctic-chowder.ngrok-free.dev/callback（實際對外網址由 public_base_url() 動態決定：live ngrok 優先，PUBLIC_BASE 只做備援）
   │
   ▼
FastAPI bot.py (127.0.0.1:8000)
   ├─ Base64 簽章驗證（X-Line-Signature）
   ├─ message_id 去重（防 LINE 重送）
   ├─ 立即回覆 ack → return 200（reply token 單次使用，結果改 push）
   └─ BackgroundTask:
        1. GET api-data.line.me/v2/bot/message/{id}/content   ← 注意：內容下載專用網域
        2. 雙評審維度分析（Ollama qwen2.5vl / qwen3-vl）
           ├─ 大眾評審：曝光/構圖/色彩/清晰/吸睛 五維度
           └─ 技術評審：曝光/色彩/清晰/噪點 四維度
           → 加權總分 + 待加強維度清單
        3. B5 條件觸發：sharpness<55 或 noise<45
           → Real-ESRGAN 超解析修復（tools/realesrgan-ncnn-vulkan.exe, GPU）
        4. 對症修圖（弱項維度加重力道）
           噪點抑制 → 氛圍感知白平衡 → 曝光 gamma → 色階 → CLAHE → vibrance → 銳化
        5. B4 三風格競賽：自然 / 鮮豔 / 電影感(teal-orange)
           每版重新雙評審評分 → 回傳總分最高那版
        6. Reply 失敗（token 已用）→ 自動改 Push
             ├─ text：原圖/修圖後分數 + 維度 + 勝出風格
             └─ image：{public_base_url()}/files/line_{id}_fixed.jpg（live ngrok 優先）
```

## 修圖管線（polish.py）

| 步驟 | 做法 |
|---|---|
| 噪點抑制 | 技術評審 noise<65 時 fastNlMeansDenoising |
| 氛圍白平衡 | 灰世界，暖色調場景（夕陽）僅 25% 校正保意境 |
| 曝光校正 | LAB 平均亮度 gamma 拉到 0.48 目標 |
| 色階拉伸 | 百分位 0.7~99.4%，曝光弱項拉更開 |
| CLAHE | L 通道局部對比，clip 1.3~2.2 |
| vibrance | 低飽和補多、膚色半量保護 |
| 銳化 | unsharp mask，噪點多時收斂 |
| 三風格 | 自然=上述結果；鮮豔=+vibrance+S曲線+微亮；電影感=teal-shadow/orange-highlight+膚色保護 |

## 評分（scoring.py）

- 端點：`http://127.0.0.1:11434/api/chat`（Ollama，format:json）
- 模型：`.env` 的 OLLAMA_MODEL（qwen2.5vl:7b，可用 qwen3-vl:8b）
- 權重：曝光.20 構圖.25 色彩.20 清晰.15 吸睛.20
- 弱項（<62 分）回報給修圖模組對症下藥

## 無條件修圖原則

> 「不管分數無條件都修圖成分數更高的照片」

- 評分服務掛掉 → 仍修圖回傳
- 三風格全部低於原圖 → 回傳相對最高分那版
- 誠實評分：高分好照不硬灌（87+ 已屬頂標）
