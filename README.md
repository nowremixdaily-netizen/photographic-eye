# 攝影眼 (Photography Eye) — LINE Bot

> 📦 本專案於 **2026-12-04** 因清理腳本誤刪（原 244 檔），**2026-12-09** 依 opencode shell 紀錄重建。
> LINE 頻道與 ngrok 固定網址從未變動，好友名單不受影響。

## 功能

使用者傳照片給 LINE bot：

1. **AI 評分**：雙評審（大眾審美＋影像技術）× 五維度評 0–100 分
2. **🧹 雜物移除**：路人/車輛擋住主體時，YOLO 偵測 → SAM 摳圖 → LaMa AI 補景
   （安全規則：主體是人的照片絕不移除人物）
3. **📐 廣角失真校正**：直線偵測自估桶狀變形係數並校正
4. **AI 超解析**：模糊/噪點照片走 Real-ESRGAN 4 倍修復
5. **對症修圖**：弱項維度加重修圖力道（含夕陽/夜景氛圍保護）
6. **三風格競賽**：自然/鮮豔/電影感三版全評分，**原圖也參賽**——
   沒有風格能超越原圖時誠實回原圖不硬修

## 環境需求

| 項目 | 說明 |
|---|---|
| AI venv | `C:\Users\V\.venvs\photography-eye-ai`（CUDA torch＋YOLO/SAM/LaMa） |
| Ollama | `ollama pull qwen2.5vl:7b` |
| ngrok | v3，authtoken 已設定（static domain） |
| Real-ESRGAN（選配） | 放 `tools/`，低畫質照片自動啟用 |

> ⚠️ **venv 必須放在純英文路徑**——torch 的 DLL 在含中文的資料夾會載入失敗
> （本專案資料夾路徑含中文，所以 venv 放 `C:\Users\V\.venvs\`）。

> 🧪 **模型 A/B 紀錄（2026-12-09）**：qwen3-vl:8b 實測單次評分 58-103 秒
> （qwen2.5vl:7b 只要 2-3.5 秒），品質無明顯提升 → 維持 qwen2.5vl:7b。
> 換電腦或 Ollama 更新後可重跑 `python models_test.py` 再驗一次。

### Real-ESRGAN 工具（AI 超解析）

`tools/` 不在版控內，新機器需手動下載：

1. 下載 https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip
2. 解壓到 `tools/`（裡面要有 `realesrgan-ncnn-vulkan.exe` 與 `models/realesrgan-x4plus.*`）
3. 不放也不會壞——bot 會自動跳過超解析，只做一般修圖

## 設定（首次）— LINE 串接

1. 開啟 [LINE Developers Console](https://developers.line.biz) → 你的「攝影眼」頻道（Messaging API channel）
2. 「Basic settings」複製 **Channel secret** → 填入 `.env` 的 `LINE_CHANNEL_SECRET`
3. 「Messaging API」頁最下方 **Issue** 一個新的 **Channel access token**（長效型）→ 填入 `.env` 的 `LINE_CHANNEL_ACCESS_TOKEN`
   （重新發行後舊 token 立即失效；secret/token 都以同一個頻道的值為準，並重啟 bot）
4. `.env` 其餘串接相關欄位：
   - `PUBLIC_BASE`：對外網址**備援值**。程式實際優先順序是「live ngrok 網址（查 `127.0.0.1:4040/api/tunnels`）→ webhook 請求的 Host → `PUBLIC_BASE`」，所以 ngrok 網址變了不用改 `.env`，回傳圖片的網址會自動跟著新的公開網址走；但 LINE Console 的 webhook URL 還是要改成新網址。
   - `PORT`：bot 本機埠，預設 8000（`run.ps1` 的 ngrok 也是轉到 8000，改埠要兩邊一起改）。
5. 「Messaging API」→「Webhook settings」：
   - URL 填 `https://aspect-subarctic-chowder.ngrok-free.dev/callback`
     （`run.ps1` 啟動 ngrok 時以 `--url` 強制使用這個 static domain）
   - 打開 **Use webhook**，按 **Verify** 應回 `200`：
     - 403 = 簽章不符（Channel secret 與頻道不符）。bot 會在 log 印 `destination`，核對是不是貼錯頻道的 secret/token
     - Verify 失敗也可能是 ngrok 沒跑或 bot 沒啟動，先完成下方「啟動」再驗證
6. 串接驗證（接法見下「啟動」健康檢查）：`/health` 的 `env_ready=true`、`webhook_url` 與 Console 設定相同；另開一個 LINE 帳號加 bot 好友應收到歡迎訊息，傳張照片應先收到「收到！」回覆。

## 啟動

```powershell
cd C:\Users\V\Documents\預設專案\content-ops\side\photography-eye
.\run.ps1
```

- 健康檢查：瀏覽器開 `http://127.0.0.1:8000/health`，核對三個欄位：
  - `"env_ready": true`：Channel secret + access token 都已載入
  - `"webhook_url"`：等於 LINE Console 的 Webhook URL 設定（不一致就是串接失敗的主因）
  - `"quota": {"monthly": ..., "used": ...}`：LINE 免費額度用量（push 超過免費額度會被 LINE 拒絕）
- 之後在 LINE 上直接傳照片給 bot 測試：應先收到「收到！」ack，處理完回傳結果（reply token 過期時自動改用 push）

> ⚠️ `.env` 是在服務啟動時讀取的：**改完 `.env` 一定要重啟服務**才會生效。
> 若 ngrok 報「endpoint already online (ERR_NGROK_334)」，代表有舊 ngrok 還在跑：
> 工作管理員結束所有 ngrok.exe 再重試。
> 若 LINE Console 按 Verify 回 403：看 `bot.log` 的「簽章不符」行（有 destination 與事件類型），多半是貼錯頻道的 secret/token，重新複製同一頻道的值再重啟。

## 檔案

| 檔案 | 用途 |
|---|---|
| `bot.py` | FastAPI webhook 主程式（port 8000） |
| `scoring.py` | Ollama qwen2.5vl 評分 |
| `polish.py` | OpenCV 修圖管線（強度 1–3） |
| `.env` | 頻道憑證（勿外流） |
| `run.ps1` | 一鍵啟動（uvicorn + ngrok） |
| `FLOW.md` | 完整流程文件 |
| `selftest.py` | 本地測試：生爛圖 → 評分 → 修圖 → 再評分 |
| `webhook_test.py` | 模擬 LINE webhook 事件打本機 `/callback` |
| `out/` | 修圖輸出（bot 透過 `/files/` 對外提供給 LINE） |

## 事故備忘

- 2026-12-04 23:42：清理腳本把專案搬進 `pe_safe_20261204_234221` 暫存後又刪除暫存，244 → 1 檔
- 教訓：重要專案記得 `git init` + 定期 commit；本資料夾目前仍無版控
