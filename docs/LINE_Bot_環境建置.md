# LINE Bot 環境建置｜交給 AI agent 一次完成

> **PDF = 老人家 / 小孩簡單版。**  
> **本 Markdown = AI agent 完整版；請把這份交給 agent 執行。**

## 要做什麼

讓 LINE 用戶輸入 **文字**，bot 把文字交給 AI agent，再把 agent 的 **文字答案**回到 LINE。

本文只處理環境建置，不處理其他媒體。

```text
LINE 文字 → LINE Messaging API → HTTPS /callback
        → Bot server → AI agent → LINE 文字回覆
```

> **Markdown 本身不會自動執行。**  
> 把本文整份貼給具有 **shell + 檔案 + browser** 工具的 AI agent，由它讀取、建置、操作 LINE Console、驗證。  
> 沒有 AI agent 時，才需要照下方人工 checklist 自己做。

---

## AI agent 一次全部辦到：複製這段

```text
請把這份 Markdown 當作任務，在我的電腦一次完成 LINE Bot + AI Agent 環境建置。

目標：
- LINE Bot 收 LINE 文字，交給 AI agent，回傳 LINE 文字。
- 只做環境建置；不要處理其他媒體。
- 讓一般使用者不用自己填任何金鑰或網址；由你查詢、簽發、填入、重啟、驗證。
- 最後使用者只需加 bot 好友，在 LINE 傳 /help 或一句文字。

你已獲得同意，可以：
1. 建立或使用 LINE Developers account。
2. 建立或使用 Messaging API channel。
3. 讀取 Channel secret。
4. 簽發 Channel access token（long-lived）。
5. 建立 / 更新 `.env`：
   LINE_CHANNEL_SECRET
   LINE_CHANNEL_ACCESS_TOKEN
   PUBLIC_BASE
   PORT
6. 安裝必要工具 / Python packages。
7. 建立 text-only FastAPI Bot server：
   - POST /callback
   - GET /health
   - 驗證 X-Line-Signature（Channel secret + raw body + HMAC-SHA256 + Base64）
   - 只處理 event.type=message + message.type=text
   - webhook event / message id 去重
   - 每個 LINE user / group / room 對應 session
   - 先 reply ack，長任務完成後 push 文字結果
   - `run_agent(prompt, session_id, actor_id, source_key, request_id) -> str`
   - 不要讓 user 自稱 admin 就提權；agent tools / workspace / network / write 權限採最小權限
8. 選擇並啟動 AI agent backend。
   - **不需 cloud API key 的首選：本機 Ollama + qwen3:8b。**
   - 檢查 Ollama；必要時安裝；`ollama pull qwen3:8b`；先做 `Reply with only OK` smoke test。
   - 檢查 GPU / RAM / disk；hardware 不足就改 `qwen3:4b` / 較小 model、CPU、或已授權 cloud backend。
   - 若已有指定 agent backend，沿用它；cloud backend 才需要 account + API key + permissions；不要發明 API。
   - 不要刪除既有 model / account / session；不要重置無關設定。
9. 啟動 Bot server。
10. 啟動公開 HTTPS tunnel / reverse proxy / cloud HTTPS。
    - 優先使用既有 tunnel / reserved domain。
    - 沒有 reserved domain 時，取得新的公開 HTTPS URL。
    - 可安裝 `cloudflared` + Cloudflare Quick Tunnel；不需 cloudflare token。
    - ngrok 已登入 / 有 authtoken：可自動讀取 + `ngrok config add-authtoken`；不印 token。
    - Cloudflare 已登入：可建立 tunnel + token；未登入則用 quick tunnel 或標 `BLOCKED_NEED_USER`。
    - production：需要 domain control + DNS + SSL provider token / server；不需要就先用免費 tunnel。
    - 從 ngrok local API / cloudflared output / provider output 讀取 public URL。
    - 不要 kill unknown process；不要刪除既有設定。
11. `PUBLIC_BASE` = 公開 origin（不加 /callback）。
12. LINE Console → Messaging API channel → Webhook settings：
    - Webhook URL = `${PUBLIC_BASE}/callback`
    - Use webhook = ON
    - Verify → Success
13. LINE Official Account Manager：
    - Auto reply = OFF
    - Greeting message = OFF
    - Response mode = chatbot / webhook，不是只自動回覆
14. 同一個 LINE channel 只保留一個 webhook consumer。
15. `.env` 改完重啟 Bot server。
16. `.env`、token、secret、logs 不可外流；不要把真實 value 印到 terminal / PDF / chat / Git。
17. `.gitignore` 加入 `.env`；不要覆蓋無關設定。

驗證：
- local GET http://127.0.0.1:<PORT>/health `ok=true`
- public GET `${PUBLIC_BASE}/health` `ok=true`
- `env_ready=true`（若有；只代表 key 非空）
- LINE Console Verify Success
- 用 synthetic signed webhook 測 `message.type=text`
- 用 LINE app 傳 `/help` 或一句文字，確認 AI agent 文字回覆
- 輸出 `AUTOMATED`、`VERIFIED`、`BLOCKED_NEED_USER`、`NOT_TESTED`

卡住時，只停在真正需要本人的一步，不要假裝完成：
- 尚未登入，且沒有 account / password / 可用 session
- email verification、LINE verification、phone verification
- CAPTCHA、2FA、passkey、biometric、platform security check
- 需要從 email / LINE app / 驗證裝置收 verification code
- 沒有任何可用 public HTTPS source；且無法取得 ngrok token / cloudflare login token / production DNS + provider token
  - 但可改用 **Cloudflare Quick Tunnel**（不需 cloudflare token）或 ngrok 既有帳號 / token
  - production domain / SSL provider token 只有 production 才需要；sandbox 可先不用
- 沒有 AI agent backend key；但本機 Ollama + qwen3:8b 可用時，不需 cloud API key
- hardware 不足；可改用較小 model、CPU、雲端 backend；agent 可檢查 GPU / RAM / disk，但不能創造實體硬體
- 需要 payment / paid domain / paid cloud / 購買硬體；需要本人明確同意 + 可用付款方式
- 平台要求另一個已登入的 LINE app 完成加好友 / 實測
不要重新建立已存在的 channel；不要 reset / revoke / reissue 既有 token，除非明確需要；不要改動無關 webhook。
```

---

## 到底哪些要人工？

| 項目 | AI agent 可自動完成 | 仍需本人 / 外部驗證 |
|---|---|---|
| 建立 `.env` | 是；只填 key，不印 value | 無 |
| `LINE_CHANNEL_SECRET` | 是；從 Console 複製到 `.env` | 需要已登入 LINE Developers |
| `LINE_CHANNEL_ACCESS_TOKEN` | 是；按 Issue + 複製到 `.env` | 需要已登入 + channel 權限 |
| `PUBLIC_BASE` | 是；填入 ngrok / cloudflare / production public origin | 需要可用的公開 HTTPS 來源 |
| Public HTTPS `/callback` | 是；啟動 tunnel + 轉發 + 設定；Cloudflare Quick Tunnel 不需 token | 需要至少一個 public HTTPS source；no reserved domain 時網址會變；production 才需要 domain / DNS / SSL provider token |
| LINE Developers account | 可開啟 / 填表 / 建立；不能代收 verification | email / LINE verification、CAPTCHA、2FA、同意平台 checks |
| Messaging API channel | 可建立 + 填基本資料 | 需要登入 + 必填資料 + platform checks |
| Webhook URL + Verify | 是；填 `PUBLIC_BASE + /callback` + ON + Verify | 需要 LINE Console login + server / ngrok 已連通 |
| Auto reply / greeting | 可關閉 | 需要 LINE Console / Official Account Manager login |
| Bot server | 可建立 + 啟動 + health check | 需要本機 / server + 相依套件 |
| AI agent backend | 可啟動；首選本機 Ollama `qwen3:8b`，不需 cloud API key；也可接已授權 backend | cloud backend 才需要 account / API key；hardware 不足可改小模型 / CPU / cloud；不能創造實體硬體 |
| Ollama model | 可 `ollama pull qwen3:8b` + smoke test；檢查 GPU / RAM / disk | 需要網路、磁碟、硬體；hardware 不足改 `qwen3:4b` / 較小 model / CPU / cloud；不要刪除既有模型 |
| 加好友 + LINE test | 可顯示 QR / 做 synthetic test | 真正 user→bot 訊息要有 LINE app；Verify 不等於完整 user test |
| Secrets 保密 | 不印 value；不進 Git / logs | 你要確保沒有把 value 貼到不該放的地方 |

---

## 只需要照做的人工 checklist

1. 把本文交給 AI agent；告訴它專案資料夾。
2. 若尚未登入 **LINE Developers Console**，登入或註冊；完成 LINE 要求的 verification。
3. 若 agent 要求，提供要用的 email / account / channel 名稱；不要把 secret 貼到聊天裡。
4. 讓 agent 建立 / 選擇 **Messaging API** channel。
5. 讓 agent 取得 `LINE_CHANNEL_SECRET`。
6. 讓 agent 簽發 `LINE_CHANNEL_ACCESS_TOKEN`。
7. 讓 agent 填 `.env`；不要自己輸入 `PUBLIC_BASE`，讓它抓到的 public URL。
8. 讓 agent 啟動 Bot server、AI agent、public HTTPS。
9. 讓 agent 設 LINE webhook `PUBLIC_BASE + /callback`、Use webhook ON、Verify。
10. 讓 agent 關 Auto reply / Greeting。
11. 用 LINE app 掃 QR 加好友；傳 `/help` 或一句普通文字。
12. 若 agent 輸出 `BLOCKED_NEED_USER`，只完成它指出的 **一個**驗證動作，再叫它繼續。

---

## `.env` 名稱（AI agent 自動填）

```dotenv
LINE_CHANNEL_SECRET=
LINE_CHANNEL_ACCESS_TOKEN=
PUBLIC_BASE=https://your-public-domain.example
PORT=8000
```

- `PUBLIC_BASE` 不加 `/callback`。
- LINE webhook = `PUBLIC_BASE + /callback`。
- `LINE_CHANNEL_ACCESS_TOKEN` 不要加 `Bearer `。
- value 不要加多餘空白；通常不要加引號。
- `.env` 不進 Git；不要外流。
- `.env` 改完重啟。

---

## 驗證失敗時，讓 AI agent 先查

- Verify 失敗：public HTTPS；URL 是否含 `/callback`；Use webhook；tunnel；server `/callback`；Verify logs。
- `403 bad signature`：Channel secret；空白 / 引號；同一 channel；raw body；重啟。
- `env_ready=false`：key name；`.env` 位置；value 是否空；restart；同名環境變數。
- LINE 沒反應：webhook ON；auto reply；加好友；message type=text；只有一個 consumer。
- reply / push 失敗：access token；reply token 已用 / 過期；push `to`；quota；LINE API logs。
- public `/health` 好、LINE 不通：webhook URL；tunnel；public URL 是否更新；LINE Console 是否 restart。
- ngrok `ERR_NGROK_334`：已有舊 tunnel / 其他機器；不要 kill unknown；確認是自己的才結束。
- port occupied：先看已在跑的 service 是否可用；不要隨意 kill；改 `PORT` 時同步改轉發。
- `.env` 改了沒效果：restart；key；workspace；value；同名 env。

---

## 安全

- webhook signature 必驗。
- Channel secret / Channel access token / agent key 只放 server-side `.env` 或 secret manager。
- 不要把 secret 印出、截圖、貼 LINE、放 Git、放 log。
- agent 的 tools、workspace、network、write、外發、刪除、付款等權限採最小權限。
- 高風險操作需要人類 approval。
- 不要因為 LINE bot 已串通就開放任意 shell / admin。
- token 洩漏：reissue / revoke；更新 `.env`；restart；清理 logs。
