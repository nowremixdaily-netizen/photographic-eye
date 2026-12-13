# 攝影眼 LINE Bot — 一鍵上線前置檢查 + 啟動包裝（不改動 run.ps1 / bot.py）
# 自動補齊/引導：Ollama 檢查 → ngrok 檢查 → AI venv 檢查（缺了自動建立）→ .env 檢查 → 呼叫既有 run.ps1（看門狗）
# 雙擊 START-HERE.bat 即可；-PreflightOnly 只檢查不啟動（測試用）。

param([switch]$PreflightOnly)

$ErrorActionPreference = "Continue"
Set-Location -LiteralPath $PSScriptRoot

Write-Host "== 攝影眼 LINE Bot 一鍵啟動（前置檢查） ==" -ForegroundColor Cyan
$problems = 0

# ---------------------------------------------------------------- 1) Ollama
$ollama = Get-Command ollama -ErrorAction SilentlyContinue
if ($ollama) {
    Write-Host "[1/4] Ollama 已安裝 ✓" -ForegroundColor Green
} else {
    Write-Host "[1/4] ✗ 找不到 ollama，請先安裝：https://ollama.com/download（裝好後重跑本腳本）" -ForegroundColor Red
    $problems++
}

# ---------------------------------------------------------------- 2) ngrok
$ngrok = Get-Command ngrok -ErrorAction SilentlyContinue
if ($ngrok) {
    Write-Host "[2/4] ngrok 已安裝 ✓" -ForegroundColor Green
} else {
    Write-Host "[2/4] ✗ 找不到 ngrok，請先安裝：https://ngrok.com/download（裝好後重跑本腳本，authtoken 沿用既有設定）" -ForegroundColor Red
    $problems++
}

# ---------------------------------------------------------------- 3) AI venv
$AiPy = "C:\Users\V\.venvs\photography-eye-ai\Scripts\python.exe"
if (Test-Path $AiPy) {
    Write-Host "[3/4] AI venv 已存在 ✓" -ForegroundColor Green
} elseif ($PreflightOnly) {
    Write-Host "[3/4] ✗ AI venv 不存在（$AiPy）— 正式執行時會自動建立並安裝 requirements（torch 下載較大，需時較久）" -ForegroundColor Red
    $problems++
} else {
    Write-Host "[3/4] AI venv 不存在，自動建立並安裝依賴（torch 下載較大，首次需要一段時間）…" -ForegroundColor Yellow
    & python -m venv "C:\Users\V\.venvs\photography-eye-ai"
    & $AiPy -m pip install -r requirements.txt
    if (Test-Path $AiPy) { Write-Host "      AI venv 建立完成 ✓" -ForegroundColor Green }
    else { Write-Host "      ✗ venv 建立失敗，請手動處理後重跑" -ForegroundColor Red; $problems++ }
}

# ---------------------------------------------------------------- 4) .env
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "[4/4] 已從 .env.example 建立 .env，請在記事本填入 LINE 憑證後重跑本腳本" -ForegroundColor Yellow
    Start-Process notepad ".env"
    $problems++
} else {
    $cfg = @{}
    Get-Content ".env" | ForEach-Object {
        if ($_ -match "^\s*([^#=]+)=(.*)$") { $cfg[$Matches[1].Trim()] = $Matches[2].Trim() }
    }
    $missing = @()
    foreach ($k in "LINE_CHANNEL_SECRET", "LINE_CHANNEL_ACCESS_TOKEN") {
        if (-not $cfg[$k]) { $missing += $k }
    }
    if ($missing.Count -gt 0) {
        Write-Host "[4/4] ✗ .env 缺值：$($missing -join ', ') — 已開啟記事本，請照 README「設定（首次）」填入後重跑" -ForegroundColor Red
        if (-not $PreflightOnly) { Start-Process notepad ".env" }
        $problems++
    } else {
        Write-Host "[4/4] .env 憑證齊全 ✓" -ForegroundColor Green
    }
}

if ($PreflightOnly) {
    if ($problems -eq 0) { Write-Host "[preflight] 全部就緒 ✓ 可一鍵啟動" -ForegroundColor Green; exit 0 }
    else { Write-Host "[preflight] 有 $problems 項待處理（見上）" -ForegroundColor Red; exit 1 }
}
if ($problems -gt 0) {
    Write-Host "前置檢查未通過（$problems 項），處理完後重跑本腳本即可一鍵啟動。" -ForegroundColor Red
    exit 1
}

Write-Host "前置檢查全部通過 ✓ 呼叫既有 run.ps1 啟動（Ollama → ngrok → bot 看門狗）…" -ForegroundColor Green
& ".\run.ps1"
