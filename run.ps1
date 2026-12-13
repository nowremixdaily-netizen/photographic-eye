# 攝影眼 LINE Bot — 一鍵上線（含自動復活看門狗）
# 會自動補齊：Ollama 服務 → ngrok 隧道 → bot 主服務
# 看門狗：bot 死掉 2 秒內自動拉起；監看模式看到 bot 死了也會接手
# 關閉此視窗 = 全部停止

$ErrorActionPreference = "Continue"
Set-Location -LiteralPath $PSScriptRoot

Write-Host "== 攝影眼一鍵上線 ==" -ForegroundColor Cyan

function Test-Port($port) {
    try {
        $c = New-Object Net.Sockets.TcpClient
        $c.Connect("127.0.0.1", $port); $c.Close(); return $true
    } catch { return $false }
}

# ---------------------------------------------------------------- 1) Ollama
if (Test-Port 11434) {
    Write-Host "[1/3] Ollama 已在執行 ✓" -ForegroundColor Green
} else {
    Write-Host "[1/3] 啟動 Ollama 服務…" -ForegroundColor Yellow
    Start-Process "ollama" -ArgumentList "serve" -WindowStyle Hidden
    $ok = $false
    foreach ($i in 1..15) { Start-Sleep -Seconds 1; if (Test-Port 11434) { $ok = $true; break } }
    if ($ok) { Write-Host "      Ollama 啟動完成 ✓" -ForegroundColor Green }
    else { Write-Host "      ⚠ Ollama 沒起來，評分功能會離線（bot 仍會運作）" -ForegroundColor Red }
}

$model = & ollama list 2>$null | Select-String "qwen2.5vl"
if (-not $model) {
    Write-Host "      qwen2.5vl 尚未下載，開始下載（首次需要幾分鐘）…" -ForegroundColor Yellow
    & ollama pull qwen2.5vl:7b
}

# ---------------------------------------------------------------- 2) ngrok
$ngrok = Get-Process ngrok -ErrorAction SilentlyContinue
if ($ngrok) {
    Write-Host "[2/3] ngrok 已在執行 ✓" -ForegroundColor Green
} else {
    Start-Process ngrok -ArgumentList "http","127.0.0.1:8000","--url=https://aspect-subarctic-chowder.ngrok-free.dev" -WindowStyle Minimized
    Start-Sleep -Seconds 5
    Write-Host "      ngrok 隧道已啟動 → https://aspect-subarctic-chowder.ngrok-free.dev" -ForegroundColor Green
}

# ---------------------------------------------------------------- 3) bot
$AiPy = "C:\Users\V\.venvs\photography-eye-ai\Scripts\python.exe"
if (-not (Test-Path $AiPy)) {
    Write-Host "✗ 找不到 AI venv（$AiPy）。不啟動 — 避免『沒有 YOLO/CUDA 的靜默降級』（2026-12-12 事故）" -ForegroundColor Red
    Write-Host "  請先重建 venv 或修正路徑，再執行本腳本。" -ForegroundColor Red
    exit 1
}

if (Test-Port 8000) {
    Write-Host "[3/3] bot 已在執行 ✓（監看模式：死了會自動接手）" -ForegroundColor Green
    while (Test-Port 8000) { Start-Sleep -Seconds 20 }
    Write-Host "[watchdog] bot 停了 → 接手重啟" -ForegroundColor Yellow
}

Write-Host "[3/3] bot 服務啟動於 http://127.0.0.1:8000" -ForegroundColor Green
Write-Host "   當機自動重啟中（2秒內）；關閉此視窗 = 全部停止" -ForegroundColor DarkGray

# 永不刪除的當機證據 log
Add-Content -Path ".\bot.log" -Value "`n===== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') 啟動 =====" -Encoding UTF8

while ($true) {
    & $AiPy -m uvicorn bot:app --host 127.0.0.1 --port 8000 2>&1 |
        Tee-Object -FilePath ".\bot.log" -Append
    Write-Host "[watchdog] bot 結束（exit $LASTEXITCODE），2 秒後自動重啟…" -ForegroundColor Yellow
    Start-Sleep -Seconds 2
}
