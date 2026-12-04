# One-click setup + start for Bharat AI (Windows, Ollama + qwen2.5:3b).
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Py = Join-Path $Root ".venv\Scripts\python.exe"

Write-Host "`n[1/4] Python environment" -ForegroundColor Cyan
if (-not (Test-Path $Py)) { python -m venv (Join-Path $Root ".venv") }
& $Py -m pip install --upgrade pip -q
& $Py -m pip install -r (Join-Path $Root "requirements.txt") -q
if ($LASTEXITCODE -ne 0) { Write-Host "pip install failed. Check your internet connection (only needed for this step) and Python 3.10+." -ForegroundColor Red; exit 1 }

Write-Host "`n[2/4] Ollama" -ForegroundColor Cyan
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) { Write-Host "Ollama is not installed. Get it from https://ollama.com/download then run this script again." -ForegroundColor Red; exit 1 }
try { Invoke-RestMethod http://127.0.0.1:11434/api/version -TimeoutSec 3 | Out-Null } catch { Start-Process ollama -ArgumentList "serve" -WindowStyle Hidden; Start-Sleep -Seconds 4 }
$have = (& ollama list) -join "`n"
if ($have -notmatch "qwen2.5:3b") { Write-Host "Downloading qwen2.5:3b (about 2 GB, once)..."; & ollama pull qwen2.5:3b }
# multilingual search model: lets you ask in Tamil/Hindi/etc. about a document in another language (about 1.2 GB, once)
if ($have -notmatch "bge-m3") { Write-Host "Downloading bge-m3 (about 1.2 GB, once)..."; & ollama pull bge-m3 }

Write-Host "`n[3/4] Starting the app" -ForegroundColor Cyan
$be = Start-Process -FilePath $Py -ArgumentList @("-m","uvicorn","app.main:app","--host","127.0.0.1","--port","8000") -WorkingDirectory (Join-Path $Root "backend") -PassThru -WindowStyle Minimized
$ok = $false
for ($i = 0; $i -lt 60; $i++) { try { Invoke-RestMethod "http://127.0.0.1:8000/health" -TimeoutSec 2 | Out-Null; $ok = $true; break } catch { Start-Sleep -Milliseconds 700 } }
if (-not $ok) { Write-Host "Backend did not start. Run:  cd backend ; ..\.venv\Scripts\python -m uvicorn app.main:app" -ForegroundColor Red; exit 1 }

Write-Host "`n[4/4] Open http://127.0.0.1:8000/  (close this window to stop)" -ForegroundColor Green
Start-Process "http://127.0.0.1:8000/"
try { Wait-Process -Id $be.Id } finally { if (-not $be.HasExited) { Stop-Process -Id $be.Id } }
