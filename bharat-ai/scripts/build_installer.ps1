# Part 6B step 2: stage everything and build the Windows installer (multi-GB). Needs Node.js 20+.
#   powershell -ExecutionPolicy Bypass -File scripts\build_installer.ps1 -Models "qwen2.5:3b,bge-m3"
param([string]$Models = "qwen2.5:3b", [string]$OllamaDir = "$env:LOCALAPPDATA\Programs\Ollama", [string]$TesseractDir = "C:\Program Files\Tesseract-OCR")
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$Res = Join-Path $Root "electron\resources"
if (-not (Test-Path (Join-Path $Root "backend\dist\bharat-server\bharat-server.exe"))) { throw "Run scripts\build_backend.ps1 first." }
if (-not (Test-Path (Join-Path $OllamaDir "ollama.exe"))) { throw "ollama.exe not found in $OllamaDir (use -OllamaDir)." }
Remove-Item $Res -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force "$Res\backend","$Res\ollama","$Res\ollama-models","$Res\tesseract" | Out-Null
Copy-Item "$Root\backend\dist\bharat-server\*" "$Res\backend" -Recurse
Copy-Item "$OllamaDir\*" "$Res\ollama" -Recurse
& $Py (Join-Path $Root "scripts\stage_models.py") --models $Models --out "$Res\ollama-models"
if ($LASTEXITCODE -ne 0) { throw "stage_models failed" }
if (Test-Path "$TesseractDir\tesseract.exe") { Copy-Item "$TesseractDir\*" "$Res\tesseract" -Recurse } else { Write-Host "Tesseract not found: the installer will have no OCR." -ForegroundColor Yellow }
Set-Location (Join-Path $Root "electron")
npm install
npm run dist
Write-Host "Installer: $Root\electron\dist\  (expect several GB)" -ForegroundColor Green
