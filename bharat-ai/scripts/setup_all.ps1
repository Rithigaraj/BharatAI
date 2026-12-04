# One-time setup for Parts 4 to 7. Run from the project folder:
#   powershell -ExecutionPolicy Bypass -File scripts\setup_all.ps1
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { Write-Host "Creating virtual environment..."; python -m venv (Join-Path $Root ".venv") }
& $Py -m pip install --upgrade pip
& $Py -m pip install -r (Join-Path $Root "requirements-dev.txt")
if ($LASTEXITCODE -ne 0) {
  Write-Host "A package failed to install. If it is fasttext-wheel, the rest still works: it is optional (requirements-optional.txt) and run again." -ForegroundColor Yellow
}

Write-Host "`n--- Ollama ---"
try { $tags = Invoke-RestMethod http://127.0.0.1:11434/api/tags -TimeoutSec 5; Write-Host ("Ollama is running. Models: " + (($tags.models | ForEach-Object { $_.name }) -join ", ")) }
catch { Write-Host "Ollama is not running. Start it, then run this script again." -ForegroundColor Yellow }
Write-Host "Optional but recommended for better document search (small, about 1.2 GB):   ollama pull bge-m3"
Write-Host "Without it the app still searches documents (keyword + built-in character matching)."

Write-Host "`n--- Tesseract OCR (for scanned and old-font PDFs) ---"
$tess = (Get-Command tesseract -ErrorAction SilentlyContinue)
if (-not $tess -and (Test-Path "C:\Program Files\Tesseract-OCR\tesseract.exe")) { $tess = "C:\Program Files\Tesseract-OCR\tesseract.exe" }
if ($tess) { Write-Host "Found Tesseract. Languages installed:"; & ($(if ($tess -is [string]) { $tess } else { $tess.Source })) --list-langs }
else { Write-Host "Not found. Install the UB-Mannheim build (https://github.com/UB-Mannheim/tesseract/wiki), and tick Tamil, Hindi (and other Indian languages) in the installer's 'Additional language data' list." -ForegroundColor Yellow }

Write-Host "`n--- Self-test (no Ollama needed) ---"
Set-Location (Join-Path $Root "backend")
& $Py -m pytest -q
Write-Host "`nDone. Start the app with:  powershell -ExecutionPolicy Bypass -File scripts\start_app.ps1" -ForegroundColor Green
