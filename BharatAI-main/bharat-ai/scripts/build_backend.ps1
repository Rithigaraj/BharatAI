# Part 6B step 1: freeze the backend into backend\dist\bharat-server\bharat-server.exe
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root ".venv\Scripts\python.exe"
Set-Location (Join-Path $Root "backend")
& $Py -m pip install pyinstaller
& $Py -m PyInstaller bharat.spec --noconfirm --clean
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
# quick check: the frozen backend must answer /health on its own
$exe = Join-Path $Root "backend\dist\bharat-server\bharat-server.exe"
$p = Start-Process $exe -ArgumentList @("--port","8765","--home",(Join-Path $env:TEMP "bharat_build_test")) -PassThru -WindowStyle Hidden
Start-Sleep 8
try { (Invoke-RestMethod http://127.0.0.1:8765/health -TimeoutSec 10).status; Write-Host "Frozen backend answers /health" -ForegroundColor Green }
catch { Write-Host "Frozen backend did not answer: $_" -ForegroundColor Red } finally { Stop-Process -Id $p.Id -Force }
