# Starts the Bharat AI backend on localhost only.  Run from anywhere:
#   powershell -ExecutionPolicy Bypass -File scripts\start_backend.ps1
$Root = Split-Path -Parent $PSScriptRoot
Set-Location (Join-Path $Root "backend")
& (Join-Path $Root ".venv\Scripts\python.exe") -m uvicorn app.main:app --host 127.0.0.1 --port 8000
