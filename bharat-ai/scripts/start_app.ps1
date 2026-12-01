# Starts the backend and opens the Bharat AI window (Edge/Chrome in app mode: no address bar, no extra install).
#   powershell -ExecutionPolicy Bypass -File scripts\start_app.ps1
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$Port = 8000
$be = Start-Process -FilePath $Py -ArgumentList @("-m","uvicorn","app.main:app","--host","127.0.0.1","--port",$Port) -WorkingDirectory (Join-Path $Root "backend") -PassThru -WindowStyle Minimized
$ok = $false
for ($i = 0; $i -lt 60; $i++) { try { Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2 | Out-Null; $ok = $true; break } catch { Start-Sleep -Milliseconds 700 } }
if (-not $ok) { Write-Host "Backend did not start. Run scripts\start_backend.ps1 to see the error." -ForegroundColor Red; exit 1 }
$url = "http://127.0.0.1:$Port/"
$edge = "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe"
if (Test-Path $edge) { Start-Process $edge "--app=$url" } else { Start-Process $url }
Write-Host "Bharat AI is running at $url   (close this window or press Ctrl+C to stop the backend)"
try { Wait-Process -Id $be.Id } finally { if (-not $be.HasExited) { Stop-Process -Id $be.Id } }
