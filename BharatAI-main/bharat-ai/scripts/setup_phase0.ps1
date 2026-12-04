# Bharat AI - Phase 0 setup (Windows 10/11, PowerShell, no admin needed except winget prompts)
# Run:  powershell -ExecutionPolicy Bypass -File .\setup_phase0.ps1
# Edit $ModelsDir if you want the Ollama models on another drive (needs ~25 GB free).

$ErrorActionPreference = "Stop"
$Root      = Join-Path $HOME "bharat-ai"
$ModelsDir = Join-Path $Root "data\ollama_models"

Write-Host "`n== 1. System check ==" -ForegroundColor Cyan
Get-CimInstance Win32_ComputerSystem | Select-Object Manufacturer, Model, @{n="RAM_GB";e={[math]::Round($_.TotalPhysicalMemory/1GB,1)}} | Format-List
(Get-CimInstance Win32_OperatingSystem).Caption
(Get-CimInstance Win32_Processor).Name
Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion | Format-Table -AutoSize
$free = [math]::Round((Get-PSDrive -Name ($HOME.Substring(0,1))).Free/1GB,1)
Write-Host "Free disk on the drive holding your profile: $free GB"
if ($free -lt 40) { Write-Warning "Less than 40 GB free. Move OLLAMA_MODELS to a bigger drive (edit `$ModelsDir)." }

Write-Host "`n== 2. Install tools (skips anything already present) ==" -ForegroundColor Cyan
function Ensure($cmd, $wingetId) {
    if (Get-Command $cmd -ErrorAction SilentlyContinue) { Write-Host "$cmd already installed" }
    else { Write-Host "Installing $wingetId ..."; winget install --id $wingetId -e --accept-package-agreements --accept-source-agreements }
}
Ensure "py"     "Python.Python.3.11"
Ensure "git"    "Git.Git"
Ensure "code"   "Microsoft.VisualStudioCode"
Ensure "ollama" "Ollama.Ollama"

Write-Host "`n== 3. Project folders ==" -ForegroundColor Cyan
$dirs = "backend\app\core","backend\app\api","backend\app\rag","backend\data","backend\tests",
        "eval\datasets","eval\reports","frontend","scripts","docs", "data\ollama_models"
foreach ($d in $dirs) { New-Item -ItemType Directory -Force -Path (Join-Path $Root $d) | Out-Null }

Write-Host "`n== 4. Python virtual environment ==" -ForegroundColor Cyan
Set-Location $Root
if (-not (Test-Path ".venv")) { py -3.11 -m venv .venv }
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv\Scripts\python.exe" -m pip install requests psutil

Write-Host "`n== 5. Ollama environment variables (user level) ==" -ForegroundColor Cyan
[Environment]::SetEnvironmentVariable("OLLAMA_HOST", "127.0.0.1:11434", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_MODELS", $ModelsDir, "User")
[Environment]::SetEnvironmentVariable("OLLAMA_KEEP_ALIVE", "10m", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_MAX_LOADED_MODELS", "1", "User")

Write-Host "`nDone. NEXT: quit Ollama from the system tray, close this window, open a NEW PowerShell, then run:" -ForegroundColor Green
Write-Host "  ollama --version     (Gemma 4 needs 0.22 or newer)"
Write-Host "  cd $Root ; .\.venv\Scripts\Activate.ps1"
