# Part 6B gate: run on a clean machine / clean Windows user with the network DISABLED.
#   1) install Bharat AI, 2) turn off Wi-Fi AND unplug Ethernet, 3) start the app, 4) run this script.
param([string]$Url = "http://127.0.0.1:8000", [switch]$WithModel)
$Root = Split-Path -Parent $PSScriptRoot
Write-Host "Checking that the internet is really unreachable..."
$online = $false
foreach ($h in "1.1.1.1","8.8.8.8") { if (Test-Connection $h -Count 1 -Quiet -ErrorAction SilentlyContinue) { $online = $true } }
if ($online) { Write-Host "WARNING: this computer is online. The test is only valid with the network off." -ForegroundColor Red } else { Write-Host "PASS  no internet (good)" -ForegroundColor Green }
$py = Join-Path $Root ".venv\Scripts\python.exe"; if (-not (Test-Path $py)) { $py = "python" }
$args2 = @((Join-Path $Root "scripts\smoke_test.py"), "--url", $Url); if ($WithModel) { $args2 += "--with-model" }
& $py @args2
Write-Host "`nManual checks (tick each):"
Write-Host " [ ] The window opened without any 'connecting' error"
Write-Host " [ ] A Tamil question got a Tamil answer; a Thanglish question got a Thanglish answer"
Write-Host " [ ] A PDF was added in the Knowledge base tab and a question about it gave an answer with [1] [2] sources"
Write-Host " [ ] Clicking a source number showed the passage and page"
Write-Host " [ ] Closing and re-opening the app kept the chat history and documents"
Write-Host " [ ] Task Manager shows no connection to a non-local address (Resource Monitor > Network)"
