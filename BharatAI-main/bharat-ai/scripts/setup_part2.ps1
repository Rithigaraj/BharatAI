# Installs Part 2 Python packages into the existing venv.
$Root = Split-Path -Parent $PSScriptRoot
& (Join-Path $Root ".venv\Scripts\python.exe") -m pip install -r (Join-Path $Root "requirements.txt")
Write-Host "Part 2 packages installed. Next: edit backend\settings.json (model), then see README_PART2.md" -ForegroundColor Green
