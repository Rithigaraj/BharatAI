<#
.SYNOPSIS
    Run local Tamil-words-in-English detection, Tamil/English Romanization & Tanglish chat using Ollama (no Python required).
.EXAMPLE
    .\scripts\run_tanglish_ollama.ps1
    .\scripts\run_tanglish_ollama.ps1 -Detect "Naan naalaikku office poren, file anupuren."
    .\scripts\run_tanglish_ollama.ps1 -Romanize "வணக்கம், நீங்க எப்படி இருக்கீங்க?"
    .\scripts\run_tanglish_ollama.ps1 -Prompt "Convert to Tanglish: I am going home now."
#>
param(
    [string]$Model = "bharat-tanglish",
    [string]$HostUrl = "http://127.0.0.1:11434",
    [string]$Prompt = "",
    [string]$Romanize = "",
    [string]$Detect = ""
)

[Console]::InputEncoding  = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

function Invoke-OllamaChat {
    param([array]$Messages)
    $payload = @{
        model    = $Model
        stream   = $false
        messages = $Messages
    } | ConvertTo-Json -Depth 6
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($payload)
    try {
        $res = Invoke-RestMethod -Uri "$HostUrl/api/chat" -Method Post -Body $bytes -ContentType "application/json; charset=utf-8" -TimeoutSec 180
        return $res
    } catch {
        Write-Host "`n[Error] Could not reach Ollama at $HostUrl or model '$Model' is missing." -ForegroundColor Red
        Write-Host "Make sure Ollama is running and run:  ollama create $Model -f finetune\Modelfile.local" -ForegroundColor Yellow
        exit 1
    }
}

if ($Detect) {
    $q = "Detect language: $Detect"
    $res = Invoke-OllamaChat -Messages @(@{ role = "user"; content = $q })
    Write-Output $res.message.content
    exit 0
}

if ($Romanize) {
    $q = "Romanize this text into natural Roman letters (Tanglish). Output only the romanized text: $Romanize"
    $res = Invoke-OllamaChat -Messages @(@{ role = "user"; content = $q })
    Write-Output $res.message.content
    exit 0
}

if ($Prompt) {
    $res = Invoke-OllamaChat -Messages @(@{ role = "user"; content = $Prompt })
    Write-Output $res.message.content
    exit 0
}

Write-Host "Bharat AI Local Tanglish Runner (model: $Model)" -ForegroundColor Cyan
Write-Host "Commands: /detect <text> | /romanize <text> | /reset | /exit" -ForegroundColor DarkGray
$history = @()

while ($true) {
    Write-Host -NoNewline "`nYou: " -ForegroundColor Green
    $line = [Console]::ReadLine()
    if ($null -eq $line) { break }
    $line = $line.Trim()
    if (-not $line) { continue }
    if ($line -eq "/exit" -or $line -eq "/quit") { break }
    if ($line -eq "/reset") {
        $history = @()
        Write-Host "[Conversation cleared]" -ForegroundColor Yellow
        continue
    }

    if ($line.StartsWith("/detect ")) {
        $q = "Detect language: " + $line.Substring(8).Trim()
        $res = Invoke-OllamaChat -Messages @(@{ role = "user"; content = $q })
        $reply = $res.message.content
    } elseif ($line.StartsWith("/romanize ")) {
        $q = "Romanize this text into natural Roman letters (Tanglish). Output only the romanized text: " + $line.Substring(10).Trim()
        $res = Invoke-OllamaChat -Messages @(@{ role = "user"; content = $q })
        $reply = $res.message.content
    } else {
        $history += @{ role = "user"; content = $line }
        $res = Invoke-OllamaChat -Messages $history
        $reply = $res.message.content
        $history += @{ role = "assistant"; content = $reply }
    }

    $toks = $res.eval_count
    $sec  = if ($res.eval_duration) { [math]::Round($res.eval_duration / 1e9, 2) } else { 0 }
    $tps  = if ($sec -gt 0) { [math]::Round($toks / $sec, 1) } else { 0 }
    Write-Host "AI: $reply" -ForegroundColor White
    Write-Host "[$toks tokens | $sec s | $tps tok/s]" -ForegroundColor DarkGray
}
