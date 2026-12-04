<#
.SYNOPSIS
    Starts the Multi-Sensor Telemetry & Digital Twin Visualizer Studio.
.DESCRIPTION
    Launches the HTTP API & 3D digital twin visualization studio for recordings stored in
    data/recordings and opens http://127.0.0.1:8080 in your default browser.
#>
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$recordingsDir = Join-Path $PSScriptRoot "data\recordings"
if (-not (Test-Path $recordingsDir)) {
    New-Item -ItemType Directory -Path $recordingsDir -Force | Out-Null
}

$pyCmd = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $pyCmd) {
    $candidates = @(
        "$env:LOCALAPPDATA\Python\pythoncore-3.14-64\python.exe",
        "$env:LOCALAPPDATA\Python\bin\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe"
    )
    foreach ($cand in $candidates) {
        if (Test-Path $cand) {
            $pyCmd = $cand
            break
        }
    }
}

if (-not $pyCmd) {
    Write-Error "Python not found! Please ensure Python 3.10+ is installed."
    exit 1
}

Write-Host "Starting Visualizer Server on http://127.0.0.1:8080..." -ForegroundColor Green
Start-Process "http://127.0.0.1:8080"
& $pyCmd "ui\visualizer_server.py" --host 127.0.0.1 --port 8080 --recordings $recordingsDir

