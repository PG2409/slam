<#
.SYNOPSIS
    Runs the Complete End-to-End Visual-Inertial ArUco SLAM Demonstration.
.DESCRIPTION
    Executes all 5 course experimental regimes, generates publication-quality
    comparative trajectory plots against ground truth, and launches the interactive
    3D Web Visualizer at http://localhost:8000.
#>
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

Write-Host "==========================================================================" -ForegroundColor Cyan
Write-Host " IE415: Visual-Inertial SLAM with Fiducial Landmark Anchors" -ForegroundColor Green
Write-Host " Automated Full-Pipeline Demonstration & Trajectory Visualization" -ForegroundColor Cyan
Write-Host "==========================================================================" -ForegroundColor Cyan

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

Write-Host "[*] Step 1: Running all 5 experimental regimes & generating comparative plots..." -ForegroundColor Yellow
& $pyCmd "demo.py"

Write-Host "[*] Step 2: Verification of Automated Test Suite..." -ForegroundColor Yellow
& $pyCmd -m pytest tests/ -q

Write-Host "[*] Step 3: Launching Interactive 3D Web Dashboard at http://localhost:8000..." -ForegroundColor Green
Start-Process "http://localhost:8000"
& $pyCmd "server.py"

