<#
    Visual-Inertial ArUco SLAM Launcher (IE415 Autonomous Systems)
    Starts the FastAPI / WebSocket backend and opens the interactive 3D web visualizer in default browser.
#>

Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host " IE415: Visual-Inertial SLAM with Fiducial Landmark Anchors" -ForegroundColor Green
Write-Host "=====================================================================" -ForegroundColor Cyan

$CurrentDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $CurrentDir

Write-Host "[*] Checking Python environment..." -ForegroundColor Yellow
$PythonCmd = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $PythonCmd) {
    $PotentialPaths = @(
        "$env:LOCALAPPDATA\Python\bin\python.exe",
        "$env:LOCALAPPDATA\Python\pythoncore-3.14-64\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python310\python.exe",
        "C:\Python311\python.exe",
        "C:\Python310\python.exe"
    )
    foreach ($p in $PotentialPaths) {
        if (Test-Path $p) {
            $PythonCmd = $p
            break
        }
    }
}

if (-not $PythonCmd) {
    Write-Host "[!] Python not found in PATH! Please ensure Python 3.10+ is installed." -ForegroundColor Red
    pause
    exit 1
}

Write-Host "[+] Python detected: $PythonCmd" -ForegroundColor Green
Write-Host "[*] Starting Visual-Inertial SLAM Server at http://localhost:8000..." -ForegroundColor Cyan

# Launch server in background
$ServerJob = Start-Process -FilePath $PythonCmd -ArgumentList "server.py" -PassThru

# Wait briefly for server startup
Start-Sleep -Seconds 2

Write-Host "[*] Opening Interactive 3D SLAM Visualizer in your browser..." -ForegroundColor Green
Start-Process "http://localhost:8000"

Write-Host "[+] SLAM System is running! Press Ctrl+C in this window to stop." -ForegroundColor Cyan
try {
    Wait-Process -Id $ServerJob.Id
} finally {
    if ($ServerJob -and -not $ServerJob.HasExited) {
        Stop-Process -Id $ServerJob.Id -Force
    }
}
