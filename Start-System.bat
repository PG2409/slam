@echo off
title Visual-Inertial ArUco SLAM (IE415)
echo =====================================================================
echo  IE415: Visual-Inertial SLAM with Fiducial Landmark Anchors
echo =====================================================================
cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-System.ps1"
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [!] Server exited or encountered an error.
    pause
)
        