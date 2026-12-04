@echo off
cd /d "%~dp0"
echo ==========================================================
echo  Multi-Sensor Visual-Inertial Telemetry Studio
echo ==========================================================
echo Starting visualizer server on http://127.0.0.1:8080 ...

start "" http://127.0.0.1:8080

set "PY_CMD="
if exist "%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe" set "PY_CMD=%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe"
if not defined PY_CMD if exist "%LOCALAPPDATA%\Python\bin\python.exe" set "PY_CMD=%LOCALAPPDATA%\Python\bin\python.exe"
if not defined PY_CMD set "PY_CMD=python"

"%PY_CMD%" ui\visualizer_server.py --host 127.0.0.1 --port 8080 --recordings "data\recordings"
pause

