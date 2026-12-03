@echo off
title DJI Air 3S AI Surveillance (V1)
set "PROJECT_DIR=%~dp0.."
start "" cmd /c "timeout /t 4 /nobreak >nul && start http://localhost:8000"
powershell -NoProfile -ExecutionPolicy Bypass -File "%PROJECT_DIR%\scripts\start_local.ps1"
pause
