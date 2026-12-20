@echo off
REM ============================================================
REM  CTR motor control - one-click launcher
REM  Creates .venv on first run, installs requirements, starts the motor control window.
REM ============================================================
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1

call tools\setup_venv.bat || exit /b 1

REM Launch with pythonw.exe (no console window) and close this window
start "" ".venv\Scripts\pythonw.exe" motor_ui.py
endlocal
