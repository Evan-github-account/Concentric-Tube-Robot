@echo off
REM ============================================================
REM  Shared by run.bat and run_motor.bat: creates .venv on the first run and
REM  installs requirements.txt whenever it changed.  Exit code 1 on failure.
REM ============================================================
setlocal
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
    echo [setup] Creating virtual environment .venv ...
    py -3 -m venv .venv 2>nul || python -m venv .venv
    if errorlevel 1 (
        echo [error] Could not create venv. Please install Python 3.10+ and add it to PATH.
        pause
        exit /b 1
    )
)

set "VPY=.venv\Scripts\python.exe"

REM Install / update dependencies only when requirements.txt changed
fc /b requirements.txt ".venv\requirements.installed" >nul 2>&1
if errorlevel 1 (
    echo [setup] Installing dependencies ...
    "%VPY%" -m pip install --upgrade pip
    "%VPY%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [error] Dependency installation failed.
        pause
        exit /b 1
    )
    copy /y requirements.txt ".venv\requirements.installed" >nul
)
exit /b 0
