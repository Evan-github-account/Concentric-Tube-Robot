@echo off
REM ============================================================
REM  One-click packing: zips the project to ..\CTR_YYYYMMDD_HHMM.zip
REM  (without .venv, caches and logs). See tools\pack.py.
REM ============================================================
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1

set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY (
    py -3 --version >nul 2>&1 && set "PY=py -3"
)
if not defined PY (
    python --version >nul 2>&1 && set "PY=python"
)
if not defined PY (
    echo [error] Python not found. Run run.bat once, or install Python 3.10+.
    pause
    exit /b 1
)

%PY% tools\pack.py
set ERR=%errorlevel%
echo.
pause
exit /b %ERR%
