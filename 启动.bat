@echo off
setlocal
set "ROOT=%~dp0"
set "PY=%ROOT%python312\python.exe"

if not exist "%PY%" (
    echo Portable Python not found: %PY%
    echo See README.md for the environment restore command.
    pause
    exit /b 1
)

"%PY%" -c "import sys; sys.exit(0 if sys.version_info[:2]==(3,12) else 1)" >nul 2>&1
if errorlevel 1 (
    echo python312 is not a working Python 3.12 runtime.
    echo See README.md for the environment repair command.
    pause
    exit /b 1
)

cd /d "%ROOT%"
"%PY%" "%ROOT%main.py"
if errorlevel 1 (
    echo.
    echo The application exited with code %ERRORLEVEL%.
    pause
)
exit /b 0
