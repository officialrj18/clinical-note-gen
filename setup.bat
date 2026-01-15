@echo off
echo ===================================================
echo   AI-Powered Clinical Note Generator - Launcher
echo ===================================================

REM Check if .venv exists
if exist ".venv" (
    echo [INFO] Virtual environment found.
) else (
    echo [INFO] Creating Python 3.10 virtual environment...
    uv venv .venv --python 3.10
    if %ERRORLEVEL% NEQ 0 (
        echo [ERROR] Failed to create venv. Is 'uv' installed?
        pause
        exit /b 1
    )
    
    echo [INFO] Installing dependencies...
    uv pip install -p .venv -r requirements.txt
    
    echo [INFO] Installing Medical AI Model (scispacy)...
    uv pip install -p .venv https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.3/en_ner_bc5cdr_md-0.5.3.tar.gz
)

echo [INFO] Starting Application...
.venv\Scripts\streamlit run app.py

pause
