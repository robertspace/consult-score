@echo off
:: Run the consult-score API from this folder (Windows).
:: First run creates venv, installs dependencies and extracts model.zip.
setlocal
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    where python >nul 2>&1 || (echo ERROR: Python not found. Install Python 3.10+ from https://www.python.org/downloads/ & pause & exit /b 1)
    python -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" || (echo ERROR: Python 3.10+ required & pause & exit /b 1)
    echo [1/3] Creating virtual environment...
    python -m venv venv || (pause & exit /b 1)
    echo [2/3] Installing dependencies...
    venv\Scripts\python.exe -m pip install --upgrade pip -q
    venv\Scripts\python.exe -m pip install -r requirements.txt
)

if not exist "model\config.json" (
    if not exist "model.zip" (
        echo ERROR: model not found. Put model.zip in this folder ^(see README^) or train with train.py.
        pause
        exit /b 1
    )
    for %%F in ("model.zip") do if %%~zF LSS 1000000 (
        echo ERROR: model.zip is a Git LFS pointer. Run: git lfs install ^&^& git lfs pull
        pause
        exit /b 1
    )
    echo [3/3] Extracting model...
    powershell -NoProfile -Command "Expand-Archive -Force 'model.zip' 'model'"
)

echo Consult Score API: http://localhost:8104  (docs: /docs, Ctrl+C to stop)
venv\Scripts\python.exe server.py
pause
