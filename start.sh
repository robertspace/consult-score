#!/bin/sh
# Run the consult-score API from this folder (macOS/Linux).
# First run creates ./venv, installs dependencies and extracts model.zip.
set -e
cd "$(dirname "$0")"

if [ ! -x venv/bin/python ]; then
    command -v python3 >/dev/null 2>&1 || { echo "ERROR: python3 not found (need 3.10+)"; exit 1; }
    python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || { echo "ERROR: Python 3.10+ required"; exit 1; }
    echo "[1/3] Creating virtual environment..."
    python3 -m venv venv
    echo "[2/3] Installing dependencies (CPU torch)..."
    venv/bin/python -m pip install --upgrade pip -q
    venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu -q
    venv/bin/python -m pip install -r requirements.txt -q
fi

if [ ! -f model/config.json ]; then
    if [ ! -f model.zip ]; then
        echo "ERROR: model not found. Put model.zip in this folder (see README) or train with train.py."
        exit 1
    fi
    [ "$(wc -c < model.zip)" -gt 1000000 ] || { echo "ERROR: model.zip is a Git LFS pointer. Run: git lfs install && git lfs pull"; exit 1; }
    echo "[3/3] Extracting model..."
    python3 -c 'import zipfile; zipfile.ZipFile("model.zip").extractall("model")'
fi

echo "Consult Score API: http://localhost:8104  (docs: /docs, Ctrl+C to stop)"
exec venv/bin/python server.py
