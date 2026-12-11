#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ffmpeg is required. Install it with: sudo apt install ffmpeg" >&2
  exit 1
fi
python train_classifier.py
printf '\nSetup complete. Run: . .venv/bin/activate && uvicorn main:app --host 0.0.0.0 --port 8000\n'
