#!/bin/bash
cd "$(dirname "$0")"
echo "== Demistify backend =="
if [ ! -d venv ]; then
  echo "Creating venv..."
  python3 -m venv venv
fi
source venv/bin/activate
echo "Installing/checking dependencies (first run may take a few minutes)..."
pip install -q -r requirements.txt
echo
echo "Starting backend on http://localhost:8000 ..."
echo "Wait for the line: 'Demistify backend ready.' before using the app."
echo
uvicorn main:app --reload --port 8000
