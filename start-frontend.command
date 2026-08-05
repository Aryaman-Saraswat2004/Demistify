#!/bin/bash
cd "$(dirname "$0")/frontend_app"
echo "== Demistify frontend =="
echo "Installing/checking dependencies (first run may take a minute)..."
npm install
echo
echo "Starting frontend on http://localhost:3000 ..."
echo
npm run dev
