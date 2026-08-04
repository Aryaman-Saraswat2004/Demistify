#!/bin/bash
# ─────────────────────────────────────────────────────────────
#  Demistify - One-command interview launcher
#  Usage: bash start_tunnel.sh
# ─────────────────────────────────────────────────────────────

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PYTHON="$SCRIPT_DIR/venv/bin/python"
BACKEND_PORT=8000
VERCEL_PROJECT_NAME="frontendapp"   # your Vercel project name

# ── 1. Kill any stale processes on port 8000 ──────────────────
echo "🔧 Cleaning up port $BACKEND_PORT..."
lsof -ti:$BACKEND_PORT | xargs kill -9 2>/dev/null || true

# ── 2. Start FastAPI backend ───────────────────────────────────
echo "🚀 Starting FastAPI backend on port $BACKEND_PORT..."
cd "$SCRIPT_DIR"
"$VENV_PYTHON" -m uvicorn main:app --host 0.0.0.0 --port $BACKEND_PORT --reload &
BACKEND_PID=$!
echo "   Backend PID: $BACKEND_PID"

# Wait for backend to be ready
echo "⏳ Waiting for backend to be ready..."
for i in $(seq 1 30); do
  if curl -s http://localhost:$BACKEND_PORT/docs > /dev/null 2>&1; then
    echo "   ✅ Backend is up!"
    break
  fi
  sleep 1
done

# ── 3. Start ngrok tunnel ──────────────────────────────────────
echo "🌐 Starting ngrok tunnel..."
ngrok http $BACKEND_PORT --log=stdout --log-format=json > /tmp/ngrok_demistify.log 2>&1 &
NGROK_PID=$!

# Wait for ngrok to establish tunnel
echo "⏳ Waiting for ngrok tunnel..."
NGROK_URL=""
for i in $(seq 1 20); do
  NGROK_URL=$(curl -s http://localhost:4040/api/tunnels 2>/dev/null \
    | python3 -c "import sys,json; data=json.load(sys.stdin); print(data['tunnels'][0]['public_url'])" 2>/dev/null || echo "")
  if [ -n "$NGROK_URL" ]; then
    break
  fi
  sleep 1
done

if [ -z "$NGROK_URL" ]; then
  echo "❌ Could not get ngrok URL. Is ngrok authenticated? Run: ngrok config add-authtoken <token>"
  exit 1
fi

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  🎉 TUNNEL ACTIVE"
echo "  Backend URL: $NGROK_URL"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# ── 4. Update Vercel env var ───────────────────────────────────
echo ""
echo "📡 Updating Vercel NEXT_PUBLIC_BACKEND_URL..."

# Check if vercel CLI is available
if command -v vercel &> /dev/null || npx vercel --version &> /dev/null 2>&1; then
  # Remove old value and set new one
  echo "$NGROK_URL" | npx vercel env rm NEXT_PUBLIC_BACKEND_URL production --yes 2>/dev/null || true
  echo "$NGROK_URL" | npx vercel env add NEXT_PUBLIC_BACKEND_URL production <<< "$NGROK_URL" 2>/dev/null || true
  echo "   ✅ Vercel env updated to: $NGROK_URL"
  echo ""
  echo "⚠️  NOTE: Vercel needs a redeploy to pick up the new env var."
  echo "   Run: npx vercel --prod --cwd frontend_app"
  echo "   Or manually set it at: https://vercel.com/dashboard"
else
  echo "   ⚠️  Vercel CLI not found. Manually set this in Vercel dashboard:"
  echo "   NEXT_PUBLIC_BACKEND_URL = $NGROK_URL"
fi

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  ✅ Everything is running!"
echo "  Backend:  http://localhost:$BACKEND_PORT"
echo "  Tunnel:   $NGROK_URL"
echo "  API Docs: $NGROK_URL/docs"
echo ""
echo "  Press Ctrl+C to stop everything."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# Cleanup on exit
cleanup() {
  echo ""
  echo "🛑 Shutting down..."
  kill $BACKEND_PID 2>/dev/null || true
  kill $NGROK_PID 2>/dev/null || true
  echo "Done."
}
trap cleanup EXIT INT TERM

# Keep running
wait
