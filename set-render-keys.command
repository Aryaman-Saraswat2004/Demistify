#!/bin/bash
# Double-click this. It finishes the last 2 env vars on Render.
#
# What it does, exactly:
#   1. reads the Render CLI token that `render login` already saved on this Mac
#      (~/.render/cli.yaml)
#   2. reads OPENROUTER_API_KEY and SUPABASE_SERVICE_ROLE_KEY out of your .env
#   3. PUTs each one to the Render API for the demistify-api service
#   4. triggers a redeploy
#
# Nothing is printed except key names and HTTP status codes, and nothing is
# sent anywhere except api.render.com. Safe to re-run.

cd "$(dirname "$0")"
SVC="srv-d9pnt7ajnfac73a2chm0"
CFG="$HOME/.render/cli.yaml"
ENVF="$(pwd)/.env"

echo
echo "  Finishing Render configuration..."
echo

if [ ! -f "$CFG" ]; then
  echo "  !! Render CLI not logged in. Run:  render login"
  read -p "  Press Return to close. "; exit 1
fi

TOKEN=$(grep -iE '^[[:space:]]*(key|token)[[:space:]]*:' "$CFG" | head -1 | sed 's/.*: *//' | tr -d '"'\''' | tr -d ' \r\n')
if [ -z "$TOKEN" ]; then
  echo "  !! Could not read a token from $CFG"
  read -p "  Press Return to close. "; exit 1
fi

set_var () {
  KEY="$1"
  VAL=$(grep "^${KEY}=" "$ENVF" 2>/dev/null | head -1 | cut -d= -f2- | sed 's/^"//;s/"$//' | tr -d '\r\n')
  if [ -z "$VAL" ]; then
    echo "  $KEY -> MISSING from .env, skipped"
    return
  fi
  BODY=$(mktemp)
  # json-encode the value without ever echoing it
  VAL="$VAL" python3 - > "$BODY" <<'PY'
import json, os
print(json.dumps({"value": os.environ["VAL"]}))
PY
  CODE=$(curl -s -o /tmp/render_resp.json -w "%{http_code}" -X PUT \
    -H "Authorization: Bearer $TOKEN" \
    -H "Content-Type: application/json" \
    -H "Accept: application/json" \
    --data @"$BODY" \
    "https://api.render.com/v1/services/$SVC/env-vars/$KEY")
  rm -f "$BODY"
  if [ "$CODE" = "200" ] || [ "$CODE" = "201" ]; then
    echo "  $KEY -> set  (HTTP $CODE)"
  else
    echo "  $KEY -> FAILED (HTTP $CODE)"
    head -c 300 /tmp/render_resp.json; echo
  fi
}

set_var OPENROUTER_API_KEY
set_var SUPABASE_SERVICE_ROLE_KEY

echo
echo "  Triggering redeploy..."
CODE=$(curl -s -o /tmp/render_deploy.json -w "%{http_code}" -X POST \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{"clearCache":"do_not_clear"}' \
  "https://api.render.com/v1/services/$SVC/deploys")
echo "  redeploy -> HTTP $CODE   (takes ~2 min)"

rm -f /tmp/render_resp.json /tmp/render_deploy.json

echo
echo "  Done. Tell Claude 'done' and it'll verify everything live."
echo
read -p "  Press Return to close. "
