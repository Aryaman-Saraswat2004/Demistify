#!/bin/bash
# Double-click this. It rebuilds the demo dataset and puts it back.
#
# Why this exists: the deployed instance has 512 MB of RAM and 0.1 vCPU.
# Embedding is the memory-hungry step, and doing it there OOM-killed the
# service repeatedly (Render "exited with status 137"). Your Mac has plenty of
# both, so the index gets built here and only the finished artifact is shipped
# to Supabase. The deployed backend then just downloads and reads it -- which
# it does comfortably.
#
# It also repairs your local venv, which still has the old torch stack.
# Safe to re-run.

set -e
cd "$(dirname "$0")"

USER_ID="user_3HRtCpk2gYe4sNFWgQTB83hdZ8W"

echo
echo "  ════════════════════════════════════════════════════════"
echo "   Rebuilding the Demistify demo index"
echo "  ════════════════════════════════════════════════════════"
echo

# Pick an interpreter the pinned dependencies actually support.
#
# Two ways this goes wrong on a Mac, and both happened here:
#   - the existing venv was on 3.9 (Apple's system Python). Everything in
#     requirements.txt needs >=3.10, so pip reported the confusing
#     "Could not find a version that satisfies fastapi==0.141.1".
#   - `python3` is 3.14, which is *too new*: onnxruntime publishes no wheel
#     for it below 1.24, and this project pins 1.23.2 to match production.
#
# So: prefer 3.11 (what the deployed instance runs), then 3.12/3.13, and only
# fall back to bare python3 if none of those exist.
PY_BIN=""
for c in /opt/homebrew/bin/python3.11 python3.11 python3.12 python3.13 python3; do
  if command -v "$c" >/dev/null 2>&1; then
    V=$("$c" -c 'import sys; print("%d%02d" % sys.version_info[:2])' 2>/dev/null || echo 0)
    if [ "$V" -ge 310 ] && [ "$V" -le 313 ]; then PY_BIN="$c"; break; fi
  fi
done

if [ -z "$PY_BIN" ]; then
  echo "  !! No Python between 3.10 and 3.13 found."
  echo "     Install one with:  brew install python@3.11"
  read -p "  Press Return to close. "; exit 1
fi
echo "  Using $($PY_BIN --version) from $PY_BIN"

# Rebuild the venv if it's missing or on the wrong interpreter.
NEED_VENV=1
if [ -x venv/bin/python ]; then
  CUR=$(venv/bin/python -c 'import sys; print("%d%02d" % sys.version_info[:2])' 2>/dev/null || echo 0)
  [ "$CUR" -ge 310 ] && [ "$CUR" -le 313 ] && NEED_VENV=0
fi
if [ "$NEED_VENV" = "1" ]; then
  echo "  Recreating venv/ on a supported Python..."
  rm -rf venv
  "$PY_BIN" -m venv venv
fi

echo "  [1/3] Installing dependencies (first run takes a few minutes)..."
source venv/bin/activate
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet
echo "        done"
echo

echo "  [2/3] Building the index locally..."
python - <<'PY'
import os, sys, shutil
sys.path.insert(0, os.getcwd())

USER_ID = "user_3HRtCpk2gYe4sNFWgQTB83hdZ8W"

from core.chunker import process_code_zip, process_plaintext
from core.embedding import embed_chunks, build_or_update_index, save_index_to_supabase
from core.supabase import SUPABASE_ENABLED

# Start clean so re-runs don't stack duplicate chunks onto the same index.
local_dir = os.path.join("vectorstore", USER_ID)
if os.path.isdir(local_dir):
    shutil.rmtree(local_dir)

# --- the code half: Demistify's own source, zipped in memory
import io, zipfile
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for root in ("core", "routers"):
        for dirpath, _, files in os.walk(root):
            if "__pycache__" in dirpath:
                continue
            for fn in files:
                if fn.endswith(".py"):
                    p = os.path.join(dirpath, fn)
                    z.write(p, p)
    z.write("main.py", "main.py")
code_chunks = process_code_zip(buf.getvalue(), source="demistify-source.zip")
print(f"        code: {len(code_chunks)} chunks")

# --- the documentation half. Without a non-code document the intent toggle is
#     inert: code_to_doc boosts pdf/text/readme 2x and has nothing to boost.
doc_chunks = process_plaintext(open("README.md").read(), source="architecture-notes.md")
print(f"        docs: {len(doc_chunks)} chunks")

chunks = code_chunks + doc_chunks
print(f"        embedding {len(chunks)} chunks...")
emb = embed_chunks(chunks)
count, index_path, meta_path = build_or_update_index(emb, chunks, USER_ID)
print(f"        built: {count} vectors -> {index_path}")

if not SUPABASE_ENABLED:
    print("        !! SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY missing from .env")
    print("        !! index built locally but NOT pushed to the deployed app")
    sys.exit(1)

save_index_to_supabase(USER_ID, index_path, meta_path)
print("        pushed to Supabase")
PY
echo

echo "  [3/3] Verifying against the live backend..."
sleep 2
curl -s -m 30 "https://demistify-api.onrender.com/file-summary?user_id=$USER_ID"
echo
echo
echo "  If that shows files > 0, the live demo is ready:"
echo "    https://demistify.vercel.app"
echo
echo "  Your local demo also works again now:"
echo "    source venv/bin/activate && uvicorn main:app --reload --port 8000"
echo "    cd frontend_app && npm run dev"
echo
read -p "  Press Return to close. "
