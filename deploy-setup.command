#!/bin/bash
# Double-click this once, in Finder.
#
# Two things need to happen on your Mac, and neither can be done from the
# sandbox: your virtualenv still has the old torch stack installed, and only
# you have GitHub credentials.
#
#   1. refresh the venv to the new (much smaller) dependency set
#   2. pre-download the ONNX model so the local demo starts instantly
#   3. push main to GitHub, which is what Render and Vercel deploy from
#
# Safe to re-run.

set -e
cd "$(dirname "$0")"

echo "==> Working in: $(pwd)"
echo

if [ ! -d venv ]; then
  echo "No venv/ found. Creating one..."
  python3 -m venv venv
fi

echo "==> Installing the slim dependency set (this replaces torch/sentence-transformers)"
source venv/bin/activate
pip install --upgrade pip --quiet
pip install -r requirements.txt

echo
echo "==> Removing the old heavy packages, if present"
# Not strictly required -- nothing imports them any more -- but leaving ~2.5 GB
# of unused torch in the venv makes `pip list` a lie about what this app needs.
pip uninstall -y torch sentence-transformers keybert umap-learn hdbscan transformers 2>/dev/null || true

echo
echo "==> Pre-downloading the embedding model (~67 MB, one time)"
python -c "from core.models import get_embedder; get_embedder().encode(['warm cache']); print('   model cached')"

echo
echo "==> Pushing to GitHub"
echo "    (if it asks for a password, use a Personal Access Token, not your"
echo "     GitHub password -- github.com/settings/tokens)"
git push origin main

echo
echo "======================================================================"
echo " Done."
echo
echo " Local demo still works the same way:"
echo "   source venv/bin/activate && uvicorn main:app --reload --port 8000"
echo "   cd frontend_app && npm run dev"
echo
echo " Tell Claude it's pushed and it'll take the deploy from here."
echo "======================================================================"
echo
read -p "Press Return to close this window."
