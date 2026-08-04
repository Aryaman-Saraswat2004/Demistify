#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
#  Demistify — PLAN.md Phase 1 (Repo hygiene), executed in one pass.
#
#  Written by a Claude session that could inspect the repo but could NOT delete
#  files: the sandbox mount denied unlink(2) everywhere, so the history rewrite
#  had to be handed back. Everything below was derived from the actual repo
#  state, not from PLAN.md's assumptions — see NOTES at the bottom for the
#  three places they differ.
#
#  Usage:
#      bash phase1_hygiene.sh            # local rewrite only, no network
#      bash phase1_hygiene.sh --push     # local rewrite, then force-push
#
#  Safe to abort at any point before the push; every destructive step is
#  preceded by a backup.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"

DO_PUSH=0
[[ "${1:-}" == "--push" ]] && DO_PUSH=1

say()  { printf '\n\033[1;36m▸ %s\033[0m\n' "$*"; }
ok()   { printf '  \033[32m✓\033[0m %s\n' "$*"; }
warn() { printf '  \033[33m!\033[0m %s\n' "$*"; }
die()  { printf '\n\033[31m✗ %s\033[0m\n' "$*" >&2; exit 1; }

# ── 0. Preconditions ─────────────────────────────────────────────────────────
say "Preconditions"
[[ -d .git ]] || die "Not a git repo: $REPO"

ORIGINAL_MAIN=$(git rev-parse main)
ok "main = $ORIGINAL_MAIN"

if ! git diff --quiet origin/main main 2>/dev/null; then
  warn "main and origin/main differ — check before pushing"
fi

# ── 1. Clear stale lock files ────────────────────────────────────────────────
# Two predate this work (an earlier crash); the rest are from the sandbox
# session that could create but not unlink them.
say "Clearing stale git locks"
find .git -name '*.lock' -print -delete 2>/dev/null | sed 's/^/  removed /' || true
rm -f .git/gc.pid 2>/dev/null || true
ok "locks cleared"

# ── 2. Backups ───────────────────────────────────────────────────────────────
say "Backups"
STAMP=$(date +%Y%m%d-%H%M%S)
BACKUP_DIR="${TMPDIR:-/tmp}/demistify-phase1-$STAMP"
mkdir -p "$BACKUP_DIR"

tar --exclude='lfs' -czf "$BACKUP_DIR/git-dir.tar.gz" .git
ok "full .git      → $BACKUP_DIR/git-dir.tar.gz"

# Preserve the real (non-pointer) artefacts before they leave git's control.
for f in intent_encoder.pkl intent_classifier.pkl; do
  [[ -f "$f" ]] && cp "$f" "$BACKUP_DIR/" && ok "preserved      → $BACKUP_DIR/$f"
done
[[ -d vectorstore ]] && cp -R vectorstore "$BACKUP_DIR/" && ok "preserved      → $BACKUP_DIR/vectorstore/"

git tag -f "pre-phase1-$STAMP" "$ORIGINAL_MAIN" >/dev/null
ok "rescue tag     → pre-phase1-$STAMP"

cat > "$BACKUP_DIR/RESTORE.txt" <<EOF
Restore this repo to its pre-Phase-1 state:

  # local only
  cd "$REPO"
  rm -rf .git && tar -xzf "$BACKUP_DIR/git-dir.tar.gz"
  cp "$BACKUP_DIR"/*.pkl . && cp -R "$BACKUP_DIR/vectorstore" .

  # if you already force-pushed
  git push --force origin $ORIGINAL_MAIN:main

original main = $ORIGINAL_MAIN
EOF
ok "restore recipe → $BACKUP_DIR/RESTORE.txt"

# ── 3. Drop the leftover filter-branch backup ref ────────────────────────────
# This is the item PLAN.md misses. refs/original/refs/heads/main keeps a full
# duplicate 10-commit history alive, including the pre-rewrite pickle pointers
# and vectorstore/. Without deleting it the purge is cosmetic.
say "Dropping leftover filter-branch ref"
if git show-ref --quiet refs/original/refs/heads/main; then
  git update-ref -d refs/original/refs/heads/main
  ok "refs/original/refs/heads/main deleted"
else
  ok "already absent"
fi

# ── 4. Clean the worktree so filter-repo will run ────────────────────────────
say "Cleaning worktree"
git checkout -- intent_encoder.pkl intent_classifier.pkl vectorstore/ 2>/dev/null || true
git status --short || true

# ── 5. git-filter-repo ───────────────────────────────────────────────────────
say "Rewriting history"
if ! command -v git-filter-repo >/dev/null 2>&1; then
  warn "git-filter-repo not found — installing"
  pip3 install --user git-filter-repo -q || die "install failed; try: brew install git-filter-repo"
  export PATH="$(python3 -m site --user-base)/bin:$PATH"
fi
command -v git-filter-repo >/dev/null 2>&1 || die "git-filter-repo still not on PATH"

REMOTE_URL=$(git remote get-url origin 2>/dev/null || echo "")

git filter-repo --force \
  --invert-paths \
  --path intent_encoder.pkl \
  --path intent_classifier.pkl \
  --path fix_dates.py \
  --path-glob 'vectorstore/*'

ok "history rewritten"

# filter-repo strips the remote by design; put it back.
if [[ -n "$REMOTE_URL" ]] && ! git remote get-url origin >/dev/null 2>&1; then
  git remote add origin "$REMOTE_URL"
  ok "origin restored → $REMOTE_URL"
fi

git reflog expire --expire=now --all
git gc --prune=now --aggressive --quiet
ok "objects repacked"

# ── 6. Ignore rules ──────────────────────────────────────────────────────────
say "Ignore rules"
cat > .gitignore <<'EOF'
# Python
venv/
__pycache__/
*.pyc
*.pyo

# Node
node_modules/

# Secrets
.env
.env.local

# OS
.DS_Store

# Model artefacts — regenerated by core/train_classifier.py, never committed
*.pkl

# Per-user FAISS indexes — user data, rebuilt on upload
vectorstore/
EOF
ok ".gitignore rewritten"

# vectorstore/, .env, .DS_Store and the scripts are already covered in
# .dockerignore; add the pickle glob for parity.
grep -q '^\*\.pkl$' .dockerignore 2>/dev/null || {
  printf '\n# Model artefacts\n*.pkl\n' >> .dockerignore
  ok ".dockerignore: added *.pkl"
}

# The LFS filter is pointless once no .pkl is tracked, and leaving it means the
# next stray .pkl silently becomes another 100 MB LFS object.
if [[ -f .gitattributes ]] && grep -q 'filter=lfs' .gitattributes; then
  rm -f .gitattributes
  ok ".gitattributes removed (LFS filter no longer needed)"
fi

# ── 7. Dead files ────────────────────────────────────────────────────────────
say "Dead files"
for f in start.py start_tunnel.sh fix_dates.py frontend_app/src/app/data/mockData.ts; do
  if [[ -e "$f" ]]; then
    git rm -q --ignore-unmatch "$f" 2>/dev/null || rm -f "$f"
    ok "deleted $f"
  fi
done

# ── 8. Dead code ─────────────────────────────────────────────────────────────
say "Dead code"
python3 - <<'PY'
import re, pathlib, sys

def edit(path, fn):
    p = pathlib.Path(path)
    if not p.exists():
        print(f"  ! {path} missing, skipped"); return
    src = p.read_text()
    out = fn(src)
    if out is None or out == src:
        print(f"  · {path} unchanged"); return
    p.write_text(out)
    print(f"  ✓ {path}")

# 8a. routers/query.py — drop the unused /query endpoint.
#     /graph-data is the only path the frontend calls. handle_query is
#     unreferenced: it takes no user_id, so it reads whatever index happens to
#     be on disk — a real footgun if anyone ever wires it up.
def strip_query_endpoint(s):
    return re.sub(
        r'@router\.post\("/query"\)\n'
        r'async def handle_query.*?\n(?=class QueryInput)',
        '', s, flags=re.S)
edit("routers/query.py", strip_query_endpoint)

# 8b. core/clustering.py — split_camel_pascal is superseded by
#     split_identifier (same regex plus underscore handling), and the second
#     `import re` shadows the first.
def clean_clustering(s):
    s = re.sub(
        r'def split_camel_pascal\(name\):\n'
        r'    """Split CamelCase or PascalCase into separate words\."""\n'
        r'    return re\.sub\(r\'\(\?<!\^\)\(\?=\[A-Z\]\)\', \' \', name\)\n\n', '', s)
    # collapse the duplicate top-level `import re`
    first = s.find("import re")
    if first != -1:
        head, tail = s[:first + len("import re")], s[first + len("import re"):]
        tail = re.sub(r'\n+import re\n', '\n', tail, count=1)
        s = head + tail
    return s
edit("core/clustering.py", clean_clustering)

# 8c. core/chunker.py — process_code_zip_file is dead; upload.py routes ZIPs
#     through process_zip_file.
def strip_zip_fn(s):
    return re.sub(
        r'\ndef process_code_zip_file\(zip_path: str, source: str\):.*?'
        r'(?=\ndef |\Z)', '\n', s, flags=re.S)
edit("core/chunker.py", strip_zip_fn)

# 8d. dashboard/page.tsx — mockQueryResponse was being written into state on
#     every real query. queryResponse is only ever read as `!!queryResponse`,
#     so the mock is replaceable by the real graphData object.
def strip_mock(s):
    s = s.replace("import { mockQueryResponse} from '../data/mockData';\n", "")
    s = re.sub(r'[ \t]*setQueryResponse\(mockQueryResponse\);[ \t]*\n', '', s)
    s = re.sub(r'[ \t]*const \[queryResponse, setQueryResponse\] = '
               r'useState<QueryResponse \| null>\(null\);[ \t]*\n', '', s)
    s = s.replace("hasQueryResponse={!!queryResponse}",
                  "hasQueryResponse={!!graphData}")
    # QueryResponse may now be an unused type import
    if "QueryResponse" not in re.sub(r'^import .*$', '', s, flags=re.M):
        s = s.replace("QueryResponse, GraphData", "GraphData")
    return s
edit("frontend_app/src/app/dashboard/page.tsx", strip_mock)
PY

# ── 9. Commit ────────────────────────────────────────────────────────────────
say "Commit"
git add -A
if git diff --cached --quiet; then
  ok "nothing to commit"
else
  git commit -q -m "chore: repo hygiene — drop dead files, dead code, and committed artefacts

- remove start.py, start_tunnel.sh, fix_dates.py, mockData.ts
- remove unused /query endpoint, process_code_zip_file, split_camel_pascal,
  duplicate 'import re'
- stop feeding mockQueryResponse into the live query path
- ignore *.pkl and vectorstore/; drop the now-unnecessary LFS filter"
  ok "committed"
fi

# ── 10. Verify ───────────────────────────────────────────────────────────────
say "Verification"
FAIL=0
for p in intent_encoder.pkl intent_classifier.pkl fix_dates.py; do
  if git log --all --oneline -- "$p" | grep -q .; then
    warn "STILL IN HISTORY: $p"; FAIL=1
  else
    ok "purged from history: $p"
  fi
done
if git rev-list --objects --all | grep -q '^.\{40\} vectorstore/'; then
  warn "STILL IN HISTORY: vectorstore/"; FAIL=1
else
  ok "purged from history: vectorstore/"
fi
git show-ref --quiet refs/original/refs/heads/main \
  && { warn "refs/original still present"; FAIL=1; } \
  || ok "refs/original gone"

echo
echo "  pack size : $(du -sh .git/objects | cut -f1)"
echo "  commits   : $(git rev-list --count HEAD)"
echo "  backup    : $BACKUP_DIR"

python3 -c "import ast,sys
[ast.parse(open(f).read(), f) for f in ['routers/query.py','core/clustering.py','core/chunker.py']]
print('  ✓ python files parse')" || { warn "python syntax error"; FAIL=1; }

[[ $FAIL -eq 0 ]] || die "verification failed — restore with $BACKUP_DIR/RESTORE.txt"

# ── 11. Push ─────────────────────────────────────────────────────────────────
if [[ $DO_PUSH -eq 1 ]]; then
  say "Force-pushing"
  git push --force-with-lease origin main
  ok "pushed"
  echo
  echo "  Note: GitHub keeps the orphaned LFS objects (~128 MB) in the repo's"
  echo "  LFS store. They are unreachable from any commit and invisible to"
  echo "  anyone browsing. To actually reclaim the quota you must ask GitHub"
  echo "  Support to purge them, or delete and recreate the repo."
else
  say "Local rewrite complete — not pushed"
  echo "  Review, then:  bash phase1_hygiene.sh --push"
  echo "  or:            git push --force-with-lease origin main"
fi

# ─────────────────────────────────────────────────────────────────────────────
# NOTES — where the real repo differed from PLAN.md
#
# 1. The 134 MB is NOT in git history. Every .pkl was committed as a Git LFS
#    pointer (134 bytes). Packed git objects total 1.9 MB. This rewrite removes
#    pointers; it does not shrink the repo meaningfully and does not free
#    GitHub LFS quota. The real wins here are the leaked Clerk user ID and the
#    duplicate history, not size.
#
# 2. refs/original/refs/heads/main existed — a leftover from an earlier
#    filter-branch run. It kept a second, complete copy of the first 10 commits
#    reachable. PLAN.md does not mention it; skipping it makes the purge
#    cosmetic. Step 3 handles it.
#
# 3. No secrets were ever committed. A scan of all 79 blobs across all
#    reachable commits found only environment-variable *names*
#    (.env.example, render.yaml, core/supabase.py). .env was never tracked.
#
# NOT DONE, deliberately: the commit-date rewrite.
#    fix_dates.py shifted every commit +1 year (2025 → 2026). But the
#    pre-rewrite dates in refs/original were themselves synthetic — all ten at
#    exactly 10:00:00 +0000, spaced three days apart. There is no set of "real"
#    dates to restore, and the 10:00:00 pattern is the actual tell regardless
#    of year. Rewriting them again would swap one fabrication for another.
#    The file is deleted from the working tree and purged from history as a
#    dead script; the timestamps are left alone. Your call to revisit.
# ─────────────────────────────────────────────────────────────────────────────
