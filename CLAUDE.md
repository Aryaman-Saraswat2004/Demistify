# CLAUDE.md — Demistify

Working instructions for any Claude session touching this repo.
**Read `PLAN.md` before doing anything.** It holds the active task list and scope.

---

## What this project is

Demistify turns a codebase + its documentation into an interactive concept map.
Upload a ZIP / PDF / Markdown / pasted text, ask a natural-language question, get a 2D
graph where each node is a semantic cluster of chunks. Click a node → an LLM explains it.

**The differentiator** (this is the interview story — protect it):
two independent edge types over the same nodes.

- `edges` — semantic similarity (cosine between cluster centroids)
- `directed_edges` — *reading order*, inferred from chunk position within a shared source file

The frontend toggles Semantic ↔ Topological, and `Sidebar.tsx` runs a Kahn topological
sort over the directed edges to produce a suggested learning path.

---

## Context: this is a job-interview deliverable

Built to be demoed live in a placement interview. That drives every priority call:

1. **The demo must never visibly fail or hang.** A slow app reads as a broken app.
2. **The owner must be able to explain every part of it.** No cleverness he can't defend.
3. **The repo must be safe to browse.** No landmines, no embarrassments.

Code elegance matters *less* than those three. When they conflict, demo integrity wins.

---

## Architecture

```
FastAPI backend (main.py)
├── routers/upload.py   /upload, /upload-text, /refresh-index
└── routers/query.py    /graph-data, /concept-summary, /file-summary, /keep-alive

core/
├── models.py        singleton loaders — BGE-small embedder + KeyBERT. ALWAYS go through these.
├── chunker.py       PDF / ZIP / Markdown / plaintext → chunk dicts
├── embedding.py     embed → FAISS index → (optional) Supabase Storage sync
├── classifier.py    LogisticRegression over embeddings → code_to_doc | doc_to_code
├── retriever.py     FAISS search + intent-weighted re-rank
├── clustering.py    PCA → HDBSCAN (Agglomerative fallback) + KeyBERT labels
├── graph_builder.py UMAP → 2D layout, similarity edges, directed edges
└── explainer.py     OpenRouter call for concept summaries

frontend_app/  Next.js 16 · React 19 · Tailwind 4 · Clerk auth
└── src/
    ├── app/page.tsx            landing
    ├── app/dashboard/page.tsx  main app (upload / query / visualize)
    └── components/             FileUpload · QueryInterface · ConceptMap · ConceptDetails · Sidebar
```

**Chunk shape** — every chunker must emit this, `index` is load-bearing for directed edges:

```python
{"content": str, "doc_type": "code"|"pdf"|"readme"|"text",
 "source": str, "index": int, "file_name": str (code only), "page": int (pdf only)}
```

---

## Hard rules

- **Never load a SentenceTransformer directly.** Always `core.models.get_embedder()`.
  There must be exactly one embedder instance in the process.
- **Never `pickle.load()` anything fetched from the network.** Metadata is JSON.
- **Never trust a client-supplied `user_id`.**
- **Never add a dependency without pinning it.** Unpinned deps already caused nine
  consecutive `fix:` commits in this repo's history.
- **Never re-embed text that is already vectorised in the FAISS index.**
  Use `index.reconstruct(i)`.
- **Never surface an error as `alert()`.** Inline UI state only.
- **Never render a blank graph.** Zero results is an empty state with a message.

## Performance rules

The query path is the demo. Guard it.

- Anything expensive that can happen at startup, happens at startup
  (model load, numba JIT warm-up).
- Local disk is the cache. Do not delete it after a request.
- No O(n²) work over chunks on the request path.

---

## Commands

```bash
# backend  (from repo root)
source venv/bin/activate
uvicorn main:app --reload --port 8000

# frontend
cd frontend_app && npm run dev        # :3000

# retrain intent classifier
python core/train_classifier.py

# tests
pytest -q
```

## Environment

`.env` (backend): `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `OPENROUTER_API_KEY`
`frontend_app/.env.local`: `NEXT_PUBLIC_BACKEND_URL`,
`NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY`, `CLERK_SECRET_KEY`

**Local mode:** if `SUPABASE_URL` is unset, all Supabase sync is skipped and indexes live
on local disk only. This is the intended demo configuration.

---

## Style

Python: type hints on public functions, `logging` not `print`, explicit error handling
on anything the request path touches.
TypeScript: `strict` is on — no `!` non-null assertions, no `any`.
Comments explain *why*, never *what*.
