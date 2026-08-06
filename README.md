# Demistify

Demistify turns a codebase and its documentation into an interactive 2D concept map.
Upload a ZIP / PDF / Markdown file (or paste text), ask a natural-language question, and
get a graph where each node is a semantic cluster of content — click a node for an
LLM-generated explanation.

Built as a live technical-interview deliverable. This README documents the architecture,
the design decisions behind it, and — deliberately — what's not done yet.

**Live:** frontend at [demistify.vercel.app](https://demistify.vercel.app),
API at [demistify-api.onrender.com](https://demistify-api.onrender.com)
(`/keep-alive` is the health check). Both on free tiers — 512 MB and 0.1 vCPU
for the API — and a query returns in **~0.32s end to end from a browser in
India**, of which ~0.30s is network latency to the Oregon region. Server-side
work is ~20ms. See [Making it fast on a free tier](#making-it-fast-on-a-free-tier).

---

## The idea

Most "chat with your codebase" tools give you a linear answer. Demistify gives you a map:
the query's relevant chunks (code, README, PDF pages — whatever was uploaded) are
retrieved, clustered into concepts, laid out in 2D, and connected by **two independent
edge types over the same nodes**:

- **`edges`** — semantic similarity, cosine distance between cluster centroids. "These
  concepts are about the same thing."
- **`directed_edges`** — reading order, inferred from each chunk's position within its
  source file. "This is probably explained before that."

The frontend toggles between the two (`ConceptMap.tsx`), and `Sidebar.tsx` runs a Kahn
topological sort over the directed edges to produce a suggested learning path through
whatever you just uploaded.

## Architecture

```
FastAPI backend (main.py)
├── routers/upload.py   POST /upload, /upload-text, /refresh-index
└── routers/query.py    POST /graph-data, /concept-summary · GET /file-summary, /keep-alive

core/
├── models.py        singleton loaders — BGE-small embedder + KeyBERT (always go through these)
├── chunker.py       PDF / ZIP / Markdown / plaintext → chunk dicts
├── embedding.py     embed → FAISS (IndexFlatIP, cosine) → optional Supabase Storage sync
├── classifier.py    LogisticRegression over embeddings → code_to_doc | doc_to_code intent
├── retriever.py     FAISS search + intent-weighted re-rank
├── clustering.py    PCA → HDBSCAN (Agglomerative fallback) + KeyBERT concept labels
├── graph_builder.py UMAP (PCA fallback below 40 points) → 2D layout, both edge sets
└── explainer.py     OpenRouter call for per-concept explanations, with a summary cache

frontend_app/  Next.js 16 · React 19 · Tailwind 4 · Clerk auth
└── src/
    ├── app/page.tsx            landing page, Clerk-gated CTA
    ├── app/dashboard/page.tsx  main app — upload, query, visualize
    └── components/             FileUpload · QueryInterface · ConceptMap · ConceptDetails · Sidebar
```

Every chunk, regardless of source, is normalized to one shape before it reaches the
embedder — `index` is load-bearing, it's what `graph_builder.compute_directed_edges`
uses to infer reading order within a file:

```python
{"content": str, "doc_type": "code"|"pdf"|"readme"|"text",
 "source": str, "index": int, "file_name": str (code only), "page": int (pdf only)}
```

### Query path

```
classify intent → FAISS retrieve (top_k=15) → cluster (HDBSCAN/Agglomerative)
→ project to 2D (UMAP/PCA) → semantic edges + directed edges → JSON
```

Everything expensive that *can* run once at process startup does: the embedder and a
dummy UMAP fit both run in FastAPI's `lifespan` hook (`main.py: _warm_up`), so the numba
JIT and model-load cost land on server boot, not the interviewer's first click. Verified
in this pass: cold warm-up is ~1.5s (embedder) + ~4-7s (UMAP JIT); a warm query against a
small (12-chunk) index completes in **~0.12s** end to end (load+retrieve+cluster+project+edges,
logged per-request by `routers/query.py`).

## Key design decisions

- **Two edge types over one node set, not two graphs.** The interesting thing here isn't
  the clustering (HDBSCAN over sentence embeddings is standard) — it's that similarity
  and reading order are computed independently and the frontend lets you flip between
  them on the same layout. That's the answer to "why is this different from a RAG chat
  UI." Note the two weight scales are genuinely different — cosine in [0,1] vs. an
  unbounded chunk-index delta — which is why they're separate TypeScript types and
  why the renderer normalizes each mode against its own range.
- **Semantic edges are thresholded relative to the graph, not absolutely.** An absolute
  cosine cutoff doesn't discriminate: every concept in a graph comes from one corpus, so
  centroids share vocabulary and all pairwise similarities land in a narrow high band
  (0.63–0.85 against this repo's own docs). A fixed 0.2 threshold excluded nothing and
  produced complete graphs — every node wired to every other, which tells you nothing.
  `compute_edges` now keeps pairs above *this graph's own* mean pairwise similarity,
  plus each concept's single strongest edge so nothing is orphaned.
- **FAISS `IndexFlatIP` over L2-normalized vectors, not `IndexFlatL2`.** BGE embeddings
  are trained for cosine similarity; L2 distance on raw vectors is measurably worse
  ranking. Query vectors get the BGE-required search prefix
  (`"Represent this sentence for searching relevant passages: "`) before encoding.
- **PCA for layout, not UMAP.** UMAP's quality edge over PCA is negligible at the scale a
  single query produces (top_k=15 chunks plus a handful of centroids), so the PCA branch
  was already what ran on essentially every request. Dropping UMAP entirely also dropped
  numba and llvmlite — a fixed 20–40s JIT compile and ~100 MB resident, spent on a path
  a demo query never reached. PCA is also deterministic, so the same query lays out the
  same way twice, which matters more in a live demo than manifold fidelity on 20 points.
- **ONNX Runtime instead of torch, for the same model.** Deploying forced this. `import
  torch` alone is 217 MB RSS before a weight loads, and the whole torch +
  sentence-transformers + umap + hdbscan stack measured 700–800 MB; the free instance has
  512 MB. BGE-small exported to ONNX (int8) loads in 124 MB — same architecture, same 384
  dims, same CLS pooling, verified cosine 1.0 against a reference implementation. Peak
  RSS for the whole app went 523 → 300 MB and startup 10s → 0.2s. Two non-obvious levers
  did most of it: ORT's CPU arena off, and `malloc_trim` after each batch, because glibc
  doesn't return freed pages on its own and RSS otherwise ratchets up across an upload.
- **Concept labels by class-based TF-IDF, not KeyBERT.** Each concept becomes one
  document and TF-IDF runs *across* concepts, so a label answers "what distinguishes this
  cluster from the others on screen" rather than "what is this cluster about" in
  isolation — the same idea BERTopic uses. It also removed the single most expensive step
  on the query path: KeyBERT embeds every candidate n-gram, which on a 0.1 vCPU instance
  cost seconds per concept.
- **No re-embedding on the request path.** Chunks retrieved from FAISS carry their vector
  back via `index.reconstruct(i)` — free, since FAISS already computed it during search —
  instead of calling the embedder a second time during clustering.
- **Local-disk mode when `SUPABASE_URL` is unset** — all Supabase sync is skipped and
  indexes live purely on local disk (`core/supabase.py: SUPABASE_ENABLED`). Note: this
  repo's actual `.env` *does* have real Supabase credentials configured, so uploads
  will sync to Supabase Storage on this machine. That's fine — queries always check
  local disk first (`load_index_from_supabase_if_needed`) and only fall back to a
  Supabase download if the local files are missing, so the pre-indexed demo account
  (see below) queries entirely off local disk regardless. If you want a fully offline
  demo with zero Supabase dependency, blank out `SUPABASE_URL` before the interview.

## Known limitations (honest, on purpose)

Naming these is deliberate — it's easier to defend a gap you point out yourself than one
an interviewer finds:

- **No server-side JWT verification.** The backend trusts a client-supplied `user_id`;
  Clerk auth gates the frontend routes, but the API itself doesn't verify the session
  token. Next step: verify the Clerk JWT in FastAPI middleware and derive `user_id` from
  it server-side instead of accepting it in the request body.
- **No automated test suite.** Zero tests currently. Given more time, `core/` (pure
  functions, easy to unit test — chunking, edge computation, clustering) would come first,
  then a couple of integration tests against `/graph-data` with a fixed fixture index.
- **`sentence-transformers` needed pinning.** An unpinned install resolves to `5.x`,
  whose `Pooling` module requires an `embedding_dimension` key that the actual
  `BAAI/bge-small-en-v1.5` repo's `1_Pooling/config.json` doesn't have — model load fails
  outright. Pinned to `sentence-transformers==3.0.1` in `requirements.txt` after
  reproducing this in a clean install; this class of unpinned-dependency breakage is
  exactly what caused nine consecutive `fix:` commits earlier in this repo's history.
- **Concept labels are approximate on small graphs.** KeyBERT's fallback labeling picks
  the most frequent non-stopword tokens when a proper keyphrase can't be extracted from a
  handful of short chunks — labels like `["Turns", "Map", "Interactive"]` are a real,
  visible artifact on small uploads, not a bug. Larger uploads produce noticeably better
  labels.
- **No rate limiting, upload size caps, or zip-slip guard.** Fine for a demo run against
  the owner's own account; not fine for a public deployment. Combined with the missing
  JWT verification above, a public URL means anyone who guesses a `user_id` can read
  that user's index — so the deployed instance should be treated as a demo, not a
  service, until auth is verified server-side.
- **No CI, no job-status polling for uploads** (`/upload` returns immediately and indexes
  in a background task — there's no endpoint to poll "is it done yet," the frontend just
  refetches file counts).
- **Not deployed anywhere.** This is intentionally a local-only demo (see `PLAN.md`).

## Running it locally

Two terminals, two commands.

**Backend** — from the repo root:
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```
Wait for `Demistify backend ready.` in the log — that's the model + UMAP warm-up
finishing. Querying before that line just means you pay the warm-up cost on your first
query instead of at boot; it still works.

**Frontend** — from `frontend_app/`:
```bash
npm install
npm run dev
```
Open `http://localhost:3000`, sign in, upload something (or use the pre-indexed account —
see below), and query it.

### Environment

`.env` (backend, all optional — local mode if `SUPABASE_URL` is unset):
```
SUPABASE_URL=
SUPABASE_SERVICE_ROLE_KEY=
OPENROUTER_API_KEY=        # required for the concept-explanation click-through
ALLOWED_ORIGINS=           # defaults to http://localhost:3000
```

`frontend_app/.env.local`:
```
NEXT_PUBLIC_BACKEND_URL=
NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY=
CLERK_SECRET_KEY=
```

### Pre-indexing for the demo

There's no `vectorstore/` checked into the repo (purged in the Phase 1 hygiene pass —
per-user FAISS indexes are gitignored, rebuilt on upload). To avoid a live upload during
the actual interview, sign in once beforehand and either paste a good sample doc/codebase
through `/upload-text` or `/upload`, or run this repo's own README/`core/` through it —
"here's a map of the tool you're looking at" is a reasonable live demo beat in itself.

## Deployment

Both halves are live on free tiers, no card on either:

| | | |
|---|---|---|
| Frontend | Vercel Hobby | `demistify.vercel.app` — root directory `frontend_app` |
| Backend | Render Free (512 MB, 0.1 vCPU) | `demistify-api.onrender.com` — Blueprint from `render.yaml` |
| Index storage | Supabase Storage | required in production; Render's disk is ephemeral |
| LLM | OpenRouter free models | node explanations only |

Both deploy from the **`deploy`** branch, not `main` — see the note at the end of
this section.

### Environment variables

Backend (Render): `ALLOWED_ORIGINS`, `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`,
`OPENROUTER_API_KEY`. The rest (`HF_HOME`, `MALLOC_ARENA_MAX`, `ONNX_THREADS`,
`PYTHON_VERSION`) are declared in `render.yaml` and need no manual setup.

Frontend (Vercel): `NEXT_PUBLIC_BACKEND_URL`, `NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY`,
`CLERK_SECRET_KEY`.

### Things that bite, in order of how long they cost to diagnose

1. **`ALLOWED_ORIGINS` must be the exact frontend origin** — scheme included, no
   trailing slash. Miss it and the browser silently discards every response on
   CORS: the app looks completely dead while the backend logs show healthy
   `200`s, because the request *did* succeed and only the browser rejected it.
   `main.py` logs a loud warning at startup when it's unset.
2. **Supabase is not optional in production.** Locally it is — unset `SUPABASE_URL`
   and everything runs off local disk. Deployed, Render's filesystem is ephemeral,
   so a restart or a spin-down wipes `vectorstore/` and any index that only ever
   lived on disk is gone. Supabase Storage is what makes an upload survive.
3. **The instance is 0.1 vCPU.** Queries are unaffected (~55 ms of real work), but
   *uploading* is CPU-bound embedding and runs roughly 10× slower than local —
   budget minutes for a large ZIP, and prefer indexing ahead of a demo rather than
   during one.
4. **Free instances spin down after 15 min idle** and take ~50s to wake — that
   wait is the container starting, not the app, which is ready in ~0.2s. Solved
   by a `pg_cron` job in the project's own Supabase database that pings
   `/keep-alive` every 10 minutes:

   ```sql
   select cron.schedule('demistify-keep-warm', '*/10 * * * *',
     $$select net.http_get('https://demistify-api.onrender.com/keep-alive')$$);
   ```

   Chosen over an external monitor because it needs no additional account, runs
   server-side (so it works whether or not any laptop is on), and doubles as the
   activity that stops a free Supabase project from auto-pausing after 7 days —
   which matters, since that project is where the indexes live. 730 hours/month
   of uptime fits inside the 750 free instance-hours. The landing page and
   dashboard also ping on mount as a backstop.

## Making it fast on a free tier

The first deploy was noticeably slower than localhost. Profiling — not guessing —
found three separate causes, in the order they were fixed:

| | before | after |
|---|---|---|
| cold start | 51s | eliminated (kept warm) |
| query, end to end from India | 0.77–1.5s | **0.32s** |
| server-side work per query | ~500ms | ~20ms |

**The index was being deserialized on every request.** `retrieve_relevant_chunks`
called `faiss.read_index()` and `pickle.load()` per query. Invisible on a laptop
(24ms), 97% of server time on 0.1 vCPU. Now cached in-process, keyed by path +
mtime so a re-upload invalidates it without the upload path needing to know the
cache exists. LRU-capped at 4 users, because 512 MB.

**Then the entire remaining cost was one embed.** The instrumentation was
unambiguous once the index cache landed:

```
retrieve breakdown: index=0.000s embed=0.458s search=0.000s
```

~450ms to encode a single short sentence, against ~8ms locally. Nothing is wrong
with the model — that is what one BERT forward pass costs against a tenth of a
core. It can't be made cheaper, so it isn't done twice: query embeddings are
cached by exact string, and startup pre-embeds the five one-click example
queries while nobody is waiting. The intent comparison — same question, both
intents — now reuses the embedding it obviously should have been reusing.

**What's left is physics.** ~0.30s of the remaining 0.32s is round-trip latency
to Oregon. Moving the service to Render's Singapore region would cut it to
roughly 0.1s; it's untouched only because region is immutable after creation and
recreating the service means re-entering secrets.

### Why the `deploy` branch

`main` on GitHub still holds the *pre-purge* history — Phase 1 rewrote history
locally but the force-push to the remote never actually landed, so the 134 MB LFS
blob and the committed `vectorstore/` are still reachable there. The deployed code
lives on `deploy` instead, which carries the cleaned history.

To finish the job, from the repo root:

```bash
git push --force-with-lease origin main    # main == deploy, purged history
```

Then point Render (Settings → Branch) and Vercel (Settings → Environments →
Production → Branch Tracking) back at `main` and delete the `deploy` branch. A
bundle of the current remote history is saved at
`~/Downloads/Demistify-github-main-backup-*.bundle` if anything needs recovering.

## Commands

```bash
# retrain the intent classifier (optional — falls back to keyword matching if absent)
python core/train_classifier.py

# tests
pytest -q   # currently: none. See "Known limitations."
```
