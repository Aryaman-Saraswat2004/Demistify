# PLAN.md — Demistify interview-readiness sprint

**Goal:** get this project to the level where it can be demoed live in a placement
interview without failing, hanging, or embarrassing its author.
**Scope:** Tier 1 + Tier 2 only. **No deployment. No demo video.** Local demo.
**Budget:** ~6 hours of execution.

A fresh session should read this file plus `CLAUDE.md` and be able to continue
without re-deriving anything.

---

## Ground truth

- Repo: `github.com/Aryaman-Saraswat2004/Demistify` — **private**, `main` fully pushed
- Not deployed anywhere. Demo runs on localhost.
- The Clerk user ID committed in `vectorstore/` belongs to the owner. No third-party data.
- ~1,400 LOC Python, ~2,150 LOC TypeScript. Zero tests.

---

## Phase 1 — Repo hygiene

- [ ] Branch + tag current state before anything destructive
- [ ] Purge from git history: `fix_dates.py`, `vectorstore/`, `intent_encoder.pkl` (134 MB LFS)
- [ ] Update `.gitignore` / `.dockerignore` to cover `vectorstore/`, `*.pkl`, `.DS_Store`
- [ ] Delete dead files: `start.py`, `start_tunnel.sh`, `fix_dates.py`
- [ ] Delete dead code: `/query` endpoint, `process_code_zip_file`, `mockQueryResponse`
      from the live path, `split_camel_pascal`, duplicate `import re`
- [ ] **Owner approves before force-push** — this is the one irreversible step

> `intent_encoder.pkl` is a pickled SentenceTransformer, identical to what
> `models.py` already loads. Replace with `get_embedder()`; keep only the 3.8 KB
> `intent_classifier.pkl`.

## Phase 2 — Demo-path integrity 🔴

Every item here is something an interviewer would see fail.

- [ ] **`/signIn` 404** — landing CTA pushes to `/dashboard`; middleware redirects
      unauthenticated users to `signInUrl='/signIn'`, which does not exist.
      Fix: create the catch-all Clerk routes, or drop `signInUrl`/`signUpUrl` and
      gate the CTA on `isSignedIn`.
- [ ] **Unguarded `load_index_from_supabase_if_needed` in `/graph-data`** — querying
      before indexing finishes raises → 500 → browser `alert()`. Guard + typed error.
- [ ] **Empty-result blank canvas** — zero chunks still flips the view to
      visualization and renders an empty grid. Add a real empty state.
- [ ] **Replace every `alert()`** with inline UI state.
- [ ] **OpenRouter models are all non-existent** (verified against their live API).
      Swap to real free models — `cohere/north-mini-code` (code-specialised),
      `tencent/hy3`, `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`.
      Drop `timeout` 25s → 8s (3 dead models × 25s = 75s of dead air).
- [ ] **Re-enable `summary_cache`** in `explainer.py` (currently commented out)
- [ ] **`useEffect(..., [])` in QueryInterface** — `userId` missing from deps, so file
      counts never refresh after upload. UI permanently reads "0 files".
- [ ] **Remove `userId!` assertions** — Clerk hydrates async; null reaches the backend
      and creates `vectorstore/None/`
- [ ] `classify_prompt` crashes when the pkl is absent — guard + keyword fallback
- [ ] CORS: `allow_origins=["*"]` + `allow_credentials=True` is spec-invalid → allowlist

## Phase 3 — Latency 🟠

Current query path, in order:
Supabase download → encode #1 (classify) → encode #2 (retrieve) →
encode #3 (clustering re-embeds chunks already in FAISS) → KeyBERT per concept →
UMAP numba JIT 20–40s → O(n²) directed edges → **delete the cache**

- [ ] **Delete the `cleanup_user_vectorstore` call** in `/graph-data` — one line;
      currently forces a network round-trip on every single query, forever
- [ ] **Startup warm-up** (FastAPI lifespan): load embedder, one dummy encode,
      one dummy UMAP fit. Moves the numba JIT off the interviewer's first click.
- [ ] **Local mode** — skip Supabase entirely when `SUPABASE_URL` is unset.
      Removes a network hop per query and the 7-day free-tier project-pause risk.
- [ ] **Stop re-encoding in `cluster_chunks`** — pull vectors via `index.reconstruct(i)`
- [ ] **`classifier.py` uses `get_embedder()`** — one model in RAM, not two
- [ ] **PCA fallback below ~40 points** — UMAP's quality edge is negligible at small N
- [ ] **Cache KeyBERT labels** by content hash
- [ ] Time the query path before/after and record the numbers here

## Phase 4 — Graph quality 🟠

This is the screen the interviewer stares at for ten minutes.

- [ ] **Clustering tuning** — `min_cluster_size=3` against `top_k=15` sends most points
      to noise → everything lands in the `"unclustered"` bucket → one grey blob.
      If the Agglomerative fallback fires, `distance_threshold=0.35` on unnormalized
      PCA space yields either one giant cluster or ~15 singletons. Tune against real data.
- [ ] **`"unclustered"` handling** — the key doesn't match `concept_N`, so it renders
      grey and unlabelled. Rename, absorb, or style deliberately.
- [ ] **Generated HSL palette** — `CONCEPT_COLORS` hardcodes `concept_0`–`concept_9`;
      cluster 10+ is grey and its edges lose colour
- [ ] **Edge dedup bug** — `if (a, b) not in edges` tests a 2-tuple against a set of
      3-tuples, so it never matches and every pair is added twice
- [ ] **Better label fallbacks** — KeyBERT returns the literal strings
      `"Code Concept"` / `"Code Structure"` on short input
- [ ] **Normalize embeddings → `IndexFlatIP` + BGE query prefix**
      (`"Represent this sentence for searching relevant passages: "`).
      BGE is trained for cosine; raw L2 on unnormalized vectors is measurably worse.
      Re-derive the `dist > 1.8` magic cutoff as a principled cosine threshold.
- [ ] **Python chunker** — `ast.iter_child_nodes` only walks top level, so every method
      inside a class collapses into one blob. Move to `ast.walk`.
- [ ] **Route `.jsx`/`.tsx` to the JS extractor** — currently only `.js`/`.ts` reach it,
      so React components get the naive line-based fallback

## Phase 5 — Verify

- [ ] Run the full demo path end to end, five times, fixing whatever surfaces
- [ ] Pre-index a good dataset on the owner's account so no live upload is needed
- [ ] Two-command local startup, documented
- [ ] README with architecture, how it works, design decisions, honest limitations
- [ ] Interview prep doc: 60-second pitch, deep-dive script, likely Q&A, known gaps

---

## Explicitly out of scope — do not re-litigate

Deployment · demo video · backend Clerk JWT verification · test suite · CI ·
dependency pinning beyond what's needed · pickle→JSON migration ·
zip-slip guard · upload size caps · rate limiting · job-status polling ·
accessibility · error boundaries · loading skeletons · ADR document ·
pgvector migration · real job queue · retrieval eval harness

These are real. They go in the README's "next steps" section, which is itself a good
look — it demonstrates the author knows what's missing.

**Interview framing for the cut items:** "server-side JWT verification is my next
step, and here's the specific hole it leaves." Naming your own gaps lands better
than silence.

---

## Demo runbook (fill in during Phase 5)

1. Start backend → wait for warm-up to log ready
2. Start frontend
3. Sign in, confirm the pre-indexed dataset loads
4. Query: _______________
5. Expected: ___ concepts, ___ second response
6. Click node → explanation in ___ seconds
7. Toggle Semantic ↔ Topological
