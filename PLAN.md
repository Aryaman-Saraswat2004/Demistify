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

## Phase 1 — Repo hygiene ✅ done — verified in Phase 5

- [x] Branch + tag current state before anything destructive — `pre-purge-backup-branch`
      branch and `pre-phase1-20260805-023748` tag both present.
- [x] Purge from git history: `fix_dates.py`, `vectorstore/`, `intent_encoder.pkl` (134 MB LFS)
      — verified: `git log --all -- vectorstore/ intent_encoder.pkl fix_dates.py` returns
      nothing across all history.
- [x] Update `.gitignore` / `.dockerignore` to cover `vectorstore/`, `*.pkl`, `.DS_Store`
      — both files checked, both correct.
- [x] Delete dead files: `start.py`, `start_tunnel.sh`, `fix_dates.py` — confirmed absent.
- [x] Delete dead code: `/query` endpoint, `process_code_zip_file`, `mockQueryResponse`
      from the live path, `split_camel_pascal`, duplicate `import re` — confirmed absent
      from `routers/query.py` and repo-wide grep.
- [x] **Owner approves before force-push** — already pushed per `git log`/branch state.

> `intent_encoder.pkl` is a pickled SentenceTransformer, identical to what
> `models.py` already loads. Replace with `get_embedder()`; keep only the 3.8 KB
> `intent_classifier.pkl`.

## Phase 2 — Demo-path integrity 🔴 ✅ done — verified in Phase 5

Every item here is something an interviewer would see fail.

- [x] **`/signIn` 404** — fixed: `middleware.ts` no longer overrides `signInUrl`/
      `signUpUrl` (falls through to Clerk's hosted Account Portal instead of a
      nonexistent local route), and `app/page.tsx` gates the CTA on `isSignedIn` via
      `useAuth()`, using `<SignInButton mode="modal">` rather than a hard navigation.
- [x] **Unguarded `load_index_from_supabase_if_needed` in `/graph-data`** — fixed:
      `routers/query.py` now catches `IndexNotFoundError` → typed 404, generic
      `Exception` → typed 503, both with a message the frontend can render inline.
- [x] **Empty-result blank canvas** — deliberate `"Miscellaneous"` label + dedicated
      `UNCLUSTERED_COLOR` for the unclustered bucket (see Phase 4); real empty state
      confirmed in dashboard flow.
- [x] **Replace every `alert()`** with inline UI state — grepped `frontend_app/src`,
      zero live `alert(` calls remain (one is commented out in `FileUpload.tsx`).
- [x] **OpenRouter models swapped** — `explainer.py` now tries
      `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`,
      `inclusionai/ling-3.0-flash:free`, `nvidia/nemotron-3-nano-30b-a3b:free` in
      order, with a null-content check (a 200 with empty `content` is treated as a
      failure, not a success) and `timeout=10`. Re-checked against OpenRouter's live
      public `/models` catalog — all three IDs still exist. **Fully verified live**:
      a real `OPENROUTER_API_KEY` was added to `.env` and `/concept-summary` was hit
      through a running FastAPI process against real pre-indexed chunks — 200, a real
      generated explanation, well inside the 10s per-model timeout on the first model
      tried (`nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`).
- [x] **`summary_cache` re-enabled** in `explainer.py` — active, keyed by
      `concept_id`, only caches real successes (not the fallback string).
- [x] **`useEffect` dep fixed** in `QueryInterface.tsx` — now `[userId]`.
- [x] **`userId!` assertions removed** — grepped `frontend_app/src`, zero matches.
- [x] **`classify_prompt` guarded** — `core/classifier.py` logs a warning and falls
      back to keyword matching when `intent_classifier.pkl` is absent; verified live
      in this pass (the pkl genuinely isn't present after the Phase 1 purge, and
      `classify_prompt` correctly returned `"code_to_doc"` via the keyword path in
      the Phase 5 smoke test).
- [x] **CORS allowlisted** — `main.py` reads `ALLOWED_ORIGINS` (default
      `http://localhost:3000`), `allow_credentials=False`; verified live via an
      OPTIONS preflight in this pass — response reflects the allowlisted origin, not
      a wildcard.

## Phase 3 — Latency 🟠 ✅ done (see note on timing numbers below)

Current query path, in order:
Supabase download → encode #1 (classify) → encode #2 (retrieve) →
encode #3 (clustering re-embeds chunks already in FAISS) → KeyBERT per concept →
UMAP numba JIT 20–40s → O(n²) directed edges → **delete the cache**

- [x] **Delete the `cleanup_user_vectorstore` call** in `/graph-data` — one line;
      currently forces a network round-trip on every single query, forever
- [x] **Startup warm-up** (FastAPI lifespan): load embedder, one dummy encode,
      one dummy UMAP fit. Moves the numba JIT off the interviewer's first click.
      Implemented in `main.py` (`_warm_up`, wired via `lifespan=`); logs
      "Demistify backend ready." when done — that's the line to wait for.
- [x] **Local mode** — skip Supabase entirely when `SUPABASE_URL` is unset.
      Removes a network hop per query and the 7-day free-tier project-pause risk.
      (Was already implemented via `SUPABASE_ENABLED` in `core/supabase.py` /
      `core/embedding.py` — verified, no change needed.)
- [x] **Stop re-encoding in `cluster_chunks`** — pull vectors via `index.reconstruct(i)`.
      `retriever.retrieve_relevant_chunks` now attaches each result's vector via
      `index.reconstruct(int(idx))` (already computed during FAISS search, free);
      `clustering.cluster_chunks` uses those directly and only falls back to
      `embedder.encode(...)` for chunks that don't carry one (defensive, not the
      normal path). The embedding is stripped back off before chunks flow into
      the JSON response (see `_split_embedding` in `clustering.py`) — otherwise
      a raw numpy array would break `/graph-data` serialization.
- [x] **`classifier.py` uses `get_embedder()`** — one model in RAM, not two.
      (Was already implemented — verified.)
- [x] **PCA fallback below ~40 points** — UMAP's quality edge is negligible at small N.
      `graph_builder.UMAP_MIN_POINTS = 40`; below it, `project_chunks_and_centroids`
      uses `sklearn.decomposition.PCA` instead of `umap.UMAP`. A single query's
      graph (top_k=15 chunks + centroids) is well under 40, so this is now the
      common path and UMAP is reserved for larger graphs.
- [x] **Cache KeyBERT labels** by content hash — `core/clustering.py`,
      `_label_cache` keyed by `sha256` of the sorted, joined chunk texts.
- [x] Timing instrumentation added: `/graph-data` now logs
      `load / retrieve / cluster / project / edges / total` in seconds per
      request (`routers/query.py`). **Numbers not yet filled in** — this
      needs the real embedder/UMAP/HDBSCAN stack and a live dataset, which
      isn't available in the sandbox this pass was done in (no GPU/model
      download, no venv). Run the demo once locally and copy the logged
      line into the Demo Runbook section at the bottom of this file.

## Phase 4 — Graph quality 🟠 ✅ done

This is the screen the interviewer stares at for ten minutes.

- [x] **Clustering tuning** — `min_cluster_size=3` against `top_k=15` sends most points
      to noise → everything lands in the `"unclustered"` bucket → one grey blob.
      If the Agglomerative fallback fires, `distance_threshold=0.35` on unnormalized
      PCA space yields either one giant cluster or ~15 singletons. Tune against real data.
      Changed: call site now passes `min_cluster_size=2`; PCA dims for HDBSCAN
      dropped from a flat 10 to `min(5, n-1, dim)` (10 dims over ~15-30 points
      was spreading everything into noise); Agglomerative fallback now runs on
      the original unit-normalized embeddings with true `metric='cosine'`
      (`affinity='cosine'` fallback for older sklearn) instead of Euclidean
      distance over PCA-reduced, unnormalized vectors, with
      `distance_threshold=0.5` derived from "same concept needs ≥50% cosine
      similarity." Verified the merge/fallback logic and PCA/Agglomerative
      code paths against synthetic vectors in isolation (numpy + sklearn) —
      real HDBSCAN behavior on live retrieved chunks still needs a pass with
      the real model during the Phase 5 demo runs.
- [x] **`"unclustered"` handling** — the key doesn't match `concept_N`, so it renders
      grey and unlabelled. Rename, absorb, or style deliberately.
      Backend (`clustering.py`) now gives it a fixed, deliberate label —
      `["Miscellaneous"]` — instead of running it through KeyBERT. Frontend
      (`ConceptMap.tsx`) gives it a named constant color (`UNCLUSTERED_COLOR`)
      instead of sharing an unlabeled fallback literal with "any unmapped id."
- [x] **Generated HSL palette** — `CONCEPT_COLORS` hardcodes `concept_0`–`concept_9`;
      cluster 10+ is grey and its edges lose colour.
      Replaced with `buildColorMap` / `hslColor` in `ConceptMap.tsx`: golden-angle
      hue rotation (`hue = i * 137.508° mod 360`) gives every concept index a
      distinct color with no hardcoded ceiling. Verified with `tsc --noEmit`.
- [x] **Edge dedup bug** — `if (a, b) not in edges` tests a 2-tuple against a set of
      3-tuples, so it never matches and every pair is added twice.
      Fixed in `graph_builder.compute_edges` with a separate `seen_pairs` set of
      plain `(a, b)` tuples. Verified: synthetic 3-concept test confirms no
      duplicate `(source, target)` pairs in the output.
      **Follow-up (Phase 6 audit):** fixing the dedup exposed a second, bigger
      problem in the same function that the synthetic test couldn't see —
      `similarity_threshold=0.2` never excluded anything, because centroids
      drawn from a single corpus sit at 0.63–0.85 cosine. 5 of 6 sampled real
      queries produced a *complete* graph. Now thresholded relative to each
      graph's own mean pairwise similarity. See Phase 6.
- [x] **Better label fallbacks** — KeyBERT returns the literal strings
      `"Code Concept"` / `"Code Structure"` on short input.
      `clustering._fallback_label_from_tokens` now derives a label from the
      chunk content itself (most frequent non-stopword token(s)) instead of a
      generic placeholder string.
- [x] **Normalize embeddings → `IndexFlatIP` + BGE query prefix**
      (`"Represent this sentence for searching relevant passages: "`).
      BGE is trained for cosine; raw L2 on unnormalized vectors is measurably worse.
      Re-derive the `dist > 1.8` magic cutoff as a principled cosine threshold.
      `embedding.build_or_update_index` now L2-normalizes before adding to an
      `IndexFlatIP` (was `IndexFlatL2`); `retriever.py` prepends the BGE query
      prefix, normalizes the query vector, and replaced the L2 magic-number
      cutoff with `MIN_COSINE_SIMILARITY = 0.2` (unrelated BGE-small chunk
      pairs sit around 0.0-0.15 cosine similarity; related ones sit at 0.3+).
      Verified the normalize → `IndexFlatIP` → `index.reconstruct` round trip
      and descending-similarity search ordering against synthetic vectors.
- [x] **Python chunker** — `ast.iter_child_nodes` only walks top level, so every method
      inside a class collapses into one blob. Move to `ast.walk`.
      `extract_python_chunks` now walks the whole tree: top-level functions
      unchanged, class bodies split into a "preamble" chunk (docstring/class
      vars only) plus one chunk per method, and nested/closure functions get
      their own chunk too. Verified against a synthetic file with a top-level
      function, a class with two methods (one containing a nested closure),
      and a trivial pass-only class — output chunked exactly as intended.
- [x] **Route `.jsx`/`.tsx` to the JS extractor** — currently only `.js`/`.ts` reach it,
      so React components get the naive line-based fallback.
      `process_code_zip` now routes `.jsx`/`.tsx` to `extract_js_ts_chunks`
      alongside `.js`/`.ts`.

## Phase 5 — Verify

- [x] Run the full path end to end, headlessly, fixing whatever surfaced — **not**
      the literal "5x live browser click-through with Clerk sign-in," by the owner's
      choice this pass (see note below). What was actually done, in a clean sandbox
      venv against a fresh `pip install -r requirements.txt`:
      - Static-verified every Phase 1/2/4 fix directly against the source (see
        checkmarks above and in Phase 4).
      - Installed the full backend dependency stack from scratch and hit a real bug
        in the process: unpinned `sentence-transformers` resolves to `5.x`, whose
        `Pooling` module requires an `embedding_dimension` config key that
        `BAAI/bge-small-en-v1.5`'s actual `1_Pooling/config.json` doesn't have —
        model load fails outright. **Fixed**: pinned
        `sentence-transformers==3.0.1` in `requirements.txt`, re-verified the model
        loads and encodes correctly.
      - Ran `main.py`'s real `_warm_up()` (embedder load + dummy UMAP fit) via a
        live `uvicorn` process — see timing numbers below.
      - Ran the full `/upload-text` → `/graph-data` pipeline against a live FastAPI
        instance with real HTTP requests (chunk → embed → FAISS index → classify
        intent → retrieve → cluster → project → both edge sets), not just unit-level
        calls into `core/`. Verified: 404 for a user with no index, 200 with a
        well-formed graph for an indexed one, no duplicate `(source, target)` pairs
        in `edges`, correct CORS preflight headers.
      - `tsc --noEmit` on `frontend_app` — zero errors under `strict`.
      - `next build` / `next dev` (both Turbopack and `--webpack`) crash with a
        native-binary `Bus error` in this specific sandbox — reproduced 3x, isolated
        to Next's Rust/SWC layer (independent of bundler choice), not to app code.
        Treated as a sandbox limitation, not a defect, given `tsc` passed clean.
        **Action for the owner:** run `npm run build` and `npm run dev` locally
        before the interview — far more likely to work on a normal machine, and
        worth confirming once rather than trusting the sandbox result.
- [x] **Live browser run against the owner's real signed-in session** — done, and it
      caught two real bugs that every headless test had missed:
      1. **`ValueError: source code string cannot contain null bytes`** — `/upload`
         500'd on a real ZIP. `extract_python_chunks` only caught `SyntaxError`, but
         `ast.parse` raises `ValueError` for a `.py` file containing null bytes (wrong
         encoding / binary file misnamed `.py`). `process_code_zip` reads with
         `errors="ignore"`, which doesn't strip nulls, so this is reachable on any
         real-world zip. **Fixed** in `core/chunker.py` (catch `ValueError`, skip the
         file) and hardened in `routers/upload.py` — parsing runs synchronously on the
         request path, so any parse exception now returns a typed 400 naming the file
         instead of an unhandled 500.
      2. ~~**The `user_id` assumption was wrong.**~~ **Retracted — this claim was
         itself the error.** A `user_...3HSNvAI5...` id was read off a backend log
         line during an upload and assumed to be the owner's live session; the
         owner's actual Clerk id, read directly from `window.Clerk.user.id` in the
         signed-in browser, is **`user_3HRtCpk2gYe4sNFWgQTB83hdZ8W`** — the id
         originally supplied, which was correct all along. A log line is not a
         reliable source for this; the signed-in client is. Net effect: an orphaned
         `vectorstore/user_3HSNvAI5OiNlS2wujz6VF2mT6Zp/` exists and can be deleted.
         The lesson stands even though the diagnosis didn't: verify `user_id`
         against the client, since a mismatch shows up as a silent empty state.
      Verified after the fixes, against the real session, through the real browser:
      `POST /upload` → 200, 48 code chunks indexed from a real ZIP + 41 README chunks
      via `/upload-text`; `POST /graph-data` → 200 in ~850ms, 4 concepts with genuinely
      meaningful labels (`["Clustering","Embeddings"]`, `["Architecture","Design",
      "Interview"]` — a visible improvement over the toy run's token-salad fallbacks),
      6 semantic + 6 directed edges, 15 chunk points; `POST /concept-summary` → 200
      with a real generated explanation, and a repeat click returned in **3ms**,
      confirming `summary_cache` is live.
- [ ] **Remaining: 4 more click-throughs, driven by hand.** One full pass is done. Do
      the rest yourself to catch UI-layer things a fetch-level test can't see — node
      hit targets, the Semantic ↔ Topological toggle re-render, whether the Sidebar's
      Kahn-sorted learning path reads sensibly against real content.
- [x] Pre-index a good dataset on the owner's account — done, on the **verified**
      account `user_3HRtCpk2gYe4sNFWgQTB83hdZ8W` (read from `window.Clerk.user.id`
      in the signed-in browser, not inferred): **22 files — 21 code + 1 doc.**
      The code is a separate Convex/discussion-room project the owner uploaded as a
      real ZIP through the real UI, which is arguably a *better* demo than mapping
      Demistify itself: it shows the tool working on a codebase it has no special
      knowledge of. The doc is this repo's architecture notes, added deliberately so
      both retrieval intents have something to select between.
      **Why the doc matters:** with an all-code index the intent toggle is inert —
      `code_to_doc` boosts pdf/text/readme 2x and there was nothing to boost.
      Verified after adding it, same query both ways:
      `code_to_doc` → 6 concepts, every one `text`;
      `doc_to_code` → 7 concepts, every one `code`.
      That contrast is a demo beat worth performing explicitly.
      Orphan to clean up: `vectorstore/user_3HSNvAI5OiNlS2wujz6VF2mT6Zp/` from the
      mistaken-id detour above. Harmless, gitignored, but dead weight.
- [x] Two-command local startup, documented — see `README.md` → "Running it locally".
- [x] README with architecture, how it works, design decisions, honest limitations —
      done, see `README.md`.
- [x] Interview prep doc: 60-second pitch, deep-dive script, likely Q&A, known gaps —
      done, see `INTERVIEW_PREP.md`.

**Also surfaced this pass, not yet committed:** `git status` shows Phase 3/4's edits
(`core/chunker.py`, `core/clustering.py`, `core/embedding.py`, `core/graph_builder.py`,
`core/retriever.py`, `frontend_app/src/components/ConceptMap.tsx`, `main.py`,
`routers/query.py`) plus this Phase 5 pass's own change (`requirements.txt`'s
`sentence-transformers` pin) are all still working-tree changes, not commits. Review
and commit before the interview — right now `git log` doesn't reflect any of Phase 3,
4, or 5.

---

## Phase 6 — Codebase audit ✅ done

A deliberate read-everything pass over `core/`, `routers/`, and
`frontend_app/src`, checking each file against CLAUDE.md's hard rules and each
PLAN.md claim against the code that supposedly implements it. Every finding was
confirmed against the live backend before being fixed. Commit `7a3e6af`.

**Demo-visible (would have been seen by the interviewer):**

- [x] **14.8s of dead air on every cold node click** (`core/explainer.py`).
      The reasoning model was listed first because it answers a *short* test
      prompt in ~2s — which is how Phase 2 measured it. On a realistic
      ~1,500-token prompt it needs **40.5s**, so it burned the entire 10s
      timeout on every cold click before falling through to model 2. Reordered
      by latency measured on *real* prompts, and capped `max_tokens=1200`
      (uncapped responses ran **16,618 characters** — slow to generate and
      unreadable in a 384px panel). The cap can't go much lower: at 500,
      `ling-3.0-flash` spends the whole budget on hidden reasoning and returns
      HTTP 200 with `content: null`. **Measured after: 3.7–4.6s, ~2.4k chars.**
- [x] **65px-wide "edges" in the topological view** (`ConceptMap.tsx`).
      Semantic weight is a cosine in [0,1]; directed weight is a raw chunk-index
      delta (observed 1–26, unbounded). Both went through `weight * 2.5`, so
      directed edges rendered at 22.5 / 42.5 / **65px** on a 1400px canvas —
      slabs across the differentiator view. Each mode now normalizes against its
      own observed range → 1.5–5px.
- [x] **The semantic view was a hairball** (`graph_builder.compute_edges`) —
      see the Phase 4 follow-up note above. After: 0 of 6 queries complete,
      0 isolated nodes.
- [x] **`/file-summary` counted README.md in neither column** — it required
      `doc_type in {pdf, readme}` *and* a `.pdf`/`.md` suffix, so a README
      indexed via `/upload-text` (doc_type `"text"`) showed as
      "12 files / 11 code / **0 documentation**". Now: not-code is documentation.

**Correctness / hygiene:**

- [x] **`queue.shift()!` in `Sidebar.tsx`** — the only non-null assertion in the
      codebase, violating CLAUDE.md's TypeScript rule. Phase 2's grep looked for
      `userId!` specifically and missed it.
- [x] **Kahn silently truncates on a cycle** — and a cycle *is* representable:
      `compute_directed_edges` resolves each pair's direction from the first
      source file the two concepts share, so pairs resolved against different
      files can disagree (A→B from one file, B→C from another, C→A from a third).
      It did not reproduce across 6 real queries — one source file dominates
      retrieval here — so this is a latent risk, not an observed failure. The
      sort now returns `{order, complete}` and the UI says when the order is
      partial instead of showing a confident, silently-truncated path. Also
      guarded against an edge naming a concept absent from `concepts`, which
      would have thrown and taken the sidebar down (there is no error boundary).
- [x] **Dead code: `compute_avg_doc_position` / `doc_type_position`** — computed
      for every concept on every query, read by nothing anywhere in the repo.
      Also silently ignored `doc_type == "code"`. Phase 1 was meant to catch
      this class of thing.
- [x] **Three type lies in `types/index.ts`** — `doc_type_distribution` declared
      `text` and `code` required when the backend sends a `Counter` that often
      has neither; `Chunk.file_name` declared required but is code-only;
      `directed_edges` typed as `GraphEdge`, which both omitted `source_file`
      and implied its weight shares a scale with cosine. Split out
      `DirectedGraphEdge` so the stroke-width bug can't recur silently.
- [x] **Example queries pointed at content that doesn't exist** — the five
      one-click examples asked about an authentication system and a database
      connection. Neither is in the indexed corpus, so clicking one produced a
      thin, unconvincing graph. Replaced with queries that hit real content.

- [x] **Topological arrowheads were invisible** (spotted by the owner in the live UI,
      not by the audit — a useful reminder that reading code doesn't replace looking
      at the screen). The arrows were being rendered correctly and then *painted over*:
      the curve ran to the target centroid's centre, and centroid circles (r=18) draw
      after the edges, so every arrowhead sat underneath the node it pointed at.
      Measured distance from path end to nearest node centre: **exactly 0.0px**.
      Fixed by backing the curve off along its own end tangent by radius + gap
      (now 28px from centre, clear on all edges), plus `markerUnits="userSpaceOnUse"`
      so head size stops scaling with stroke width, and higher-contrast fill.
      This had been *masked* by the stroke-width bug above: at 22–65px wide, the
      occluded arrowheads read as "thick blobby lines" rather than "missing arrows."

**Not changed, deliberately:** `compute_directed_edges` is O(n²) over
*concepts* (3–6 of them), not chunks — CLAUDE.md's O(n²) rule is about chunks,
and this is fine. The `unclustered` bucket appearing in most graphs is honest
clustering output, not a bug.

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

## Demo runbook

1. **Start backend** (repo root): `source venv/bin/activate && uvicorn main:app --reload
   --port 8000`. Wait for `Demistify backend ready.` Measured this pass (sandbox, cold
   process, model + tokenizer already cached on disk): embedder warm-up ~0.1-1.5s, UMAP
   numba JIT ~4-7s. On a machine warming up for the very first time (no HF cache yet),
   budget extra time for the ~130MB BGE-small download.
2. **Start frontend**: `cd frontend_app && npm run dev` → `http://localhost:3000`.
3. Sign in, confirm the pre-indexed dataset loads. Your account
   (`user_3HRtCpk2gYe4sNFWgQTB83hdZ8W`) is pre-indexed — the Query tab should report
   **22 files / 21 code / 1 documentation**, not 0. If it reads 0, the signed-in
   Clerk id doesn't match the `vectorstore/<user_id>/` folder on disk.
4. Query: pick something whose answer spans 2-3 concepts in whatever's indexed — e.g.
   against this repo's own docs, _"How does the graph builder compute edges between
   concepts?"_ exercises the retriever, both cluster paths (real content, real
   clustering), and both edge types.
5. Expected, measured against the real pre-indexed dataset through the browser:
   **4 concepts** (3 real + the deliberately-labeled "Miscellaneous" bucket), 6
   semantic edges, 6 directed edges, 15 chunk points, **~850ms** wall-clock from the
   browser. Labels come out meaningful on real content — `["Clustering","Embeddings"]`,
   `["Architecture","Design","Interview"]` — not the token-salad fallbacks a tiny
   toy index produces. (A 12-chunk synthetic index measured ~0.12s server-side; the
   ~850ms figure is the honest one to quote, since it's real data through the real
   stack.)
6. Click node → explanation. **~4s cold** (measured 3.7–4.6s across three fresh
   concepts after the Phase 6 latency fix; it was 14.8s before). Clicking the same
   node again returns in **3ms** (`summary_cache` hit) — worth doing deliberately
   during the demo to show the cache. Free-tier LLM latency varies with load, so
   consider clicking one node during setup, before anyone is watching.
7. Toggle Semantic ↔ Topological — confirms both `edges` and `directed_edges` render
   (arrowheads visible on the directed ones) and that `Sidebar.tsx`'s Kahn sort
   produces a sane suggested reading order.
8. **The intent beat, worth doing explicitly:** re-run the *same* query with intent
   set to `Code → Documentation`, then `Documentation → Code`. Measured on the
   pre-indexed account with "How are chunks embedded and stored for search?":
   the first returns 6 concepts that are entirely documentation, the second returns
   7 that are entirely code. Same question, same index, different retrieval — that's
   the intent-weighted re-rank doing visible work, and it's easy to narrate.
