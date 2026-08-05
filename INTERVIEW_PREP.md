# Demistify — interview prep

## 60-second pitch

"Demistify turns a codebase and its docs into a concept map instead of a chat transcript.
You upload a ZIP, a PDF, some Markdown — whatever — and ask a question in plain English.
It retrieves the relevant chunks, clusters them into concepts with HDBSCAN, and lays them
out as a 2D graph you can actually look at and navigate, instead of scrolling a wall of
text.

The part I'd actually want to talk about is that there are two independent edge types
over the same nodes. One is semantic similarity — cosine distance between cluster
centroids, 'these concepts are related.' The other is reading order, inferred from where
each chunk sits inside its source file — 'this was probably written before that.' You can
toggle between them, and in topological mode there's a Kahn's-algorithm sort over the
directed edges that gives you a suggested order to actually learn the thing in. That's
the piece that makes it more than a RAG demo with a force-directed graph bolted on."

## Deep-dive script (if they ask "walk me through it")

1. **Upload** — `chunker.py` normalizes PDF/ZIP/Markdown/plaintext into one chunk shape.
   The one field that matters more than it looks like it should: `index` — the chunk's
   position within its source file. Everything downstream about reading order depends on
   that number being right.
2. **Embed & index** — every chunk goes through a single BGE-small embedder instance
   (`core/models.py` — deliberately a singleton; never load a second
   `SentenceTransformer`), gets L2-normalized, and lands in a FAISS `IndexFlatIP`. Inner
   product on normalized vectors is cosine similarity — BGE is trained for cosine, so this
   isn't a style choice, it's what makes retrieval ranking correct instead of just
   plausible.
3. **Query** — the query string gets the BGE query-side instruction prefix (`"Represent
   this sentence for searching relevant passages: "`) before encoding — BGE is trained
   asymmetrically, and skipping this prefix degrades results silently, with no error, which
   is exactly the kind of bug that survives a demo rehearsal and dies live. A lightweight
   intent classifier (logistic regression over the same embeddings, keyword-fallback if the
   pickle is missing) decides whether you're more likely asking "explain this code" or
   "find the code for this," and re-weights FAISS results by doc type accordingly.
4. **Cluster** — top-k retrieved chunks go through HDBSCAN (PCA-reduced first; the fallback
   is Agglomerative clustering directly on the normalized embeddings with cosine affinity
   if HDBSCAN's dependency isn't available). Each cluster gets a KeyBERT label.
5. **Layout** — chunks and cluster centroids get projected to 2D. Below ~40 points, that's
   PCA (deterministic, instant); above it, UMAP (better manifold structure, but its numba
   JIT compile is a fixed 20-40s cost the first time it runs — which is why it's warmed up
   at server startup, not on the interviewer's first click).
6. **Edges** — semantic edges are top-3-by-cosine-similarity between centroids, deduped
   properly (a real bug I fixed: the original dedup check compared a 2-tuple against a set
   of 3-tuples, so it never matched, and every edge got added twice). Directed edges walk
   each concept's chunks, group by shared source file, and compare the earliest chunk
   index in each concept to decide which one "comes first" in that file.
7. **Explain** — clicking a node sends its chunks to an LLM via OpenRouter for a plain-
   English explanation, cached in-memory per concept so re-clicking is instant.

## Likely Q&A

**"Why cluster at all — why not just show me the top-k chunks?"**
Because at top_k=15-30, raw chunks from three different files about the same idea read as
noise. Clustering collapses "these five chunks are all about the retriever" into one node
you can click once instead of five things you have to piece together yourself.

**"Why two edge types instead of one graph?"**
Similarity tells you what's related. It doesn't tell you what to read first. Reading order
does that, and it's a signal that's sitting right there in the source files for free —
nobody has to model it, it falls out of chunk position. Using both is more useful than
picking one; showing both explicitly, and letting you toggle, is more honest than quietly
picking one for you.

**"Why FAISS instead of pgvector / a hosted vector DB?"**
Per-user data, local-first for the demo, no infra to keep alive. It's an explicit
trade-off, not an oversight — pgvector migration is in the README's "next steps" for a
reason: it's the obvious move the moment this needs to serve more than one interviewer at
a time.

**"What breaks first if a hundred people used this at once?"**
The lack of server-side JWT verification, honestly — `user_id` is client-supplied right
now, gated only by Clerk on the frontend. Second: no rate limiting or upload size cap. I'd
fix auth first; it's the one that's a correctness/security issue rather than a scaling one.

**"Why is the embedder a singleton?"**
Two reasons: memory (BGE-small isn't huge, but there's no reason to double it), and
correctness — every chunk in an index has to be embedded by the exact same model
instance/config, or cosine similarity between "old" and "new" vectors stops meaning
anything. `core/models.get_embedder()` is the only place a `SentenceTransformer` gets
constructed in this codebase, on purpose.

**"What's the actual query latency?"**
Verified this pass, warm process, small (12-chunk) index: retrieve 0.017s, cluster
0.1s, project <0.01s, edges <0.01s — about 0.12s total server-side. The cost that
actually matters for the demo is the one-time warm-up (model load + UMAP JIT), which is
why it happens at server boot, logged as `Demistify backend ready.` — that's the line to
wait for before the interviewer's first query.

**"Tell me about a bug you found late."**
Two, both caught only once I ran the thing for real in a browser rather than through
tests. First: uploading a real ZIP 500'd. `extract_python_chunks` caught `SyntaxError`
around `ast.parse` — the obvious failure for a malformed `.py` file — but `ast.parse`
raises `ValueError`, not `SyntaxError`, when the source contains null bytes, which
happens with a wrongly-encoded or binary file misnamed `.py`. And because the zip
reader uses `errors="ignore"`, decoding doesn't strip nulls. So one bad file in a zip
took down the entire upload. Fix was two lines to catch it and skip the file, plus a
guard in the router so any parse failure returns a typed 400 naming the file instead
of an unhandled 500 — parsing runs synchronously on the request path, so an exception
there isn't just one failed background job, it's the whole request.

Second, and more embarrassing: I'd pre-built a demo index under the wrong Clerk
`user_id` — I'd taken it from the wrong place instead of reading it off a real
signed-in session. The index was fine, it was just filed under an ID that would never
be looked up, so the demo would have shown an empty state. The lesson I'd actually
draw: both bugs were invisible to every headless test I ran, and both would have
surfaced live in front of the interviewer.

**"What's a bug you're actually proud of catching?"**
Clicking a node took about 15 seconds. The obvious read is "the LLM is slow,"
which isn't actionable. What was actually happening: I try three free models in
order, and the first one is a *reasoning* model. I'd benchmarked it on a short
test prompt, where it answers in ~2 seconds — that's how it earned first place.
But a real node click sends ten retrieved chunks, about 1,500 tokens, and on
that it takes **40 seconds**. So it blew the full 10-second timeout on every
single cold click before falling through to the model that actually answered.
The 15 seconds was 10 seconds of guaranteed waste plus 5 seconds of real work.

Two fixes. Reorder by latency measured on a *realistic* prompt rather than a toy
one — that alone got it to ~5s. And set `max_tokens`, which I'd never set: the
responses were coming back at 16,000 characters, which is both slow to generate
and unreadable in a 384-pixel side panel. Interesting wrinkle on the cap — I
first tried 500 and got HTTP 200 with `content: null`, because reasoning models
bill their hidden reasoning against the same budget and it spent the entire
allowance thinking. 1200 is the number that leaves room to actually answer.
Ended at 3.7–4.6 seconds. The general lesson is that benchmarking on unrealistic
input is worse than not benchmarking, because it gives you false confidence in a
specific wrong decision.

**"What would you do differently building it again?"**
Pin dependencies from day one. This pass found that an unpinned `sentence-transformers`
resolves to a version whose `Pooling` module requires a config key
(`embedding_dimension`) that `BAAI/bge-small-en-v1.5`'s actual repo config doesn't have —
model load fails outright on a clean install. That's not a hypothetical; it's what a
fresh `pip install -r requirements.txt` did during this verification pass, and it's the
same class of problem that already caused nine consecutive `fix:` commits earlier in this
repo's history over the OpenRouter model IDs and Render's Python version.

## Known gaps — say these before they ask

Framing borrowed from `PLAN.md`, because naming your own gaps lands better than an
interviewer finding them: server-side JWT verification, an automated test suite, upload
size limits and rate limiting, a zip-slip guard, dependency pinning beyond what this pass
required, pickle→JSON migration for cached metadata, background-job status polling
(uploads index in the background with no way to poll "done yet"), and an actual retrieval
eval harness instead of eyeballing result quality. None of these are secret — they're the
next page of the roadmap, not things that were missed.

## Runbook reminder

See `PLAN.md` → "Demo runbook" for the exact startup sequence and what a healthy warm-up
log looks like.
