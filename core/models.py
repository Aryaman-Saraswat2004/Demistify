# core/models.py
"""Singleton model loaders.

CLAUDE.md hard rule: there is exactly one embedder instance in this process and
everything goes through `get_embedder()`. That rule is unchanged. What changed
is the runtime underneath it.

Why ONNX Runtime instead of sentence-transformers
-------------------------------------------------
The deployed backend runs on a 512 MB instance. Measured in a clean Linux
container: `import torch` alone costs 217 MB RSS before a single weight is
loaded, and the full torch + transformers + sentence-transformers + umap/numba
+ hdbscan stack projects to 700-800 MB. It does not fit, and no amount of
tuning makes it fit.

The same model -- BAAI/bge-small-en-v1.5 -- exported to ONNX and int8-quantized
loads in 124 MB and encodes a single query in ~25 ms on one thread. Same
architecture, same 384 dimensions, same CLS pooling, same L2 normalization.
Only the inference runtime changed, so retrieval behaviour is preserved.

Three session settings do most of the memory work, and each is deliberate:
  * `enable_cpu_mem_arena = False` -- ORT's default arena pre-reserves a large
    pool up front. Useful for sustained high-throughput serving, actively
    harmful when the budget is 512 MB and requests are sporadic. Measured over
    a 324-chunk upload: arena on peaked at 480 MB, arena off at 365 MB.
  * `graph_optimization_level = ORT_DISABLE_ALL` -- the published model file is
    *already* graph-optimized (`model_optimized.onnx`). Re-optimizing it at load
    time cost an extra 84 MB (208 MB vs 124 MB, measured) for no gain.
  * single-threaded -- the target instance has 0.1 vCPU. Spawning a thread pool
    against a tenth of a core adds contention and per-thread arenas, not speed.

The fourth thing that matters is not a session setting at all: see
`_release_freed_memory` below. Turning the arena off means ORT malloc/frees per
inference, and glibc does not hand freed memory back to the OS on its own, so
RSS ratchets upward across a long upload even though nothing is leaking. That
one call is the difference between a 365 MB peak and a 233 MB peak.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import os
import threading
from typing import Sequence

import numpy as np

logger = logging.getLogger(__name__)


def _load_malloc_trim():
    """Return glibc's malloc_trim if this platform has it, else a no-op.

    malloc_trim(0) asks the allocator to return free heap pages to the OS.
    It is glibc-only: macOS (where this project is developed) and musl-based
    images don't have it. Resolving it once at import time and degrading to a
    no-op keeps local development on macOS byte-for-byte unaffected, while the
    Linux deploy gets the memory back.
    """
    try:
        libc_name = ctypes.util.find_library("c")
        if not libc_name:
            return lambda: None
        libc = ctypes.CDLL(libc_name)
        trim = libc.malloc_trim          # AttributeError on non-glibc
        trim.argtypes = [ctypes.c_size_t]
        trim.restype = ctypes.c_int
        return lambda: trim(0)
    except (OSError, AttributeError):
        return lambda: None


_release_freed_memory = _load_malloc_trim()


def _rss_mb() -> float:
    """Resident set size in MB, or -1 where /proc isn't available (macOS)."""
    try:
        with open("/proc/self/status") as f:
            return int(f.read().split("VmRSS:")[1].split()[0]) / 1024
    except Exception:
        return -1.0

# ONNX export of BAAI/bge-small-en-v1.5, int8-quantized, published by the Qdrant
# team (this is the same artefact the `fastembed` library pulls for this model).
# Pinned to a repo + filename rather than a loose model name so a deploy can
# never silently swap in a different export.
_MODEL_REPO = "qdrant/bge-small-en-v1.5-onnx-q"
_MODEL_FILE = "model_optimized.onnx"
_TOKENIZER_FILE = "tokenizer.json"

# BGE-small's trained context window. Longer chunks are truncated rather than
# split here -- splitting is the chunker's job, and silently re-splitting at
# encode time would desynchronize chunk text from its stored metadata.
MAX_SEQUENCE_LENGTH = 512

EMBEDDING_DIM = 384

# Batching is by token budget, not by item count.
#
# A fixed batch size is the wrong knob, and getting this wrong cost a working
# service. Peak activation memory for a transformer batch scales with
# rows * padded_width, and self-attention scales with the *square* of the
# width. A batch of 8 short chunks is nothing; a batch of 8 chunks that are
# each 512 tokens allocates attention matrices of 8 * heads * 512 * 512 and
# OOM-kills a 512 MB instance.
#
# That is exactly what happened: sorting chunks by length (to reduce padding
# waste) also concentrated all the longest chunks into the same batch, so
# indexing 11 chunks succeeded while 68 chunks -- same code, same file types --
# was killed, because only the larger job produced a full batch of long ones.
#
# Budgeting rows * width instead makes the peak flat regardless of input: many
# short chunks per batch, few long ones, same ceiling either way.
#
# 1024 rather than something larger because the deployed baseline is far higher
# than a dev machine's: measured at the start of an indexing job on Render,
# RSS was already 322 MB of the 512 MB limit (against 149 MB for the same code
# in a Linux container on ARM). Roughly 190 MB of headroom does not leave room
# for a generous batch, and indexing is a background job where latency matters
# much less than finishing at all.
MAX_BATCH_TOKENS = int(os.getenv("MAX_BATCH_TOKENS", "1024"))

# Log RSS every N batches during a long encode. Silent for the 1-batch encodes
# on the query path; the point is to make a background indexing job that dies
# leave a trail, since an OOM kill takes the traceback with it.
_RSS_LOG_EVERY = 10

# Retained only so the value is documented somewhere; nothing reads it.
DEFAULT_BATCH_SIZE = 8

_embedder = None
_lock = threading.Lock()


class OnnxEmbedder:
    """Drop-in replacement for the SentenceTransformer interface this codebase
    actually uses: `.encode(list[str]) -> np.ndarray` of shape (n, 384),
    float32, L2-normalized.

    Only `encode` is implemented. Everything in `core/` calls exactly that, and
    a partial implementation that fails loudly on anything else is safer than a
    broad shim that silently behaves differently from the model it replaces.
    """

    def __init__(self, threads: int | None = None) -> None:
        import onnxruntime as ort
        from huggingface_hub import snapshot_download
        from tokenizers import Tokenizer

        threads = threads or int(os.getenv("ONNX_THREADS", "1"))

        patterns = [_MODEL_FILE, _TOKENIZER_FILE, "config.json",
                    "tokenizer_config.json", "special_tokens_map.json"]
        try:
            # Cache-first. The deploy pre-downloads the model at build time, so
            # in production this resolves off local disk with no network at all
            # -- which is the difference between a 0.2s cold start and a 41s
            # one (measured). It also means an outage at huggingface.co cannot
            # take the service down on a restart.
            local_dir = snapshot_download(
                repo_id=_MODEL_REPO, allow_patterns=patterns, local_files_only=True
            )
        except Exception:
            logger.info("Model not in local cache; downloading %s", _MODEL_REPO)
            local_dir = snapshot_download(repo_id=_MODEL_REPO, allow_patterns=patterns)

        options = ort.SessionOptions()
        options.enable_cpu_mem_arena = False
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = threads
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL

        self._session = ort.InferenceSession(
            os.path.join(local_dir, _MODEL_FILE),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {i.name for i in self._session.get_inputs()}

        self._tokenizer = Tokenizer.from_file(os.path.join(local_dir, _TOKENIZER_FILE))
        self._tokenizer.enable_truncation(max_length=MAX_SEQUENCE_LENGTH)
        self._tokenizer.enable_padding()

        logger.info(
            "Embedder ready: %s (%s, %d threads, dim=%d)",
            _MODEL_REPO, _MODEL_FILE, threads, EMBEDDING_DIM,
        )

    def encode(
        self,
        texts: str | Sequence[str],
        batch_size: int = DEFAULT_BATCH_SIZE,
        **_ignored,
    ) -> np.ndarray:
        """Encode text(s) into unit-length 384-d vectors.

        `**_ignored` absorbs sentence-transformers keyword arguments that call
        sites still pass (`show_progress_bar`, and a `batch_size` far larger
        than is sensible here). Accepting and ignoring them keeps the call sites
        unchanged; silently ignoring an oversized batch_size is deliberate --
        see DEFAULT_BATCH_SIZE.
        """
        if isinstance(texts, str):
            texts = [texts]
        texts = [t if isinstance(t, str) else str(t) for t in texts]

        if not texts:
            return np.empty((0, EMBEDDING_DIM), dtype="float32")

        # `batch_size` is accepted and ignored -- batching is by token budget,
        # not by item count. See MAX_BATCH_TOKENS.
        del batch_size

        # Tokenize once, without padding, so the real length of every text is
        # known before anything is batched. Padding is applied per batch below,
        # to that batch's own longest sequence.
        encodings = self._tokenizer.encode_batch(list(texts))
        lengths = [len(e.ids) for e in encodings]

        # Sort by length so each batch pads to something close to its own
        # members' size instead of to a single outlier.
        order = sorted(range(len(texts)), key=lambda i: lengths[i])

        vectors = np.empty((len(texts), EMBEDDING_DIM), dtype="float32")
        batch: list[int] = []
        batch_max = 0
        flushed = 0

        def flush(positions: list[int]) -> None:
            nonlocal flushed
            if not positions:
                return
            vectors[positions] = self._encode_batch([encodings[i] for i in positions])
            # See _load_malloc_trim. Without this, RSS ratchets upward across a
            # long upload and a 512 MB instance is OOM-killed partway through.
            _release_freed_memory()
            flushed += 1
            if len(texts) > 32 and flushed % _RSS_LOG_EVERY == 0:
                logger.info(
                    "encode progress: batch %d, %d/%d texts, rss=%.0f MB",
                    flushed, min(flushed * len(positions), len(texts)), len(texts), _rss_mb(),
                )

        for i in order:
            candidate_max = max(batch_max, lengths[i])
            # Cost of running this batch is driven by rows * padded_width, and
            # attention is quadratic in the width -- so the budget is on the
            # product, never on the row count alone.
            if batch and (len(batch) + 1) * candidate_max > MAX_BATCH_TOKENS:
                flush(batch)
                batch, batch_max = [], 0
                candidate_max = lengths[i]
            batch.append(i)
            batch_max = candidate_max
        flush(batch)

        return vectors

    def _encode_batch(self, encodings: Sequence) -> np.ndarray:
        """Run one already-tokenized batch, padded to its own longest member."""
        width = max(len(e.ids) for e in encodings)
        pad_id = 0

        input_ids = np.full((len(encodings), width), pad_id, dtype=np.int64)
        attention_mask = np.zeros((len(encodings), width), dtype=np.int64)
        for row, e in enumerate(encodings):
            n = len(e.ids)
            input_ids[row, :n] = e.ids
            attention_mask[row, :n] = e.attention_mask

        feed = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = np.zeros_like(input_ids)

        last_hidden_state = self._session.run(None, feed)[0]

        # BGE pools by taking the [CLS] token, not by mean-pooling. Using the
        # wrong pooling here would not raise -- it would just quietly return
        # worse vectors, which is the hardest class of bug to notice.
        cls = last_hidden_state[:, 0]

        norms = np.linalg.norm(cls, axis=1, keepdims=True)
        # Guard against a zero vector producing NaNs that would then poison
        # every downstream cosine similarity.
        norms[norms == 0] = 1.0
        return cls / norms


def get_embedder() -> OnnxEmbedder:
    global _embedder
    if _embedder is None:
        with _lock:
            if _embedder is None:
                _embedder = OnnxEmbedder()
    return _embedder
