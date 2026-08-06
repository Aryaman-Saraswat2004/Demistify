import faiss
import logging
import pickle
import numpy as np
import os
import threading
import time
from collections import OrderedDict
from core.models import get_embedder

logger = logging.getLogger(__name__)

# --- index cache -----------------------------------------------------------
#
# Deserializing the FAISS index and unpickling the metadata used to happen on
# *every* /graph-data request. On a laptop that's invisible; profiled on the
# deployed 0.1 vCPU instance it was ~450-600ms of a ~500ms request -- 97% of
# server time, and roughly 20x the 24ms the same step costs locally. The
# actual search over a few thousand vectors is trivial by comparison; it was
# the repeated I/O + deserialize that dominated.
#
# So keep the parsed objects in memory, keyed by path *and* mtime: a re-upload
# rewrites both files, the mtime changes, and the stale entry is simply never
# hit again. That makes the cache self-invalidating without needing the upload
# path to know it exists.
#
# Capped, because this is a 512 MB box and a per-user index is not tiny. LRU
# eviction keeps the working set to whoever is actually querying.
_MAX_CACHED_USERS = 4
_index_cache: "OrderedDict[tuple, tuple]" = OrderedDict()
_cache_lock = threading.Lock()


def _load_index_and_meta(index_path: str, meta_path: str):
    """Return (faiss_index, metadata), reading from disk only when the files
    are new or have changed since they were last read."""
    key = (
        index_path,
        meta_path,
        os.path.getmtime(index_path),
        os.path.getmtime(meta_path),
    )

    with _cache_lock:
        hit = _index_cache.get(key)
        if hit is not None:
            _index_cache.move_to_end(key)
            return hit

    # Read outside the lock: this is the slow part, and two concurrent misses
    # doing the work twice is cheaper than every request serializing behind
    # one mutex.
    index = faiss.read_index(index_path)
    with open(meta_path, "rb") as f:
        metadata = pickle.load(f)

    with _cache_lock:
        _index_cache[key] = (index, metadata)
        _index_cache.move_to_end(key)
        while len(_index_cache) > _MAX_CACHED_USERS:
            evicted, _ = _index_cache.popitem(last=False)
            logger.info("Index cache full, evicted %s", evicted[0])

    logger.info("Index cache miss, loaded %s (%d vectors)", index_path, index.ntotal)
    return index, metadata


INDEX_PATH = "vectorstore/index.faiss"
META_PATH = "vectorstore/meta.pkl"

# BGE models are trained asymmetrically: queries need this instruction prefix
# prepended before encoding, passages/chunks do not. Skipping it silently
# degrades retrieval quality without ever raising an error, so it's easy to
# miss -- keep it as a named constant instead of an inline literal.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# The index stores unit-normalized vectors (see embedding.build_or_update_index)
# behind IndexFlatIP, so a search score is a cosine similarity in [-1, 1], not
# an L2 distance. 0.2 is a principled floor, not a magic number: unrelated
# BGE-small chunk pairs cluster around 0.0-0.15 cosine similarity in practice,
# while genuinely related chunks sit at 0.3+. Below this, a result is closer
# to "matched by coincidence" than "relevant".
MIN_COSINE_SIMILARITY = 0.2

def retrieve_relevant_chunks(query: str, intent: str, top_k: int = 30, index_path=INDEX_PATH, meta_path=META_PATH):
    if not os.path.exists(index_path) or not os.path.exists(meta_path):
        raise RuntimeError("Index or metadata not found.")

    # Cached (see _load_index_and_meta) -- this is the step that dominated the
    # request on the deployed instance.
    _t0 = time.perf_counter()
    index, metadata = _load_index_and_meta(index_path, meta_path)
    _t_load = time.perf_counter()

    model = get_embedder()
    query_emb = model.encode([BGE_QUERY_PREFIX + query]).astype("float32")
    faiss.normalize_L2(query_emb)
    _t_embed = time.perf_counter()

    similarities, indices = index.search(query_emb, top_k * 2)  # get extra results for filtering
    _t_search = time.perf_counter()

    logger.info(
        "retrieve breakdown: index=%.3fs embed=%.3fs search=%.3fs",
        _t_load - _t0, _t_embed - _t_load, _t_search - _t_embed,
    )

    # Score boost based on intent
    intent_weights = {
        "code_to_doc": {"pdf": 2.0, "text": 2.0, "readme": 1.5, "code": 1.0},
        "doc_to_code": {"code": 2.0, "readme": 1.0, "pdf": 1.0, "text": 1.0}
    }

    weights = intent_weights.get(intent, {})
    scored = []

    for sim, idx in zip(similarities[0], indices[0]):
        if 0 <= idx < len(metadata):
            if sim < MIN_COSINE_SIMILARITY:
                continue
            chunk = dict(metadata[idx])
            doc_type = chunk.get("doc_type", "")
            boost = weights.get(doc_type, 1.0)
            score = float(sim) * boost  # higher cosine similarity is better
            # Downstream clustering/graph steps need the vector for this chunk
            # anyway (see core.clustering.cluster_chunks); IndexFlatIP.reconstruct
            # hands back the exact unit-normalized vector already stored at
            # index time, so nothing needs to be re-encoded later.
            chunk["embedding"] = index.reconstruct(int(idx))
            scored.append((score, chunk))

    # Sort by adjusted score (descending -- higher similarity first) and return top_k
    scored.sort(key=lambda x: x[0], reverse=True)
    results = [item[1] for item in scored[:top_k]]

    return results
