from sentence_transformers import SentenceTransformer
import faiss
import pickle
import numpy as np
import os
from core.models import get_embedder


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

    model = get_embedder()
    query_emb = model.encode([BGE_QUERY_PREFIX + query]).astype("float32")
    faiss.normalize_L2(query_emb)
    index = faiss.read_index(index_path)

    similarities, indices = index.search(query_emb, top_k * 2)  # get extra results for filtering

    with open(meta_path, "rb") as f:
        metadata = pickle.load(f)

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
