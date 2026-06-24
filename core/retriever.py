from sentence_transformers import SentenceTransformer
import faiss
import pickle
import numpy as np
import os
from core.models import get_embedder


INDEX_PATH = "vectorstore/index.faiss"
META_PATH = "vectorstore/meta.pkl"

def retrieve_relevant_chunks(query: str, intent: str, top_k: int = 30, index_path=INDEX_PATH, meta_path=META_PATH):
    if not os.path.exists(index_path) or not os.path.exists(meta_path):
        raise RuntimeError("Index or metadata not found.")
    
    model = get_embedder()
    query_emb = model.encode([query]).astype("float32")
    index = faiss.read_index(index_path)

    distances, indices = index.search(query_emb, top_k * 2)  # get extra results for filtering

    with open(meta_path, "rb") as f:
        metadata = pickle.load(f)

    # Score boost based on intent
    intent_weights = {
        "code_to_doc": {"pdf": 2.0, "text": 2.0, "readme": 1.5, "code": 1.0},
        "doc_to_code": {"code": 2.0, "readme": 1.0, "pdf": 1.0, "text": 1.0}
    }

    weights = intent_weights.get(intent, {})
    scored = []

    for dist, idx in zip(distances[0], indices[0]):
        if 0 <= idx < len(metadata):
            if(dist>1.8):
                continue
            chunk = metadata[idx]
            doc_type = chunk.get("doc_type", "")
            boost = weights.get(doc_type, 1.0)
            score = float(dist) / boost  # lower distance is better
            scored.append((score, chunk))

    # Sort by adjusted score and return top_k
    scored.sort(key=lambda x: x[0])
    results = [item[1] for item in scored[:top_k]]

    return results
