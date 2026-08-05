from fastapi import APIRouter, Body, HTTPException, Query
import pickle
import logging
import time
from pydantic import BaseModel
from typing import Literal
import os
from core.classifier import classify_prompt
from core.retriever import retrieve_relevant_chunks
from core.clustering import cluster_chunks
from core.graph_builder import project_chunks_and_centroids, compute_edges, compute_directed_edges
from core.explainer import summarize_concept
from core.embedding import (
    load_index_from_supabase_if_needed,
    IndexNotFoundError,
)

logger = logging.getLogger(__name__)
router = APIRouter()

META_PATH = "vectorstore/meta.pkl"

class QueryInput(BaseModel):
    user_id: str
    user_query: str
    intent: Literal["auto", "code_to_doc", "doc_to_code"]

@router.post("/graph-data")
async def generate_graph(data: QueryInput):
    user_id = data.user_id
    user_query = data.user_query
    intent = data.intent

    t_start = time.perf_counter()

    try:
        if intent == "auto":
            intent = classify_prompt(user_query)
        top_k = 15
        index_path, meta_path = load_index_from_supabase_if_needed(user_id)
        t_loaded = time.perf_counter()
        retrieved = retrieve_relevant_chunks(user_query, intent, top_k, index_path, meta_path)
        t_retrieved = time.perf_counter()
    except IndexNotFoundError:
        # Expected, common case: user hasn't uploaded anything yet for this
        # session. Typed 404 so the frontend can show an inline message
        # instead of a generic failure.
        raise HTTPException(
            status_code=404,
            detail="No indexed content found for this user. Upload a file or paste text first.",
        )
    except RuntimeError as e:
        # retrieve_relevant_chunks' own "not found" guard — defensive, since
        # load_index_from_supabase_if_needed should already have raised above.
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"/graph-data failed while loading/retrieving for {user_id}: {e}")
        raise HTTPException(status_code=503, detail="Could not load your index. Please try again.")

    # Note: no cleanup_user_vectorstore() call here anymore. It used to run
    # (and, when SUPABASE_ENABLED, re-download) on every single query — see
    # PLAN.md Phase 3. The index is small, local-disk state that's cheap to
    # keep around; there's no per-query reason to delete it.
    concepts = cluster_chunks(retrieved, min_cluster_size=2)
    t_clustered = time.perf_counter()
    layout = project_chunks_and_centroids(concepts)
    t_projected = time.perf_counter()
    edges = compute_edges(concepts, top_n=3)
    directed = compute_directed_edges(concepts)
    t_end = time.perf_counter()

    logger.info(
        "graph-data timing for %s: load=%.3fs retrieve=%.3fs cluster=%.3fs "
        "project=%.3fs edges=%.3fs total=%.3fs",
        user_id,
        t_loaded - t_start,
        t_retrieved - t_loaded,
        t_clustered - t_retrieved,
        t_projected - t_clustered,
        t_end - t_projected,
        t_end - t_start,
    )

    return {
        "intent": intent,
        "num_concepts": len(concepts),
        "concepts": [
            {
                "concept_id": c["concept_id"],
                "label": c["label"],
                "doc_type_distribution": get_doc_type_distribution(c["chunks"]),
                "num_chunks": len(c["chunks"])
            } for c in concepts
        ],
        "layout": layout,
        "edges": edges,
        "directed_edges": directed
    }

def get_doc_type_distribution(chunks):
    from collections import Counter
    return dict(Counter(c["doc_type"] for c in chunks))

# @router.post("/explain-node")
# async def explain_node(
#     chunks: list = Body(...),
#     label: list[str] = Body(default=[])
# ):
#     explanation = summarize_concept(chunks)
#     return {
#         "label": label,
#         "explanation": explanation
#     }

@router.post("/concept-summary")
async def get_concept_summary(
    concept_id: str = Body(...),
    chunks: list = Body(...),
    label: list[str] = Body(default=[])
):
    explanation = summarize_concept(chunks, concept_id=concept_id)
    return {
        "concept_id": concept_id,
        "label": label,
        "explanation": explanation
    }

# @router.post("/refresh-summary")
# async def refresh_concept_summary(
#     concept_id: str = Body(...),
#     chunks: list = Body(...),
#     label: list[str] = Body(default=[])
# ):
#     explanation = summarize_concept(chunks, label, concept_id=concept_id, force=True)
#     return {
#         "concept_id": concept_id,
#         "label": label,
#         "explanation": explanation
#     }

@router.get("/file-summary")
async def file_summary(user_id: str = Query(...)):
    try:
        _, meta_path = load_index_from_supabase_if_needed(user_id)
    except Exception as e:
        return {
            "total_unique_files": 0,
            "code_files_count": 0,
            "doc_files_count": 0
        }

    if not os.path.exists(meta_path):
        return {
            "total_unique_files": 0,
            "code_files_count": 0,
            "doc_files_count": 0
        }

    with open(meta_path, "rb") as f:
        metadata = pickle.load(f)

    unique_sources = set()
    code_files = set()
    doc_files = set()

    for chunk in metadata:
        source = chunk.get("source")
        doc_type = chunk.get("doc_type")
        if source:
            unique_sources.add(source)

            if doc_type == "code":
                code_files.add(source)
            else:
                # Everything the chunker emits that isn't code is documentation:
                # "pdf", "readme", and "text" (the doc_type process_plaintext
                # assigns, e.g. pasted content or a doc sent through
                # /upload-text). The previous condition also required the
                # source to end in .pdf/.md, so a README indexed via
                # /upload-text -- doc_type "text", source "README.md" -- was
                # counted in the total but in neither column, and the UI showed
                # "12 files / 11 code / 0 documentation".
                doc_files.add(source)

    return {
        "total_unique_files": len(unique_sources),
        "code_files_count": len(code_files),
        "doc_files_count": len(doc_files)
    }

@router.get("/keep-alive")
async def health_check():
    return {"status": "ok"}