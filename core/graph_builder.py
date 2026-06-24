import numpy as np
import math
import umap
from typing import List, Dict
from sklearn.metrics.pairwise import cosine_similarity

def compute_centroid(vectors):
    return np.mean(vectors, axis=0)

def generate_equispaced_coords(n: int, radius: float = 1.0) -> List[List[float]]:
    """Generate equispaced (x, y) points on a circle."""
    if n == 1:
        return [[0.0, 0.0]]
    angle_step = 2 * math.pi / n
    return [
        [radius * math.cos(i * angle_step), radius * math.sin(i * angle_step)]
        for i in range(n)
    ]

def project_chunks_and_centroids(concepts: List[Dict]) -> Dict:
    all_chunk_embeddings = []
    all_chunk_info = []
    centroid_embeddings = []
    centroid_info = []

    for concept in concepts:
        concept_id = concept["concept_id"]
        chunks = concept["chunks"]
        embeddings = concept.get("embeddings")

        if embeddings is None:
            continue

        all_chunk_embeddings.extend(embeddings)
        all_chunk_info.extend([
            {
                "concept_id": concept_id,
                "type": "chunk",
                "chunk_index": i,
                "chunk_meta": chunks[i]
            } for i in range(len(chunks))
        ])

        centroid = compute_centroid(embeddings)
        centroid_embeddings.append(centroid)
        centroid_info.append({
            "concept_id": concept_id,
            "type": "centroid"
        })

    if not all_chunk_embeddings and not centroid_embeddings:
        return {
            "chunks": [],
            "centroids": []
        }

    try:
        all_embeddings = np.vstack(all_chunk_embeddings + centroid_embeddings)

        num_points = len(all_embeddings)
        if num_points < 3:
            raise ValueError("Too few points for UMAP projection")

        n_neighbors = max(5, min(50, int(np.log2(num_points) * 2)))

        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=n_neighbors,
            n_jobs=-1,
            low_memory=True
        )

        projections = reducer.fit_transform(all_embeddings)

        chunk_proj = projections[:len(all_chunk_embeddings)]
        centroid_proj = projections[len(all_chunk_embeddings):]

    except Exception as e:
        print(f"[WARNING] UMAP projection failed: {e}")
        chunk_proj = np.array(generate_equispaced_coords(len(all_chunk_embeddings)))

        # Build a mapping from concept_id to list of chunk coordinates
        from collections import defaultdict
        concept_coords = defaultdict(list)
        for info, pt in zip(all_chunk_info, chunk_proj):
            concept_coords[info["concept_id"]].append(pt)

        # Compute centroid positions from chunk coordinates
        centroid_proj = []
        for c_info in centroid_info:
            coords = concept_coords.get(c_info["concept_id"], [])
            if coords:
                centroid_xy = np.mean(coords, axis=0)
            else:
                centroid_xy = np.array([0.0, 0.0])
            centroid_proj.append(centroid_xy)

    # Combine outputs
    chunk_points = [
        {**info, "x": float(pt[0]), "y": float(pt[1])}
        for info, pt in zip(all_chunk_info, chunk_proj)
    ]

    centroid_points = [
        {**info, "x": float(pt[0]), "y": float(pt[1])}
        for info, pt in zip(centroid_info, centroid_proj)
    ]

    return {
        "chunks": chunk_points,
        "centroids": centroid_points
    }

def compute_edges(concepts, top_n=3, similarity_threshold=0.2):
    centroids = []
    id_map = []

    for c in concepts:
        emb = np.mean(c["embeddings"], axis=0)
        centroids.append(emb)
        id_map.append(c["concept_id"])
    if not centroids:
        return []
    centroids = np.vstack(centroids)
    sim_matrix = cosine_similarity(centroids)
    # print(sim_matrix)
    edges = set()

    for i in range(len(centroids)):
        sims = sim_matrix[i]
        ranked = sorted(
            [(j, sims[j]) for j in range(len(centroids)) if j != i],
            key=lambda x: x[1],
            reverse=True
        )

        count = 0
        for j, score in ranked:
            if score < similarity_threshold:
                break
            a, b = sorted([id_map[i], id_map[j]])
            if (a, b) not in edges:
                edges.add((a, b, float(score)))
                count += 1
            if count >= top_n:
                break

    return [{"source": a, "target": b, "weight": w} for (a, b, w) in edges]

def compute_directed_edges(concepts, threshold=0):
    """
    Compute directed edges between concepts using detailed chunk positional info.
    Ensures only one direction between any two concepts: earlier -> later.
    """
    edges = []
    if not concepts:
        return []

    def get_earliest_position(concept, source):
        positions = []
        for chunk in concept["chunks"]:
            if chunk["source"] != source:
                continue

            if chunk["doc_type"] == "code":
                positions.append(chunk.get("index", 0))
            elif chunk["doc_type"] == "pdf":
                page = chunk.get("page", 0)
                idx = chunk.get("index", 0)
                positions.append(page * 1000 + idx)
            else:  # text/readme/plaintext
                positions.append(chunk.get("index", 0))

        return min(positions) if positions else None

    processed_pairs = set()

    for i, concept_a in enumerate(concepts):
        for j, concept_b in enumerate(concepts):
            if i == j:
                continue

            pair_key = tuple(sorted([concept_a["concept_id"], concept_b["concept_id"]]))
            if pair_key in processed_pairs:
                continue  # already decided direction for this pair

            sources_a = {c["source"] for c in concept_a["chunks"]}
            sources_b = {c["source"] for c in concept_b["chunks"]}
            common_sources = sources_a & sources_b

            chosen_edge = None

            for source in common_sources:
                pos_a = get_earliest_position(concept_a, source)
                pos_b = get_earliest_position(concept_b, source)

                if pos_a is None or pos_b is None:
                    continue

                if abs(pos_a - pos_b) > threshold:
                    if pos_a < pos_b:
                        chosen_edge = {
                            "source": concept_a["concept_id"],
                            "target": concept_b["concept_id"],
                            "source_file": source,
                            "weight": round(pos_b - pos_a, 2)
                        }
                    else:
                        chosen_edge = {
                            "source": concept_b["concept_id"],
                            "target": concept_a["concept_id"],
                            "source_file": source,
                            "weight": round(pos_a - pos_b, 2)
                        }
                    break  # once we have a temporal order, stop checking more sources

            if chosen_edge:
                edges.append(chosen_edge)
                processed_pairs.add(pair_key)

    return edges
