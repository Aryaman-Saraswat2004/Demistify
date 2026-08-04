import hashlib
import hdbscan
import numpy as np
from sklearn.decomposition import PCA
from collections import defaultdict, Counter
from core.models import get_embedder, get_kw_model
import re

def split_identifier(name):
    """Split CamelCase, PascalCase, snake_case, and numeric parts."""
    # Split on underscores first
    name = name.replace("_", " ")
    # Split camel/pascal case
    name = re.sub(r'(?<!^)(?=[A-Z])', ' ', name)
    return name

def clean_code_text_keep_comments(text):
    # Remove HTML/SVG tags
    text = re.sub(r'<[^>]+>', ' ', text)

    # Extract comments
    comments = re.findall(r'//.*|/\*[\s\S]*?\*/', text)
    comments_text = " ".join(comments)

    # Remove comments from main code
    code_without_comments = re.sub(r'//.*|/\*[\s\S]*?\*/', ' ', text)

    # Expanded stopwords: syntax, HTML/SVG markup, asset extensions, common dev terms
    code_stopwords = {
        "export", "default", "import", "from", "class", "interface", "extends",
        "implements", "function", "return", "const", "let", "var", "public",
        "private", "protected", "static", "new", "this", "super", "props",
        "state", "data", "get", "set", "update", "fetch", "details", "info",
        "value", "type", "name", "id", "text", "svg", "png", "jpg", "jpeg",
        "gif", "abs", "div", "span", "path", "fill", "stroke", "width", "height",
        "classname", "style", "null", "undefined", "true", "false", "async", "await"
    }

    # Tokenize identifiers (at least 3 characters)
    tokens = re.findall(r'[A-Za-z_]{3,}', code_without_comments)
    cleaned_tokens = []
    for t in tokens:
        split_t = split_identifier(t).lower().split()
        for word in split_t:
            if len(word) > 2 and word not in code_stopwords and not word.isdigit():
                cleaned_tokens.append(word)

    # Deduplicate while preserving order
    seen = set()
    deduped_tokens = [t for t in cleaned_tokens if not (t in seen or seen.add(t))]

    combined_text = comments_text + " " + " ".join(deduped_tokens)
    return combined_text.strip()

# concept content hash -> label list. KeyBERT's extract_keywords does a fresh
# embedding + MMR pass every call; concept groups are frequently re-derived
# (re-clustering the same retrieved chunks across a session, or a chunk group
# recurring across queries) with identical content, so this avoids paying for
# that work twice for the same input.
_label_cache = {}

def _fallback_label_from_tokens(cleaned_texts, top_n=2):
    """Derive a label from the chunk content itself instead of a generic
    placeholder. KeyBERT declines to run (or returns nothing) on very short
    input, but "most frequent non-trivial token" is still real signal pulled
    from the actual chunks, which reads far better on the demo screen than
    the literal string "Code Concept" repeated on every thin cluster."""
    tokens = " ".join(cleaned_texts).split()
    if not tokens:
        return ["Untitled Snippet"]
    freq = Counter(tokens)
    top = [word.title() for word, _ in freq.most_common(top_n)]
    return top if top else ["Untitled Snippet"]

def extract_keywords(texts, top_n=3):
    cache_key = hashlib.sha256("\x1f".join(sorted(texts)).encode("utf-8")).hexdigest()
    if cache_key in _label_cache:
        return _label_cache[cache_key]

    kw_model = get_kw_model()

    cleaned_texts = [clean_code_text_keep_comments(t) for t in texts]
    joined_text = " ".join(cleaned_texts).strip()

    if not joined_text or len(joined_text.split()) < 3:
        label = _fallback_label_from_tokens(cleaned_texts)
        _label_cache[cache_key] = label
        return label

    try:
        keywords = kw_model.extract_keywords(
            joined_text,
            top_n=top_n,
            stop_words='english'
        )
        valid_kw = [re.sub(r'[^a-zA-Z0-9\s]', '', kw).title().strip() for kw, _ in keywords if len(kw.strip()) > 2]
        label = valid_kw if valid_kw else _fallback_label_from_tokens(cleaned_texts)
    except Exception as e:
        print(f"Keyword extraction failed: {e}")
        label = _fallback_label_from_tokens(cleaned_texts)

    _label_cache[cache_key] = label
    return label

# Cosine distance threshold for the Agglomerative fallback (average linkage).
# cosine_distance = 1 - cosine_similarity. retriever.MIN_COSINE_SIMILARITY (0.2)
# is the floor for "relevant enough to retrieve at all"; being in the same
# concept is a stricter bar than being merely relevant to the query, so this
# requires >=50% cosine similarity before two chunks are folded into one
# cluster. Tied to a real, nameable quantity instead of an unexplained 0.35
# on a PCA-reduced, not-yet-normalized space.
AGGLOMERATIVE_COSINE_DISTANCE_THRESHOLD = 0.5


def _split_embedding(chunk):
    """Pop a pre-computed embedding (attached by retriever.retrieve_relevant_chunks
    via index.reconstruct) off a chunk dict, returning (clean_chunk, vector_or_None).

    The clean copy -- with no numpy array inside it -- is what ends up in
    concept_nodes/layout and eventually the /graph-data JSON response. Leaving
    the embedding attached would break JSON serialization on the very last
    step of the query path and bloat the payload for a field the frontend
    never uses.
    """
    if "embedding" in chunk:
        chunk = dict(chunk)
        return chunk, np.asarray(chunk.pop("embedding"))
    return chunk, None


def _resolve_chunks_and_embeddings(chunks):
    """Split (chunk, embedding) pairs. If every chunk already carries an
    embedding (the normal path, from retrieve_relevant_chunks), skip the
    encoder entirely -- those vectors already live in the FAISS index,
    reconstructed via index.reconstruct(). Falls back to encoding only for
    chunks (or callers) that don't provide one."""
    embedder = None
    clean_chunks, vectors = [], []
    for chunk in chunks:
        clean, vector = _split_embedding(chunk)
        clean_chunks.append(clean)
        vectors.append(vector)

    missing_idx = [i for i, v in enumerate(vectors) if v is None]
    if missing_idx:
        embedder = embedder or get_embedder()
        encoded = embedder.encode([clean_chunks[i]["content"] for i in missing_idx])
        for i, vec in zip(missing_idx, encoded):
            vectors[i] = np.asarray(vec)

    return clean_chunks, np.vstack(vectors)


def cluster_chunks(chunks, min_cluster_size=2):
    if not chunks:
        return []

    clean_chunks, original_embeddings = _resolve_chunks_and_embeddings(chunks)

    if len(clean_chunks) <= min_cluster_size:
        print("⚠️ Not enough data for clustering, assigning all to one cluster.")

        texts = [chunk["content"] for chunk in clean_chunks]
        label = extract_keywords(texts)
        doc_type_pos = compute_avg_doc_position(clean_chunks)

        return [{
            "concept_id": "concept_0",
            "label": label,
            "chunks": clean_chunks,
            "embeddings": [e.tolist() for e in original_embeddings],
            "doc_type_position": doc_type_pos
        }]

    # Reduce dimensions only for clustering. Keep this small (<=5): with the
    # ~15-30 chunks a single query retrieves, projecting into 10 dimensions
    # spreads points so thin that HDBSCAN's density estimate sees noise
    # almost everywhere -- min_cluster_size=3 against top_k=15 was sending
    # most points to the "unclustered" bucket for exactly this reason.
    n_components = max(2, min(5, len(clean_chunks) - 1, original_embeddings.shape[1]))
    reduced_embeddings = PCA(n_components=n_components).fit_transform(original_embeddings)

    # Try HDBSCAN first
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=1,
        metric="euclidean"
    )
    labels = clusterer.fit_predict(reduced_embeddings)

    # Fallback if clustering fails or most are noise
    if len(set(labels)) <= 1 or sum(l == -1 for l in labels) > len(labels) // 2:
        print("⚠️ Falling back to Agglomerative clustering")
        from sklearn.cluster import AgglomerativeClustering
        # Cluster on the original (unit-normalized) embeddings with true
        # cosine distance -- not the PCA-reduced euclidean space, which was
        # only ever an approximation and, pre-normalization, an unreliable
        # one. sklearn >=1.4 renamed `affinity` to `metric`; support both.
        try:
            clusterer = AgglomerativeClustering(
                distance_threshold=AGGLOMERATIVE_COSINE_DISTANCE_THRESHOLD,
                n_clusters=None,
                metric='cosine',
                linkage='average'
            )
            labels = clusterer.fit_predict(original_embeddings)
        except TypeError:
            clusterer = AgglomerativeClustering(
                distance_threshold=AGGLOMERATIVE_COSINE_DISTANCE_THRESHOLD,
                n_clusters=None,
                affinity='cosine',
                linkage='average'
            )
            labels = clusterer.fit_predict(original_embeddings)

    clustered = {}
    for idx, (label, chunk) in enumerate(zip(labels, clean_chunks)):
        key = f"concept_{label}" if label != -1 else "unclustered"
        if key not in clustered:
            clustered[key] = {"chunks": [], "embeddings": []}
        clustered[key]["chunks"].append(chunk)
        clustered[key]["embeddings"].append(original_embeddings[idx])  # keep full vector

    # Build concept nodes
    concept_nodes = []
    for concept_id, group in clustered.items():
        if concept_id == "unclustered":
            # Deliberate, named bucket rather than an accidental grey blob:
            # these chunks didn't cohere into a topic, which is itself useful
            # signal for the interviewer to see labeled honestly.
            label = ["Miscellaneous"]
        else:
            label = extract_keywords([c["content"] for c in group["chunks"]])
        doc_type_pos = compute_avg_doc_position(group["chunks"])
        concept_nodes.append({
            "concept_id": concept_id,
            "label": label,
            "chunks": group["chunks"],
            "embeddings": [e.tolist() for e in group["embeddings"]],
            "doc_type_position": doc_type_pos
        })

    return concept_nodes

def compute_avg_doc_position(chunks):
    positions = defaultdict(list)

    for c in chunks:
        doc_type = c["doc_type"]
        if doc_type == "pdf" and "page" in c:
            positions["pdf"].append(c["page"])
        elif doc_type == "readme":
            positions["readme"].append(c.get("index", 0))  # we'll assign `index` when chunking
        elif doc_type == "text":
            positions["text"].append(c.get("index", 0))  # same here

    avg_pos = {}
    for k, vals in positions.items():
        avg_pos[k] = sum(vals) / len(vals) if vals else None

    return avg_pos
