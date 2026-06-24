import hdbscan
from sklearn.decomposition import PCA
from collections import defaultdict
from core.models import get_embedder, get_kw_model, get_vectorizer
import re

def split_camel_pascal(name):
    """Split CamelCase or PascalCase into separate words."""
    return re.sub(r'(?<!^)(?=[A-Z])', ' ', name)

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

def extract_keywords(texts, top_n=3):
    kw_model = get_kw_model()
    vectorizer = get_vectorizer()

    cleaned_texts = [clean_code_text_keep_comments(t) for t in texts]
    joined_text = " ".join(cleaned_texts).strip()

    if not joined_text or len(joined_text.split()) < 3:
        return ["Code Structure"]

    try:
        keywords = kw_model.extract_keywords(
            joined_text,
            vectorizer=vectorizer,
            top_n=top_n,
            stop_words='english'
        )
        valid_kw = [re.sub(r'[^a-zA-Z0-9\s]', '', kw).title().strip() for kw, _ in keywords if len(kw.strip()) > 2]
        return valid_kw if valid_kw else ["Code Concept"]
    except Exception as e:
        print(f"Keyword extraction failed: {e}")
        return ["Code Concept"]

def cluster_chunks(chunks, min_cluster_size=2):
    embedder = get_embedder()
    if not chunks:
        return []

    if len(chunks) <= min_cluster_size:
        print("⚠️ Not enough data for clustering, assigning all to one cluster.")

        texts = [chunk["content"] for chunk in chunks]
        original_embeddings = embedder.encode(texts)

        label = extract_keywords(texts)
        doc_type_pos = compute_avg_doc_position(chunks)

        return [{
            "concept_id": "concept_0",
            "label": label,
            "chunks": chunks,
            "embeddings": [e.tolist() for e in original_embeddings],
            "doc_type_position": doc_type_pos
        }]

    texts = [chunk["content"] for chunk in chunks]
    original_embeddings = embedder.encode(texts)

    # Reduce dimensions only for clustering
    n_components = min(10, len(chunks), len(original_embeddings[0]))  # 10 max or fewer if needed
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
        #n_clusters = min(2, len(chunks))  # try 2–5 clusters
        # clusterer = AgglomerativeClustering(n_clusters=n_clusters, affinity='cosine', linkage='average')
        clusterer = AgglomerativeClustering(
    distance_threshold=0.35,
    n_clusters=None,  # Let it decide based on threshold, merging stops when clusters are all >threshold distance apart
    # affinity='cosine',
    linkage='average'
)
        labels = clusterer.fit_predict(reduced_embeddings)

    clustered = {}
    for idx, (label, chunk) in enumerate(zip(labels, chunks)):
        key = f"concept_{label}" if label != -1 else "unclustered"
        if key not in clustered:
            clustered[key] = {"chunks": [], "embeddings": []}
        clustered[key]["chunks"].append(chunk)
        clustered[key]["embeddings"].append(original_embeddings[idx])  # keep full vector

    # Build concept nodes
    concept_nodes = []
    for concept_id, group in clustered.items():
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
