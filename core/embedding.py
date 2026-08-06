import faiss
import numpy as np
import uuid
import pickle
import os
import shutil
import logging
from core.supabase import supabase, SUPABASE_ENABLED
from core.models import get_embedder
from filelock import FileLock

logger = logging.getLogger(__name__)

# Path to save index and metadata
INDEX_PATH = "vectorstore/index.faiss"
META_PATH = "vectorstore/meta.pkl"

# Create directory if missing
os.makedirs("vectorstore", exist_ok=True)

def embed_chunks(chunks):
    if not chunks:
        return []
    model = get_embedder()
    texts = [chunk["content"] for chunk in chunks]
    # batch_size is clamped inside the embedder (core/models.py) -- the value
    # here is an upper bound, not a request. Left large so a machine with room
    # can use it; the deployed 512 MB instance will quietly cap it.
    embeddings = model.encode(texts, batch_size=256, show_progress_bar=False)
    return np.asarray(embeddings, dtype="float32")

def build_or_update_index(embeddings, chunks, user_id: str):
    # Validate embeddings
    if embeddings is None or len(embeddings) == 0:
        return 0, None, None

    embeddings = np.array(embeddings).astype("float32")
    # BGE is trained for cosine similarity. Normalize once here, at storage
    # time, so every vector that ever comes back out of the index (via
    # search() or reconstruct()) is already unit-length -- callers never have
    # to remember to normalize themselves. Paired with IndexFlatIP below,
    # inner product on unit vectors == cosine similarity.
    faiss.normalize_L2(embeddings)

    # Prepare user-specific paths
    user_dir = os.path.join("vectorstore", user_id)
    os.makedirs(user_dir, exist_ok=True)
    index_path = os.path.join(user_dir, "index.faiss")
    meta_path = os.path.join(user_dir, "meta.pkl")
    lock_path = os.path.join(user_dir, "index.lock")

    # File lock to avoid concurrent writes
    with FileLock(lock_path):
        # Load or create index
        if os.path.exists(index_path) and os.path.getsize(index_path) > 0:
            try:
                index = faiss.read_index(index_path)
            except Exception:
                print(f"[WARN] Corrupted FAISS index for {user_id}, creating new one.")
                index = faiss.IndexFlatIP(embeddings.shape[1])
                metadata = []
            else:
                # Load metadata safely
                if os.path.exists(meta_path) and os.path.getsize(meta_path) > 0:
                    try:
                        with open(meta_path, "rb") as f:
                            metadata = pickle.load(f)
                    except Exception:
                        print(f"[WARN] Metadata file corrupted for {user_id}, starting fresh.")
                        metadata = []
                else:
                    metadata = []
        else:
            index = faiss.IndexFlatIP(embeddings.shape[1])
            metadata = []

        # Add new chunks and embeddings
        ids = [str(uuid.uuid4()) for _ in range(len(embeddings))]
        for i, chunk in enumerate(chunks):
            metadata.append({
                "id": ids[i],
                **chunk
            })

        index.add(embeddings)

        # Save updated index and metadata atomically
        faiss.write_index(index, index_path)
        with open(meta_path, "wb") as f:
            pickle.dump(metadata, f)

    return len(embeddings), index_path, meta_path


class IndexNotFoundError(Exception):
    """Raised when no index exists for a user, locally or (if enabled) remotely.

    A typed exception so callers (routers) can return a clean 404 instead of
    letting a raw network/IO error bubble up as an opaque 500.
    """


def clear_vectorstore(user_id: str):
    # Local deletion
    local_path = os.path.join("vectorstore", user_id)
    if os.path.exists(local_path):
        shutil.rmtree(local_path)

    if not SUPABASE_ENABLED:
        return True

    # Supabase deletion (optional if remote storage used)
    bucket = supabase.storage.from_("faiss-indexes")
    paths_to_delete = [f"{user_id}/index.faiss", f"{user_id}/meta.pkl"]
    try:
        # Remove only existing files in Supabase
        bucket.remove(paths_to_delete)
        return True
    except Exception as e:
        logger.error(f"Supabase deletion failed for {user_id}: {e}")
        return False

def load_index_from_supabase_if_needed(user_id: str):
    user_dir = f"vectorstore/{user_id}"
    index_path = os.path.join(user_dir, "index.faiss")
    meta_path = os.path.join(user_dir, "meta.pkl")

    # If both files exist, skip download
    if os.path.exists(index_path) and os.path.exists(meta_path):
        return index_path, meta_path

    if not SUPABASE_ENABLED:
        # Local mode: there is nowhere else to look. Fail clearly instead of
        # trying to reach a Supabase client that doesn't exist.
        raise IndexNotFoundError(
            f"No index found for user '{user_id}'. Upload content first."
        )

    os.makedirs(user_dir, exist_ok=True)
    bucket = supabase.storage.from_("faiss-indexes")

    try:
        # Download from Supabase
        index_bytes = bucket.download(f"{user_id}/index.faiss")
        meta_bytes = bucket.download(f"{user_id}/meta.pkl")
    except Exception as e:
        raise IndexNotFoundError(
            f"No index found for user '{user_id}' locally or in Supabase."
        ) from e

    with open(index_path, "wb") as f:
        f.write(index_bytes)

    with open(meta_path, "wb") as f:
        f.write(meta_bytes)

    return index_path, meta_path

def save_index_to_supabase(user_id: str, index_path: str, meta_path: str):
    if not SUPABASE_ENABLED:
        return

    folder = f"{user_id}/"
    bucket = supabase.storage.from_("faiss-indexes")

    #Uses HTTP PUT Request, Modifies or creates if not present
    with open(index_path, "rb") as index_file:
        bucket.update(folder + "index.faiss", index_file, {"content-type": "application/octet-stream"})

    with open(meta_path, "rb") as meta_file:
        bucket.update(folder + "meta.pkl", meta_file, {"content-type": "application/octet-stream"})

def cleanup_user_vectorstore(user_id: str):
    path = f"vectorstore/{user_id}"
    if os.path.exists(path):
        shutil.rmtree(path)
