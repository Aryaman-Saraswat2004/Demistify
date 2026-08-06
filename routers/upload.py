import logging
import os

from fastapi import APIRouter, UploadFile, File, HTTPException, Form, BackgroundTasks
from pydantic import BaseModel
from core.chunker import process_pdf, process_code_zip, process_markdown, process_plaintext
from core.embedding import embed_chunks, build_or_update_index, save_index_to_supabase
from core.embedding import clear_vectorstore

logger = logging.getLogger(__name__)
router = APIRouter()

# Hard ceiling on an upload.
#
# This is not a nicety. `/upload` materializes the whole file in memory before
# it can look at it, on top of the ~300 MB the app already holds. A 368 MB ZIP
# was uploaded to a 512 MB instance and the kernel OOM-killed the process
# mid-request: the service restarted, the ephemeral disk was wiped, and the
# frontend sat on "Uploading..." forever because the server that owed it a
# response no longer existed.
#
# Refusing early and clearly is strictly better than dying. Sized so that the
# file plus the app stays well inside the instance; raise MAX_UPLOAD_MB if the
# service is ever moved somewhere with real memory.
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

_READ_CHUNK = 1024 * 1024


async def _read_within_limit(file: UploadFile) -> bytes:
    """Read an upload, aborting as soon as it exceeds the cap.

    Deliberately incremental rather than `await file.read()`: the point is to
    stop at the limit instead of allocating the entire body first and only
    then discovering it was too big -- by which time the damage is done.
    """
    parts: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(_READ_CHUNK)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            logger.warning(
                "Rejected upload %r: exceeded %d MB limit", file.filename, MAX_UPLOAD_MB
            )
            raise HTTPException(
                status_code=413,
                detail=(
                    f"'{file.filename}' is larger than the {MAX_UPLOAD_MB} MB limit. "
                    "This instance has 512 MB of memory and indexing runs on 0.1 vCPU, "
                    "so a large archive cannot be processed here. Try a smaller ZIP "
                    "(source only, no node_modules / venv / build output / media)."
                ),
            )
        parts.append(chunk)
    return b"".join(parts)


def _rss_mb() -> float:
    """Resident set size in MB, or -1 where /proc isn't available (macOS)."""
    try:
        with open("/proc/self/status") as f:
            return int(f.read().split("VmRSS:")[1].split()[0]) / 1024
    except Exception:
        return -1.0


def _process_and_index(chunks: list, user_id: str):
    """Background worker: embed chunks, build FAISS index, upload to Supabase.

    Instrumented deliberately. Indexing has twice been SIGKILLed by the OOM
    killer on the 512 MB instance, and a background task that dies takes its
    traceback with it -- the only evidence left is 'exited with status 137' in
    the platform's event feed, which says nothing about where the memory went.
    These log lines are what makes the next failure diagnosable.
    """
    if not chunks:
        return
    try:
        logger.info("[BG] start: %d chunks for %s, rss=%.0f MB",
                    len(chunks), user_id, _rss_mb())

        # Drop cached indexes before embedding. The retriever keeps parsed
        # FAISS indexes in memory for query speed; during an upload that is
        # dead weight competing for the same budget, and build_or_update_index
        # is about to read the index off disk again anyway.
        try:
            from core.retriever import drop_index_cache
            drop_index_cache()
        except Exception:
            pass

        # Hand back everything that can be handed back before the memory-hungry
        # step. Measured on the deployed instance, RSS at the start of indexing
        # was already 322 MB of a 512 MB budget, so the headroom this reclaims
        # is a meaningful fraction of what's left.
        import gc
        gc.collect()
        try:
            from core.models import _release_freed_memory
            _release_freed_memory()
        except Exception:
            pass
        logger.info("[BG] after reclaim, rss=%.0f MB", _rss_mb())

        embeddings = embed_chunks(chunks)
        logger.info("[BG] embedded, rss=%.0f MB", _rss_mb())

        count, index_path, meta_path = build_or_update_index(embeddings, chunks, user_id)
        del embeddings
        logger.info("[BG] index built (%d vectors), rss=%.0f MB", count, _rss_mb())

        if index_path and meta_path:
            save_index_to_supabase(user_id, index_path, meta_path)
        logger.info("[BG] done: indexed %d chunks for %s, rss=%.0f MB",
                    count, user_id, _rss_mb())
    except Exception as e:
        logger.exception("[BG ERROR] Indexing failed for user %s: %s", user_id, e)


@router.post("/upload")
async def upload_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    user_id: str = Form(...),
):
    filename = file.filename.lower()
    content = await _read_within_limit(file)

    # Parsing runs synchronously, on the request path (only the embed+index
    # step below is backgrounded) -- so an unhandled exception here doesn't
    # just fail one background job, it 500s the request outright. A single
    # malformed file (e.g. a non-UTF-8 .py file, or a .md file that isn't
    # valid UTF-8 either) previously took the whole upload down with it.
    try:
        if filename.endswith(".pdf"):
            chunks = process_pdf(content, source=filename)
        elif filename.endswith(".zip"):
            chunks = process_code_zip(content, source=filename)
        elif filename.endswith(".md"):
            chunks = process_markdown(content.decode("utf-8", errors="ignore"), source=filename)
        else:
            raise HTTPException(status_code=400, detail="Unsupported file format.")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse '{file.filename}': {e}")

    # Enqueue heavy processing — return instantly
    background_tasks.add_task(_process_and_index, chunks, user_id)

    return {
        "status": "queued",
        "user_id": user_id,
        "num_chunks": len(chunks),
        "message": f"Indexing {len(chunks)} chunks in the background. Your index will be ready shortly.",
    }


class TextUpload(BaseModel):
    user_id: str
    text: str
    label: str = "pasted_text"


@router.post("/upload-text")
async def upload_text(data: TextUpload, background_tasks: BackgroundTasks):
    chunks = process_plaintext(data.text, source=data.label)

    # Enqueue heavy processing — return instantly
    background_tasks.add_task(_process_and_index, chunks, data.user_id)

    return {
        "status": "queued",
        "user_id": data.user_id,
        "num_chunks": len(chunks),
        "message": f"Indexing {len(chunks)} chunks in the background. Your index will be ready shortly.",
    }


class RefreshIndexRequest(BaseModel):
    user_id: str


@router.post("/refresh-index")
async def refresh_index(payload: RefreshIndexRequest):
    resp = clear_vectorstore(payload.user_id)
    if resp:
        return {"message": f"Index for user '{payload.user_id}' has been refreshed from both local and remote storage."}
    raise HTTPException(status_code=500, detail="Supabase deletion failed")