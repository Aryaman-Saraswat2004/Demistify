from fastapi import APIRouter, UploadFile, File, HTTPException, Form, BackgroundTasks
from pydantic import BaseModel
from core.chunker import process_pdf, process_code_zip, process_markdown, process_plaintext
from core.embedding import embed_chunks, build_or_update_index, save_index_to_supabase
from core.embedding import clear_vectorstore

router = APIRouter()


def _process_and_index(chunks: list, user_id: str):
    """Background worker: embed chunks, build FAISS index, upload to Supabase."""
    if not chunks:
        return
    try:
        embeddings = embed_chunks(chunks)
        count, index_path, meta_path = build_or_update_index(embeddings, chunks, user_id)
        if index_path and meta_path:
            save_index_to_supabase(user_id, index_path, meta_path)
        print(f"[BG] Indexed {count} chunks for user {user_id}")
    except Exception as e:
        print(f"[BG ERROR] Indexing failed for user {user_id}: {e}")


@router.post("/upload")
async def upload_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    user_id: str = Form(...),
):
    filename = file.filename.lower()
    content = await file.read()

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