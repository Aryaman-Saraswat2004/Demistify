from fastapi import APIRouter, UploadFile, File, HTTPException, Form, Query
from pydantic import BaseModel
from core.chunker import process_pdf, process_code_zip, process_markdown, process_plaintext
from core.embedding import embed_chunks, build_or_update_index, save_index_to_supabase
from core.embedding import clear_vectorstore

router = APIRouter()

@router.post("/upload")
async def upload_file(file: UploadFile = File(...), user_id: str = Form(...)):
    filename = file.filename.lower()
    content = await file.read()
    print(user_id)
    if filename.endswith(".pdf"):
        chunks = process_pdf(content, source=filename)
    elif filename.endswith(".zip"):
        chunks = process_code_zip(content, source=filename)
    elif filename.endswith(".md"):
        chunks = process_markdown(content.decode(), source=filename)
    else:
        raise HTTPException(status_code=400, detail="Unsupported file format.")

    embeddings = embed_chunks(chunks)
    count, index_path, meta_path = build_or_update_index(embeddings, chunks, user_id)
    save_index_to_supabase(user_id, index_path, meta_path)
    return {
        "user_id": user_id,
        "num_chunks": len(chunks),
        "embedded": count,
        "example_chunk": chunks[0]
    }

class TextUpload(BaseModel):
    user_id: str
    text: str
    label: str = "pasted_text"

@router.post("/upload-text")
async def upload_text(data: TextUpload):
    chunks = process_plaintext(data.text, source=data.label)
    embeddings = embed_chunks(chunks)
    count, index_path, meta_path = build_or_update_index(embeddings, chunks, data.user_id)
    save_index_to_supabase(data.user_id, index_path, meta_path)

    return {
        "user_id": data.user_id,
        "num_chunks": len(chunks),
        "embedded": count,
        "example_chunk": chunks[0]
    }

class RefreshIndexRequest(BaseModel):
    user_id: str
    
@router.post("/refresh-index")
async def refresh_index(payload: RefreshIndexRequest):
    resp=clear_vectorstore(payload.user_id)
    if (resp):
        return {"message": f"Index for user '{payload.user_id}' has been refreshed from both local and remote storage."}
    raise HTTPException(status_code=500, detail=f"Supabase deletion failed")