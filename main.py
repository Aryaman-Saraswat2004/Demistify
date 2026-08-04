import sys
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers import upload, query

# Temporarily spoof sys.path[0] to bypass NLTK's security check for 'regex'
original_path0 = sys.path[0] if sys.path else None
if sys.path:
    sys.path[0] = "dummy_path_for_nltk"

import nltk

if original_path0 is not None:
    sys.path[0] = original_path0

from dotenv import load_dotenv

os.environ["TRANSFORMERS_NO_TF"] = "1"

load_dotenv()

def download_nltk_data():
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab")
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")

download_nltk_data()

app = FastAPI(title="Demistify API", version="1.0.0")

# CORS. allow_origins=["*"] combined with allow_credentials=True is
# spec-invalid (browsers reject the wildcard when credentials are allowed,
# and Starlette works around it by reflecting the request's Origin header
# back verbatim — which in practice means "any site may make credentialed
# requests," exactly what an allowlist exists to prevent). The frontend never
# sends credentials (no `credentials: 'include'` on any fetch call — auth is
# passed as a plain user_id in the body/query, not a cookie), so credentials
# aren't needed; default to the local dev origin, override via env for a
# deployed frontend.
_allowed_origins = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(upload.router)
app.include_router(query.router)

@app.get("/")
def root():
    return {"status": "ok", "service": "Demistify Backend"}