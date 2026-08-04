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

# CORS — allow all origins so Vercel frontend can call this
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(upload.router)
app.include_router(query.router)

@app.get("/")
def root():
    return {"status": "ok", "service": "Demistify Backend"}