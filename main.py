import sys
import os
cwd_removed = None
if sys.path and sys.path[0] in ("", os.getcwd()):
    cwd_removed = sys.path.pop(0)

import nltk

if cwd_removed is not None:
    sys.path.insert(0, cwd_removed)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers import upload, query
from dotenv import load_dotenv
import os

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