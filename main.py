from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers import upload, query
import nltk
from dotenv import load_dotenv
import os
os.environ["TRANSFORMERS_NO_TF"] = "1"

load_dotenv()
def download_nltk_data():
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab")
download_nltk_data()

app = FastAPI()
# CORS setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Frontend origin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(upload.router)
app.include_router(query.router)