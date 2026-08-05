import sys
import os
import logging
import time
from contextlib import asynccontextmanager
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers import upload, query

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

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


def _warm_up():
    """Pay the one-time model-load and numba JIT-compile costs at process
    startup instead of on the interviewer's first click (PLAN.md Phase 3).
    Both the embedder (weight loading) and UMAP (numba compilation) have a
    fixed cost independent of input size, so doing it once here means every
    real request after startup only pays for its own actual work.
    """
    t0 = time.perf_counter()
    try:
        from core.models import get_embedder
        get_embedder().encode(["warm-up"])
        t1 = time.perf_counter()
        logger.info("Warm-up: embedder loaded + dummy encode in %.2fs", t1 - t0)
    except Exception as e:
        t1 = time.perf_counter()
        logger.warning("Warm-up: embedder load failed, will load lazily on first request: %s", e)

    try:
        import umap
        # 50 points clears graph_builder.UMAP_MIN_POINTS (40) so this
        # actually exercises the UMAP code path a real request would hit,
        # not the small-graph PCA fallback.
        dummy = np.random.rand(50, 16).astype("float32")
        umap.UMAP(n_components=2, n_neighbors=5, n_jobs=-1, low_memory=True).fit_transform(dummy)
        t2 = time.perf_counter()
        logger.info("Warm-up: UMAP numba JIT compiled in %.2fs", t2 - t1)
    except Exception as e:
        logger.warning("Warm-up: UMAP JIT warm-up failed, first real UMAP call will pay the cost: %s", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _warm_up()
    logger.info("Demistify backend ready.")
    yield


app = FastAPI(title="Demistify API", version="1.0.0", lifespan=lifespan)

# CORS. allow_origins=["*"] combined with allow_credentials=True is
# spec-invalid (browsers reject the wildcard when credentials are allowed,
# and Starlette works around it by reflecting the request's Origin header
# back verbatim — which in practice means "any site may make credentialed
# requests," exactly what an allowlist exists to prevent). The frontend never
# sends credentials (no `credentials: 'include'` on any fetch call — auth is
# passed as a plain user_id in the body/query, not a cookie), so credentials
# aren't needed; default to the local dev origin, override via env for a
# deployed frontend.
_allowed_origins_env = os.getenv("ALLOWED_ORIGINS", "")
_allowed_origins = [o.strip() for o in _allowed_origins_env.split(",") if o.strip()] or [
    "http://localhost:3000"
]

if not _allowed_origins_env:
    # Worth shouting about. A CORS misconfiguration is invisible from the
    # server's side -- the request arrives, gets handled, and returns 200; it's
    # the *browser* that discards the response. So the symptom is "the deployed
    # app does nothing" while the backend logs look perfectly healthy, which is
    # a genuinely hard thing to diagnose under time pressure. Say it once, at
    # startup, in terms that name the fix.
    logger.warning(
        "ALLOWED_ORIGINS is not set — only %s may call this API. If a deployed "
        "frontend is getting no data while these logs look fine, this is why: "
        "set ALLOWED_ORIGINS to its exact origin (scheme included, no trailing "
        "slash).",
        _allowed_origins[0],
    )
else:
    logger.info("CORS allowlist: %s", ", ".join(_allowed_origins))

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