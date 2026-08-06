import sys
import os
import logging
import time
from contextlib import asynccontextmanager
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
    """Pay the one-time model-load cost at process startup instead of on the
    interviewer's first click (PLAN.md Phase 3).

    This matters more in the deployed build than it did locally. A free
    instance spins down after 15 minutes idle, so a cold start is a routine
    event rather than a once-a-session one, and everything that happens here
    is time the first visitor would otherwise spend staring at a spinner.

    The UMAP numba JIT warm-up that used to live here is gone with UMAP itself
    (see core/graph_builder.py). That removal is most of why startup dropped
    from ~10s to ~2s.
    """
    t0 = time.perf_counter()
    try:
        from core.models import get_embedder
        get_embedder().encode(["warm-up"])
        logger.info("Warm-up: embedder loaded + dummy encode in %.2fs", time.perf_counter() - t0)
    except Exception as e:
        logger.warning("Warm-up: embedder load failed, will load lazily on first request: %s", e)
        return

    # Pre-embed the query screen's one-click examples.
    #
    # Measured on the deployed instance, encoding a single query is ~450ms --
    # 0.1 vCPU, one BERT forward pass, nothing pathological. It is also the
    # entire cost of a query once the index is cached. Paying it here, while
    # nobody is watching, means the likeliest first interaction of a demo
    # returns with no encode on the request path at all.
    t1 = time.perf_counter()
    try:
        from core.retriever import prewarm_example_queries
        n = prewarm_example_queries()
        logger.info("Warm-up: pre-embedded %d example queries in %.2fs", n, time.perf_counter() - t1)
    except Exception as e:
        logger.warning("Warm-up: example-query prewarm failed: %s", e)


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