# Alternative to the native Render build in render.yaml -- kept working so the
# backend isn't locked to one host. The production deploy uses render.yaml.
FROM python:3.11-slim

WORKDIR /app

# No build-essential / gcc / g++ any more. Those were here to compile hdbscan
# and umap-learn's dependency chain from source when a wheel was missing. Both
# are gone (scikit-learn supplies HDBSCAN; PCA replaced UMAP), and every
# remaining dependency ships a manylinux wheel -- so the toolchain, and roughly
# 300 MB of image with it, is no longer needed.

# Dependencies first, for layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download NLTK punkt so startup does no network I/O.
RUN python -c "import nltk; nltk.download('punkt_tab'); nltk.download('punkt')"

# Copy application source code.
# Deliberately no `COPY intent_*.pkl`: intent_encoder.pkl was purged from the
# repo in the Phase 1 hygiene pass, and *.pkl is gitignored, so neither file is
# present in a clean checkout -- COPY would fail the build outright.
# classifier.py degrades to keyword matching when the classifier pickle is
# absent, which is the intended behaviour here. To ship a trained classifier,
# run core/train_classifier.py and add the 3.8KB intent_classifier.pkl
# explicitly.
COPY core/ ./core/
COPY routers/ ./routers/
COPY main.py .

# Bake the ONNX embedding model into the image (~67 MB quantized) so a cold
# container serves its first request immediately instead of downloading
# weights. Must come after `COPY core/` -- it imports core.models to fetch
# exactly the files that module asks for, which keeps the baked artefact and
# the runtime expectation from drifting apart.
ENV HF_HOME=/app/.hf_cache
RUN python -c "from core.models import get_embedder; get_embedder().encode(['build-time warm cache'])"

# See core/models.py: glibc arena capping is half of what keeps RSS flat during
# a large upload.
ENV MALLOC_ARENA_MAX=2
ENV ONNX_THREADS=1

# Create vectorstore directory for FAISS indexes
RUN mkdir -p vectorstore

# Respect the platform's assigned port. HuggingFace Spaces uses 7860; Render
# and most others inject $PORT. Hardcoding 7860 meant a Render deploy bound to
# the wrong port and the health check never passed.
ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
