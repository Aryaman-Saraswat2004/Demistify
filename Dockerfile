FROM python:3.11-slim

WORKDIR /app

# Install system dependencies needed by ML libraries
RUN apt-get update && apt-get install -y \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies first (layer caching).
# torch is installed from PyTorch's CPU-only index *before* requirements.txt so
# that sentence-transformers finds it already satisfied. The default PyPI wheel
# drags in the full CUDA stack (nvidia-cu* packages, >2GB) which there is no GPU
# here to use -- it just blows out image size and build time.
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install --no-cache-dir -r requirements.txt

# Pre-download NLTK punkt tokenizer so startup is instant
RUN python -c "import nltk; nltk.download('punkt_tab'); nltk.download('punkt')"

# Pre-download the sentence transformer model from HuggingFace
# (BAAI/bge-small-en-v1.5 is ~130MB - cached in image so no cold start delay)
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

# Copy application source code.
# Deliberately no `COPY intent_*.pkl`: intent_encoder.pkl was purged from the
# repo in the Phase 1 hygiene pass (it was a 134MB pickled SentenceTransformer
# identical to what models.py already loads), and *.pkl is gitignored, so
# neither file is present in a clean checkout -- COPY would fail the build
# outright. classifier.py degrades to keyword matching when the classifier
# pickle is absent, which is the intended behaviour here. To ship a trained
# classifier, run core/train_classifier.py and add the 3.8KB
# intent_classifier.pkl explicitly.
COPY core/ ./core/
COPY routers/ ./routers/
COPY main.py .

# Create vectorstore directory for FAISS indexes
RUN mkdir -p vectorstore

# Respect the platform's assigned port. HuggingFace Spaces uses 7860; Render
# and most others inject $PORT. Hardcoding 7860 meant a Render deploy bound to
# the wrong port and the health check never passed.
ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
