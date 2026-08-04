FROM python:3.11-slim

WORKDIR /app

# Install system dependencies needed by ML libraries
RUN apt-get update && apt-get install -y \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download NLTK punkt tokenizer so startup is instant
RUN python -c "import nltk; nltk.download('punkt_tab'); nltk.download('punkt')"

# Pre-download the sentence transformer model from HuggingFace
# (BAAI/bge-small-en-v1.5 is ~130MB - cached in image so no cold start delay)
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

# Copy application source code
COPY core/ ./core/
COPY routers/ ./routers/
COPY main.py .
COPY intent_classifier.pkl .
COPY intent_encoder.pkl .

# Create vectorstore directory for FAISS indexes
RUN mkdir -p vectorstore

# HuggingFace Spaces requires port 7860
EXPOSE 7860

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
