FROM python:3.11-slim

WORKDIR /datadesk-app

# ============================================================
# Environment variables
# ============================================================
ENV PYTHONUNBUFFERED=1 \
    ANONYMIZED_TELEMETRY=False \
    HF_HOME=/root/.cache/huggingface \
    TRANSFORMERS_CACHE=/root/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/root/.cache/torch/sentence_transformers

# ============================================================
# Install system dependencies
# Python 3.11 and pip are already provided by python:3.11-slim
# ============================================================
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        default-jre-headless \
        procps && \
    rm -rf /var/lib/apt/lists/*

# ============================================================
# Upgrade Python build tools
# ============================================================
RUN python -m pip install --no-cache-dir --upgrade \
    pip \
    setuptools \
    wheel

# ============================================================
# Install Python dependencies
# ============================================================
COPY requirements_cpu.txt requirements.txt

RUN python -m pip install --no-cache-dir \
    -r requirements.txt
    
RUN apt-get update && apt-get install -y docker.io && rm -rf /var/lib/apt/lists/*

# ============================================================
# Create Hugging Face cache directories
# ============================================================
RUN mkdir -p \
    /root/.cache/huggingface \
    /root/.cache/torch/sentence_transformers

# ============================================================
# Pre-download embedding and reranker models
# ============================================================
RUN python -c "\
from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

# ============================================================
# Copy application source
# ============================================================
COPY . .

# ============================================================
# Start DataDesk backend
# ============================================================
CMD ["python", "app.py"]