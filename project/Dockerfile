# Build from the repository root:
#   docker build -f project/Dockerfile -t agentic-rag-legal .
#   docker run --rm -p 7860:7860 --env-file .env agentic-rag-legal
#
# NOTE: no Ollama layer. The previous image installed Ollama and pulled
# qwen3:4b — several GB of download that nothing in the code ever called,
# because inference runs against the Google Gemini API.

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    HF_HOME=/home/user/.cache/huggingface \
    HF_HUB_DISABLE_SYMLINKS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"
WORKDIR /app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade -r requirements.txt

# Pre-download both local models so the first request is not slow and the
# container can run with restricted egress:
#   - the NLI cross-encoder used by the grounding guardrail
#   - the sentence-transformer used for embeddings (EMBEDDING_PROVIDER=local)
RUN python -c "\
from sentence_transformers import CrossEncoder, SentenceTransformer; \
CrossEncoder('cross-encoder/nli-deberta-v3-small'); \
SentenceTransformer('sentence-transformers/all-mpnet-base-v2')"

COPY --chown=user . .

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD curl -fsS http://localhost:7860/ || exit 1

# The API key for your configured LLM_PROVIDER must be supplied at run time
# (--env-file .env). Embeddings run locally, so they need no key.
CMD ["python", "project/app.py"]
