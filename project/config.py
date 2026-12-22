"""Central configuration.

Everything the system actually uses is declared here. If a setting is not
referenced by the code, it does not belong in this file.

Environment variables are read once, at import, after loading `.env` from the
repo root (see below). Copy `.env.example` to `.env` and fill it in.
"""

import os

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load .env here, before anything below reads the environment, so no entry
# point can import config "too early" and silently run on defaults. Real
# environment variables win over the file. RAG_LOAD_DOTENV=0 disables this
# (the test suite does); RAG_DOTENV_PATH points at a different file.
if os.environ.get("RAG_LOAD_DOTENV", "1") != "0":
    try:
        from dotenv import load_dotenv

        load_dotenv(os.environ.get("RAG_DOTENV_PATH") or os.path.join(_BASE_DIR, ".env"))
    except ImportError:  # pragma: no cover - python-dotenv is in requirements.txt
        pass

# --- Paths -------------------------------------------------------------------
MARKDOWN_DIR = os.path.join(_BASE_DIR, "markdown_docs")
PARENT_STORE_PATH = os.path.join(_BASE_DIR, "parent_store")
QDRANT_DB_PATH = os.path.join(_BASE_DIR, "qdrant_db")

# --- Vector store ------------------------------------------------------------
CHILD_COLLECTION = "document_child_chunks"
RETRIEVAL_MODE = os.environ.get("RETRIEVAL_MODE", "hybrid").lower()
SPARSE_MODEL = os.environ.get("SPARSE_MODEL", "Qdrant/bm25")
SPARSE_VECTOR_NAME = "langchain-sparse"

SEARCH_SCORE_THRESHOLD = float(os.environ.get("SEARCH_SCORE_THRESHOLD", "0.5"))
HYBRID_SEARCH_SCORE_THRESHOLD = float(os.environ.get("HYBRID_SEARCH_SCORE_THRESHOLD", "0.0"))


def active_score_threshold() -> float:
    """Threshold appropriate to the configured retrieval mode."""
    return (
        HYBRID_SEARCH_SCORE_THRESHOLD
        if RETRIEVAL_MODE == "hybrid"
        else SEARCH_SCORE_THRESHOLD
    )

# "hybrid" (dense + BM25 sparse, the default) or "dense". Switching modes needs
# `python scripts/ingest.py --rebuild`: the collection layouts differ.

# --- Reranking ---------------------------------------------------------------
# A cross-encoder re-scores first-stage hits (dense + BM25) by reading query and
# passage together. Search fetches RERANK_CANDIDATES hits and keeps the best
# `limit`. Runs on CPU through sentence-transformers (already a dependency for
# the guardrail); the model downloads once on first use.
RERANKER_ENABLED = os.environ.get("RERANKER_ENABLED", "true").lower() == "true"
RERANKER_MODEL = os.environ.get("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
RERANK_CANDIDATES = int(os.environ.get("RERANK_CANDIDATES", "20"))

# --- LLM provider ------------------------------------------------------------
# One of: openrouter | mistral | google | groq | openai_compatible
#
# Default is OpenRouter, because it offers free models (":free" suffix) that
# support the two things this agent cannot run without: tool calling and
# structured output. Free models allow ~20 requests/minute and ~50/day
# without credit, and individual free models come and go, so override
# LLM_MODEL if the default disappears.
#
# Mistral is no longer a free option: as of Dec 2026 its free plan excludes API
# access (HTTP 402, code 2314). Verify any provider with scripts/check_provider.py.
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "openrouter")

_DEFAULT_MODELS = {
    "openrouter": "z-ai/glm-5.3:free",
    "mistral": "mistral-large-latest",
    "google": "gemini-2.5-flash",
    "groq": "llama-3.3-70b-versatile",
    "openai_compatible": "",  # no sensible default; set LLM_MODEL explicitly
}
LLM_MODEL = os.environ.get("LLM_MODEL") or _DEFAULT_MODELS.get(LLM_PROVIDER, "")

# OpenRouter only: comma-separated models tried in order when LLM_MODEL is
# rate-limited or down (OpenRouter's `models` routing). A free model's single
# upstream host is often overloaded at peak times, so list another ':free'
# model here; a paid fallback would be billed at its paid rate.
LLM_FALLBACK_MODELS = [
    m.strip() for m in os.environ.get("LLM_FALLBACK_MODELS", "").split(",") if m.strip()
]
LLM_TEMPERATURE = 0  # Keep at 0: this is factual retrieval, not creative writing.
LLM_MAX_RETRIES = int(os.environ.get("LLM_MAX_RETRIES", "4"))

# Client-side throttle. A single user turn fans out one subgraph per
# sub-question, so bursts are concurrent. OpenRouter's ":free" models allow 20
# requests/minute, hence 0.3/s for them; most paid tiers tolerate ~1/s.
# Set to 0 to disable.
_DEFAULT_RPS = "0.3" if LLM_MODEL.endswith(":free") else "0.9"
LLM_REQUESTS_PER_SECOND = float(os.environ.get("LLM_REQUESTS_PER_SECOND", _DEFAULT_RPS))
LLM_RATE_LIMIT_BURST = int(os.environ.get("LLM_RATE_LIMIT_BURST", "3"))

# --- Embeddings --------------------------------------------------------------
# One of: local | mistral | google
#
# 'local' runs all-mpnet-base-v2 on CPU through sentence-transformers, which is
# already a dependency for the guardrail. No key, no rate limit, no cost. This
# matters most at ingestion time: embedding tens of thousands of child chunks
# through a hosted API burns a full day of free quota in one run.
EMBEDDING_PROVIDER = os.environ.get("EMBEDDING_PROVIDER", "local")

_DEFAULT_EMBEDDINGS = {
    "local": ("sentence-transformers/all-mpnet-base-v2", 768),
    "mistral": ("mistral-embed", 1024),
    "google": ("models/embedding-001", 768),
}
_model, _dim = _DEFAULT_EMBEDDINGS.get(EMBEDDING_PROVIDER, ("", 0))
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL") or _model
EMBEDDING_DIM = int(os.environ.get("EMBEDDING_DIM") or _dim)
EMBEDDING_DEVICE = os.environ.get("EMBEDDING_DEVICE", "cpu")

# --- Agent limits ------------------------------------------------------------
MAX_TOOL_CALLS = 8
MAX_ITERATIONS = 10
GRAPH_RECURSION_LIMIT = 50

# Context compression: the budget grows as the running summary grows, so a long
# research chain is not forced to re-compress on every single turn.
BASE_TOKEN_THRESHOLD = 2000
TOKEN_GROWTH_FACTOR = 0.9

# --- Chunking ----------------------------------------------------------------
CHILD_CHUNK_SIZE = 500
CHILD_CHUNK_OVERLAP = 100
MAX_PARENT_SIZE = 4000

# NOTE: these metadata keys are baked into every JSON already in parent_store/.
# Changing them requires a full re-ingest (`python scripts/ingest.py --rebuild`).
HEADERS_TO_SPLIT_ON = [
    ("#", "Chapter"),
    ("##", "Section_Title"),
    ("###", "Subsection"),
]

# --- Grounding guardrail (NLI cross-encoder) ---------------------------------
# The draft answer is checked against the *raw retrieved text*, chunked to fit
# the cross-encoder's 512-token window.
GUARDRAIL_ENABLED = os.environ.get("GUARDRAIL_ENABLED", "true").lower() == "true"
GUARDRAIL_MODEL = "cross-encoder/nli-deberta-v3-small"

# A single premise chunk contradicting the draft is enough to fail it.
GUARDRAIL_CONTRADICTION_THRESHOLD = 0.50
# ...and at least one chunk must actively entail the draft. Without this, a
# draft that is merely *unrelated* to the context (high "neutral") passes —
# which is exactly what an ungrounded answer looks like to an NLI model.
GUARDRAIL_MIN_ENTAILMENT = 0.30

# Characters, not tokens: ~4 chars/token keeps each pair inside the 512-token
# window with headroom for the hypothesis.
GUARDRAIL_PREMISE_CHARS = 1200
GUARDRAIL_HYPOTHESIS_CHARS = 1200
GUARDRAIL_MAX_PREMISE_CHUNKS = 12
# Retries are capped separately from MAX_ITERATIONS so a guardrail loop cannot
# eat the agent's entire research budget.
MAX_GUARDRAIL_RETRIES = 2

# --- Parent retrieval gate ---------------------------------------------------
# Refuse to finalise an answer that was written from child chunks alone.
#
# Child chunks are ~500-character retrieval windows; parents are whole
# header-delimited sections. In statutory text a proviso three paragraphs down
# can invert the clause above it, so answering from fragments produces
# confident, well-cited, wrong answers. This gate makes that structurally
# impossible rather than relying on the orchestrator prompt being obeyed.
#
# The gate only fires when search results actually offered parent IDs. If every
# search returned nothing, there is nothing to retrieve and a legitimate
# "I cannot answer this" must be allowed through.
REQUIRE_PARENT_RETRIEVAL = (
    os.environ.get("REQUIRE_PARENT_RETRIEVAL", "true").lower() == "true"
)
MAX_PARENT_GATE_RETRIES = int(os.environ.get("MAX_PARENT_GATE_RETRIES", "2"))

# --- Conversations -----------------------------------------------------------
# Where conversation state is kept: a SQLite file (survives restarts) or
# "memory" (lost on restart; the test suite uses this).
CONVERSATIONS_DB = os.environ.get("CONVERSATIONS_DB") or os.path.join(_BASE_DIR, "conversations.sqlite")
# Sessions unused for this many days are deleted at startup. 0 disables.
SESSION_TTL_DAYS = float(os.environ.get("SESSION_TTL_DAYS", "30"))

# --- Observability -----------------------------------------------------------
LANGFUSE_ENABLED = os.environ.get("LANGFUSE_ENABLED", "false").lower() == "true"
LANGFUSE_PUBLIC_KEY = os.environ.get("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.environ.get("LANGFUSE_SECRET_KEY", "")
LANGFUSE_BASE_URL = os.environ.get("LANGFUSE_BASE_URL", "http://localhost:3000")

# --- API ---------------------------------------------------------------------
# Comma-separated list. "*" is allowed for local development only; note that
# "*" plus credentials is rejected by browsers, so credentials are disabled
# automatically when the origin list is a wildcard (see api.py).
CORS_ALLOWED_ORIGINS = [
    o.strip()
    for o in os.environ.get("CORS_ALLOWED_ORIGINS", "http://localhost:7860").split(",")
    if o.strip()
]
