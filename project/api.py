"""FastAPI entry point.

    uvicorn api:app --host 0.0.0.0 --port 8000   (run from inside project/)

Run a single worker: the LLM rate limiter and the embedded Qdrant store are
per process, so several workers would each spend the full provider budget and
contend for the vector store's file lock.
"""

import logging
import os
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

_PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_DIR))

import config  # noqa: E402
from core.rag_system import RAGSystem  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
from utils import configure_logging  # noqa: E402

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging(os.environ.get("LOG_LEVEL", "INFO"))
    logger.info("Initializing agentic RAG system...")
    app.state.rag = None
    app.state.startup_error = None
    try:
        rag = RAGSystem()
        rag.initialize()
        app.state.rag = rag
        logger.info("RAG system ready")
    except Exception as exc:
        # Recorded rather than swallowed: /health now reports the real reason
        # instead of claiming the service is "still loading" forever.
        logger.exception("Critical initialization error")
        app.state.startup_error = str(exc)
    yield
    logger.info("Shutting down")
    if getattr(app.state, "rag", None) is not None:
        app.state.rag.close()


app = FastAPI(
    title="Agentic RAG Legal API",
    description="Retrieval over Indian legal statutes. Research assistance, not legal advice.",
    version="1.1.0",
    lifespan=lifespan,
)

# "*" plus credentials is rejected by browsers, so credentials are only enabled
# when explicit origins are configured.
_wildcard = "*" in config.CORS_ALLOWED_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ALLOWED_ORIGINS,
    allow_credentials=not _wildcard,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    session_id: Optional[str] = Field(
        default=None,
        description=(
            "Conversation thread. Omit to get a fresh single-turn session. "
            "Pass the returned session_id back to continue a conversation."
        ),
    )


class QueryResponse(BaseModel):
    answer: str
    session_id: str
    guardrail: list = []
    awaiting_clarification: bool = Field(
        default=False,
        description=(
            "True when `answer` is a clarifying question. Send the reply as the "
            "next query with the same session_id to continue."
        ),
    )
    metrics: dict = Field(
        default={},
        description="What the turn cost: seconds, llm_calls, tool_calls, sub_questions, guardrail.",
    )
    notices: list = Field(
        default=[],
        description="Notes on the law the answer relies on, e.g. that a cited statute was repealed.",
    )


@app.get("/health")
def health_check():
    if getattr(app.state, "rag", None):
        return {
            "status": "active",
            "collection": app.state.rag.collection_name,
            "model": config.LLM_MODEL,
            "indexed_chunks": app.state.rag.vector_db.count(app.state.rag.collection_name),
            "guardrail_enabled": config.GUARDRAIL_ENABLED,
        }
    if getattr(app.state, "startup_error", None):
        return {"status": "failed", "error": app.state.startup_error}
    return {"status": "starting", "message": "Models are still loading..."}


# Plain `def`, not `async def`: a turn blocks for seconds to minutes, and
# FastAPI runs sync endpoints in its thread pool. As `async def`, one question
# froze the event loop and every other request (including /health) waited.
@app.post("/ask", response_model=QueryResponse)
def ask_agent(request: QueryRequest):
    rag = getattr(app.state, "rag", None)
    if rag is None:
        detail = getattr(app.state, "startup_error", None) or "System is still initializing."
        raise HTTPException(status_code=503, detail=detail)

    # Each request carries its own thread. Previously a single module-level
    # thread_id was shared, so concurrent callers read each other's history.
    session_id = request.session_id or str(uuid.uuid4())

    try:
        result = rag.ask(request.query, thread_id=session_id)
        return QueryResponse(
            answer=result.answer,
            session_id=session_id,
            guardrail=result.guardrail,
            awaiting_clarification=result.awaiting_clarification,
            notices=result.notices,
            metrics=result.metrics,
        )
    except Exception as exc:
        logger.exception("Request failed for session %s", session_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/sessions/{session_id}/reset")
def reset_session(session_id: str):
    rag = getattr(app.state, "rag", None)
    if rag is None:
        raise HTTPException(status_code=503, detail="System is still initializing.")
    rag.reset_thread(session_id)
    return {"status": "reset", "session_id": session_id}
