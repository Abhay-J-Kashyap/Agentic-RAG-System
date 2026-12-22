#!/usr/bin/env python
"""Verify the configured provider can actually run this agent.

The agent has three non-negotiable requirements, and plenty of cheap or free
models fail at least one of them — usually silently, surfacing later as a
confusing graph error mid-conversation:

  1. tool calling          (``bind_tools``)   — the entire research loop
  2. structured output     (``with_structured_output``) — the rewrite_query node
  3. token streaming       — the Gradio transcript

This script exercises all three plus embeddings, and prints a verdict. Run it
once after changing LLM_PROVIDER, before wiring anything else up.

Exit codes: 0 all passed; 1 a real failure, or an account problem (401/402/403:
bad key, no API plan, model outside your tier); 2 inconclusive because the
provider rate-limited a check (429), so re-run later.

    python scripts/check_provider.py
    LLM_PROVIDER=groq LLM_MODEL=llama-3.3-70b-versatile python scripts/check_provider.py
"""

import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "project"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(_ROOT / ".env")

import config  # noqa: E402

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"
# Not capability verdicts: the provider refused for a temporary or account reason.
RATE_LIMITED, ACCOUNT = "RATE-LIMITED", "ACCOUNT"
results = []


def record(name, status, detail=""):
    icon = {PASS: "\u2713", FAIL: "\u2717", SKIP: "-", RATE_LIMITED: "~", ACCOUNT: "!"}[status]
    print(f"  {icon} {name}: {status}" + (f" — {detail}" if detail else ""))
    results.append((name, status))


def record_error(name, exc):
    """Record an exception as FAIL only if it says something about the model."""
    from core.llm_factory import classify_provider_error

    kind = classify_provider_error(exc)
    status = {"rate_limited": RATE_LIMITED, "account": ACCOUNT}.get(kind, FAIL)
    record(name, status, str(exc)[:200])


def check_config():
    print("\nConfiguration")
    print(f"  LLM_PROVIDER       = {config.LLM_PROVIDER}")
    print(f"  LLM_MODEL          = {config.LLM_MODEL or '(unset)'}")
    print(f"  EMBEDDING_PROVIDER = {config.EMBEDDING_PROVIDER}")
    print(f"  EMBEDDING_MODEL    = {config.EMBEDDING_MODEL}")
    print(f"  EMBEDDING_DIM      = {config.EMBEDDING_DIM}")
    print(f"  throttle           = {config.LLM_REQUESTS_PER_SECOND} req/s")
    if not config.LLM_MODEL:
        print("\n  LLM_MODEL is unset — set it in .env for this provider.")
        return False
    return True


def check_basic(llm):
    print("\n1. Basic completion + streaming")
    try:
        chunks = list(llm.stream("Reply with exactly one word: ready"))
        text = "".join(c.content or "" for c in chunks)
        if not text.strip():
            record("streaming", FAIL, "no content received")
            return False
        record("streaming", PASS, f"{len(chunks)} chunk(s): {text.strip()[:40]!r}")
        if len(chunks) == 1:
            print("      note: a single chunk may mean streaming is emulated, not native.")
        return True
    except Exception as exc:
        record_error("streaming", exc)
        return False


def check_tools(llm):
    """The agent's hardest requirement: multi-step, sequential tool calling."""
    print("\n2. Tool calling")
    from langchain_core.tools import tool

    @tool
    def search_child_chunks(query: str, limit: int = 5) -> str:
        """Search legal documents for relevant excerpts.

        Args:
            query: Search query.
            limit: Max results.
        """
        return "Parent ID: ipc_parent_1\nContent: Theft is defined in section 378."

    try:
        bound = llm.bind_tools([search_child_chunks])
        resp = bound.invoke(
            "Search the legal documents for the definition of theft. Use the tool."
        )
        calls = getattr(resp, "tool_calls", None) or []
        if not calls:
            record("bind_tools", FAIL, "model returned no tool_calls — unusable for this agent")
            return False
        record("bind_tools", PASS, f"called {calls[0]['name']}({calls[0].get('args')})")

        # Round two: can it continue after a tool result? Some models emit one
        # tool call then break on the ToolMessage round-trip.
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

        history = [
            HumanMessage(content="Search for the definition of theft."),
            AIMessage(content="", tool_calls=calls),
            ToolMessage(
                content="Parent ID: ipc_parent_1\nContent: Theft is defined in section 378.",
                tool_call_id=calls[0]["id"],
            ),
        ]
        follow = bound.invoke(history)
        if not (follow.content or getattr(follow, "tool_calls", None)):
            record("tool round-trip", FAIL, "empty response after ToolMessage")
            return False
        record("tool round-trip", PASS, "continued after tool result")
        return True
    except Exception as exc:
        record_error("bind_tools", exc)
        return False


def check_structured(llm):
    print("\n3. Structured output")
    sys.path.insert(0, str(_ROOT / "project" / "rag_agent"))
    from rag_agent.schemas import QueryAnalysis

    try:
        structured = llm.with_structured_output(QueryAnalysis)
        out = structured.invoke(
            "Analyse this query and rewrite it for retrieval: "
            "'whats the punishment for stealing and how do i report it'"
        )
        if not isinstance(out, QueryAnalysis):
            record("with_structured_output", FAIL, f"returned {type(out).__name__}")
            return False
        record(
            "with_structured_output",
            PASS,
            f"is_clear={out.is_clear}, {len(out.questions)} question(s)",
        )
        for q in out.questions[:3]:
            print(f"      - {q}")
        return True
    except Exception as exc:
        record_error("with_structured_output", exc)
        return False


def check_embeddings():
    print("\n4. Embeddings")
    try:
        from core.llm_factory import build_embeddings

        started = time.time()
        emb = build_embeddings()
        vecs = emb.embed_documents(["Theft is defined in section 378.", "Bail procedure."])
        dim = len(vecs[0])
        elapsed = time.time() - started

        if dim != config.EMBEDDING_DIM:
            record(
                "embeddings",
                FAIL,
                f"model returns dim={dim} but EMBEDDING_DIM={config.EMBEDDING_DIM} — "
                "fix config and re-run scripts/ingest.py --rebuild",
            )
            return False
        record("embeddings", PASS, f"dim={dim}, {elapsed:.1f}s incl. load")
        return True
    except Exception as exc:
        record("embeddings", FAIL, str(exc)[:200])
        return False


def check_dim_matches_collection():
    print("\n5. Existing collection compatibility")
    try:
        from qdrant_client import QdrantClient

        import os

        if os.getenv("QDRANT_URL"):
            client = QdrantClient(url=os.getenv("QDRANT_URL"), api_key=os.getenv("QDRANT_API_KEY"))
        elif Path(config.QDRANT_DB_PATH).exists():
            client = QdrantClient(path=config.QDRANT_DB_PATH)
        else:
            record("collection", SKIP, "no vector store yet — run scripts/ingest.py")
            return True

        if not client.collection_exists(config.CHILD_COLLECTION):
            record("collection", SKIP, "collection not created yet")
            return True

        info = client.get_collection(config.CHILD_COLLECTION)
        params = info.config.params.vectors
        existing_dim = getattr(params, "size", None)
        if existing_dim and existing_dim != config.EMBEDDING_DIM:
            record(
                "collection",
                FAIL,
                f"indexed at dim={existing_dim}, configured dim={config.EMBEDDING_DIM}. "
                "Run: python scripts/ingest.py --rebuild",
            )
            return False
        record("collection", PASS, f"dim={existing_dim}, {client.count(config.CHILD_COLLECTION).count} vectors")
        return True
    except Exception as exc:
        record("collection", SKIP, str(exc)[:120])
        return True


def main():
    print("=" * 66)
    print("Provider capability check")
    print("=" * 66)

    if not check_config():
        return 1

    try:
        from core.llm_factory import build_chat_model

        llm = build_chat_model(streaming=True)
    except Exception as exc:
        print(f"\n  Could not build the chat model: {exc}")
        return 1

    check_basic(llm)
    check_tools(llm)
    check_structured(llm)
    check_embeddings()
    check_dim_matches_collection()

    failed = [n for n, s in results if s == FAIL]
    limited = [n for n, s in results if s == RATE_LIMITED]
    refused = [n for n, s in results if s == ACCOUNT]
    print("\n" + "=" * 66)
    if refused:
        print(f"ACCOUNT PROBLEM: {', '.join(refused)}")
        print("\nThe provider refused the request (401/402/403): wrong key, no plan")
        print("that includes API access, or a model outside your tier. This says")
        print("nothing about the model itself. Fix the key or plan, or pick another model.")
        return 1
    if failed:
        print(f"FAILED: {', '.join(failed)}")
        print("\nThis provider/model combination cannot run the agent as-is.")
        print("Tool calling and structured output are both hard requirements.")
        print("Try a larger model from the same provider, or switch LLM_PROVIDER.")
        return 1

    if limited:
        print(f"INCONCLUSIVE: {', '.join(limited)} rate-limited (429)")
        print("\nThe provider is throttling requests, which says nothing about whether")
        print("the model can run the agent. Wait a minute and re-run. Free models are")
        print("often busy at peak times; another ':free' model may have capacity.")
        return 2

    print("All checks passed. This provider can run the agent.")
    print("=" * 66)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
