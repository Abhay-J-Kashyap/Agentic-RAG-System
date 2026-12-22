#!/usr/bin/env python
"""Check multi-turn conversation memory against the real LLM and vector store.

Runs a short conversation where each follow-up depends on an earlier turn, and
prints what the agent carried forward: the conversation summary it received
and how it rewrote each question. Uses your configured LLM_PROVIDER key
(roughly 15-30 LLM calls for the default three turns).

    python scripts/check_memory.py
    python scripts/check_memory.py "What is theft under IPC?" "Punishment for it?" "Is it bailable?"

What good looks like: on the last turn, the rewritten query names the topic
from the FIRST turn (e.g. "Is theft under IPC bailable?"), not just "it".
"""

import logging
import sys
import uuid
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "project"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(_ROOT / ".env")

from core.rag_system import RAGSystem  # noqa: E402
from langchain_core.messages import HumanMessage  # noqa: E402
from utils import configure_logging  # noqa: E402

DEFAULT_TURNS = [
    "What is theft under IPC?",
    "What is the punishment for it?",
    "Is it bailable?",
]


def main(turns):
    configure_logging("WARNING")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    rag = RAGSystem()
    rag.initialize()
    cfg = rag.get_config(thread_id=str(uuid.uuid4()))

    for n, question in enumerate(turns, 1):
        result = rag.agent_graph.invoke({"messages": [HumanMessage(content=question)]}, config=cfg)
        state = rag.agent_graph.get_state(cfg).values

        print(f"\n{'=' * 78}\nTURN {n}: {question}")
        print(f"\nSummary the agent received:\n  {state.get('conversation_summary') or '(none)'}")
        if state.get("questionIsClear"):
            print("\nRewritten as:")
            for q in state.get("rewrittenQuestions", []):
                print(f"  - {q}")
        else:
            print("\nAgent asked for clarification instead of answering.")
        answer = result["messages"][-1].content
        print(f"\nAnswer (first 400 chars):\n  {answer[:400]}{'...' if len(answer) > 400 else ''}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:] or DEFAULT_TURNS))
