"""Draft review: decide whether a drafted answer is released or sent back.

Two gates, in order:

1. Parent-retrieval gate. Child chunks are ~500-character windows cut out of a
   section; a proviso just outside the window can invert the answer. A draft
   built from excerpts alone is sent back with the parent IDs to fetch. It
   fires only when search actually offered parents: if every search came back
   empty, "I cannot answer this" is a valid answer and must not be blocked.
2. Grounding guardrail. The NLI model (rag_agent/guardrail.py) must find the
   draft supported by the raw retrieved text.

Each gate has its own retry cap, and neither retries once the research budget
is spent: feedback that cannot be acted on would only loop. Exhausted gates
still report, so the verdict reaches the API and evals.

`review(state)` is the whole interface. The graph node writes the decision to
state, and the router branches on `review_action`, never on message text.
"""

import logging
from dataclasses import dataclass
from typing import List, Optional

import config
from langchain_core.messages import AIMessage, ToolMessage

from . import guardrail
from .ledger import ResearchLedger

logger = logging.getLogger(__name__)

# Wording the orchestrator prompt tells the model to treat as binding.
GUARDRAIL_MARKER = "SYSTEM GUARDRAIL TRIGGERED"
PARENT_GATE_MARKER = "SYSTEM RETRIEVAL GATE TRIGGERED"

PARENT_GATE, GROUNDING = "parent_gate", "grounding"
RETRY_COUNTERS = {PARENT_GATE: "parent_gate_retries", GROUNDING: "guardrail_retries"}

_GATE_SHORTLIST = 8
_REPORTED_OFFERED = 10


@dataclass(frozen=True)
class Decision:
    retry: bool
    report: Optional[dict] = None  # new guardrail_report; None leaves it unchanged
    feedback: Optional[str] = None  # sent to the model when retrying
    gate: Optional[str] = None  # which gate asked for the retry


def research_budget_spent(state) -> bool:
    """True once the agent has used its iteration or tool-call budget."""
    return (
        state.get("iteration_count", 0) >= config.MAX_ITERATIONS
        or state.get("tool_call_count", 0) >= config.MAX_TOOL_CALLS
    )


def unique_tool_contents(messages) -> List[str]:
    """Distinct ToolMessage texts, in order."""
    seen, out = set(), []
    for m in messages:
        if isinstance(m, ToolMessage):
            content = str(m.content)
            if content and content not in seen:
                out.append(content)
                seen.add(content)
    return out


def review(state) -> Decision:
    if not config.GUARDRAIL_ENABLED:
        return Decision(retry=False)

    last = state["messages"][-1] if state.get("messages") else None
    draft = (getattr(last, "content", "") or "") if last is not None else ""
    if not isinstance(last, AIMessage) or not draft.strip():
        return Decision(retry=False)

    # Cheaper than the NLI pass and a structural precondition, so it runs first.
    gate = _parent_gate(state)
    if gate is not None:
        return gate
    return _grounding(state, draft)


# --- Gates -------------------------------------------------------------------
def _parent_gate(state) -> Optional[Decision]:
    if not config.REQUIRE_PARENT_RETRIEVAL:
        return None
    ledger = ResearchLedger.from_state(state)
    if not ledger.offered or ledger.retrieved:
        return None  # nothing to fetch, or at least one full section read

    offered = sorted(ledger.offered)
    budget_spent = research_budget_spent(state)
    retries = state.get(RETRY_COUNTERS[PARENT_GATE], 0)
    if budget_spent or retries >= config.MAX_PARENT_GATE_RETRIES:
        reason = (
            "budget exhausted; answer built from child chunks only"
            if budget_spent
            else "parent gate exhausted; answer built from child chunks only"
        )
        logger.warning(
            "Parent-retrieval gate releasing unverified (%s). Offered but never retrieved: %s",
            reason,
            ", ".join(offered[:5]),
        )
        return Decision(
            retry=False,
            report={"passed": False, "reason": reason, "offered_parent_ids": offered[:_REPORTED_OFFERED]},
        )

    logger.warning(
        "Parent-retrieval gate FAIL (attempt %s) — %s parent(s) offered, none retrieved.",
        retries + 1,
        len(offered),
    )
    feedback = (
        f"{PARENT_GATE_MARKER}: you drafted an answer from search excerpts only. "
        "Those excerpts are ~500-character windows cut out of the middle of a "
        "section; a proviso, exception or time limit sitting just outside the "
        "window will be missing, and an answer built on them can be confidently "
        "wrong.\n\n"
        "Before answering, call 'retrieve_parent_chunks' on the most relevant "
        "IDs below, ONE AT A TIME, and read the full sections:\n"
        + "\n".join(f"- {pid}" for pid in offered[:_GATE_SHORTLIST])
        + "\n\nThen rewrite the answer from the full section text. If the full "
        "sections turn out not to answer the question, say so explicitly."
    )
    return Decision(retry=True, feedback=feedback, gate=PARENT_GATE)


def _grounding(state, draft: str) -> Decision:
    try:
        verdict = guardrail.evaluate(_evidence(state), draft)
    except Exception as exc:  # model download failure, OOM, etc.
        logger.warning("Guardrail could not run (%s) — passing draft through.", exc)
        return Decision(retry=False, report={"passed": None, "reason": f"guardrail error: {exc}"})

    report = verdict.as_dict()
    if verdict.passed:
        logger.info("Guardrail PASS — %s", verdict.reason)
        return Decision(retry=False, report=report)

    retries = state.get(RETRY_COUNTERS[GROUNDING], 0)
    if retries >= config.MAX_GUARDRAIL_RETRIES or research_budget_spent(state):
        # Scored and reported, but no retry: the feedback cannot be acted on.
        logger.warning("Guardrail FAIL (report-only) — %s", verdict.reason)
        return Decision(retry=False, report=report)

    logger.warning("Guardrail FAIL — %s (retry %s)", verdict.reason, retries + 1)
    feedback = (
        f"{GUARDRAIL_MARKER}: your draft answer was checked against the retrieved "
        f"source text and rejected — {verdict.reason}.\n\n"
        "Rewrite the answer so that every statement is directly supported by the "
        "retrieved passages. Preserve all obligations, conditions, time limits, "
        "provisos and penalties verbatim. Do not add anything the sources do not "
        "state. If the sources genuinely do not answer the question, say so "
        "explicitly instead of inferring."
    )
    return Decision(retry=True, report=report, feedback=feedback, gate=GROUNDING)


def _evidence(state) -> List[str]:
    """Raw retrieved text: what compression preserved plus what is still in the
    messages. The compressed summary is a last resort, because checking a
    summary against a summary hides the omissions this check exists to find."""
    premises = list(state.get("raw_evidence") or [])
    premises.extend(unique_tool_contents(state["messages"]))
    if not premises:
        summary = (state.get("context_summary") or "").strip()
        if summary:
            premises = [summary]
    return premises
