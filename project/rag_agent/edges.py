from typing import Literal

import config
from langchain_core.messages import HumanMessage
from langgraph.types import Send

from .graph_state import AgentState, State
from .nodes import RETRY_MARKERS


def route_after_rewrite(state: State):
    """Either ask for clarification, or fan out one agent per sub-question."""
    if not state.get("questionIsClear", False):
        return "request_clarification"
    return [
        Send("agent", {"question": query, "question_index": idx, "messages": []})
        for idx, query in enumerate(state["rewrittenQuestions"])
    ]


def route_after_orchestrator_call(
    state: AgentState,
) -> Literal["tools", "fallback_response", "integrity_check"]:
    iteration = state.get("iteration_count", 0)
    tool_count = state.get("tool_call_count", 0)

    if (
        iteration >= config.MAX_ITERATIONS
        or tool_count >= config.MAX_TOOL_CALLS
        or state.get("tool_budget_exhausted")
    ):
        return "fallback_response"

    last_message = state["messages"][-1]
    tool_calls = getattr(last_message, "tool_calls", None) or []

    if not tool_calls:
        return "integrity_check"
    return "tools"


def route_after_integrity_check(state: AgentState) -> Literal["orchestrator", "collect_answer"]:
    """If either gate appended rejection feedback, send the draft back for
    another pass; otherwise finalise.

    Two gates can fire here: the parent-retrieval gate (answer built from child
    fragments) and the grounding guardrail (answer not entailed by the source
    text). Both append a marked HumanMessage, so one check covers both.
    """
    last_message = state["messages"][-1]
    if isinstance(last_message, HumanMessage):
        content = last_message.content or ""
        if any(marker in content for marker in RETRY_MARKERS):
            return "orchestrator"
    return "collect_answer"
