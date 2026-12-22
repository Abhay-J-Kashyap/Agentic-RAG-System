from typing import Literal

from langgraph.types import Send

from .graph_state import AgentState, State
from .review import research_budget_spent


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
    if research_budget_spent(state) or state.get("tool_budget_exhausted"):
        return "fallback_response"

    last_message = state["messages"][-1]
    tool_calls = getattr(last_message, "tool_calls", None) or []

    if not tool_calls:
        return "integrity_check"
    return "tools"


def route_after_integrity_check(state: AgentState) -> Literal["orchestrator", "collect_answer"]:
    """Send the draft back for another pass if review asked for a retry.

    Reads the decision integrity_check recorded, never message text, so a
    message that merely quotes gate wording cannot trigger a retry.
    """
    return "orchestrator" if state.get("review_action") == "retry" else "collect_answer"
