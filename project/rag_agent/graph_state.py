import operator
from typing import Annotated, List, Set

from langgraph.graph import MessagesState


def accumulate_or_reset(existing: List[dict], new: List[dict]) -> List[dict]:
    """Append, unless a sentinel {'__reset__': True} is present — then clear.

    The reset is emitted at the start of each user turn so answers from the
    previous turn are not aggregated into the new one.
    """
    if new and any(item.get("__reset__") for item in new):
        return []
    return existing + new


def set_union(a: Set[str], b: Set[str]) -> Set[str]:
    return a | b


class State(MessagesState):
    """Top-level graph state (one user turn)."""

    questionIsClear: bool = False
    conversation_summary: str = ""
    originalQuery: str = ""
    rewrittenQuestions: List[str] = []
    agent_answers: Annotated[List[dict], accumulate_or_reset] = []
    # {"question", "answer"} of the turn that just finished. Written by
    # aggregate_answers, folded into conversation_summary and cleared by
    # summarize_history at the start of the next turn.
    last_exchange: dict = {}
    # Notices about the law the answer relies on (e.g. a repealed statute).
    # Set by aggregate_answers, cleared by summarize_history; never in the answer.
    notices: List[str] = []


class AgentState(MessagesState):
    """Subgraph state — one instance per rewritten sub-question."""

    question: str = ""
    question_index: int = 0
    context_summary: str = ""
    # Raw tool output carried across a compression step, so the guardrail can
    # still check the draft against source text rather than a lossy summary.
    raw_evidence: List[str] = []
    # The research ledger (rag_agent/ledger.py owns these three keys): queries
    # searched, parent IDs search offered, and parents fetched successfully.
    searches_run: Annotated[Set[str], set_union] = set()
    offered_parent_ids: Annotated[Set[str], set_union] = set()
    parents_retrieved: Annotated[Set[str], set_union] = set()
    final_answer: str = ""
    agent_answers: List[dict] = []
    tool_call_count: Annotated[int, operator.add] = 0
    iteration_count: Annotated[int, operator.add] = 0
    # Counted separately from iteration_count so a guardrail retry loop cannot
    # consume the agent's research budget.
    guardrail_retries: Annotated[int, operator.add] = 0
    parent_gate_retries: Annotated[int, operator.add] = 0
    guardrail_report: dict = {}
    # "retry" or "release": set by integrity_check, read by the router.
    review_action: str = ""
    # Set when a tool batch had to be trimmed to nothing: the model still wants
    # tools but the budget is spent, so routing goes straight to the fallback.
    tool_budget_exhausted: bool = False
