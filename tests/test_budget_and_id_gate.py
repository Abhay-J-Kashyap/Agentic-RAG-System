"""Regressions for three defects found in a live Chapter II trace.

1. `fallback_response` edged straight to `collect_answer`, so the budget-
   exhausted path — the most error-prone in the system — skipped BOTH the
   parent-retrieval gate and the grounding guardrail.
2. The tool budget was checked after a batch ran, so parallel tool calls blew
   past MAX_TOOL_CALLS (16 executed against a cap of 8).
3. Parent IDs are predictable (`<doc>_parent_<n>`), so the model enumerated the
   corpus by counting instead of searching.
"""

import tempfile

import config
import pytest
from db.parent_store_manager import ParentStoreManager
from langchain_core.messages import AIMessage
from rag_agent import nodes
from rag_agent.edges import route_after_integrity_check, route_after_orchestrator_call
from rag_agent.tools import ToolFactory


def _calls(n):
    return [
        {"name": "retrieve_parent_chunks", "args": {"parent_id": f"ipc_parent_{i}"}, "id": str(i)}
        for i in range(n)
    ]


# --- 2: the budget must bind before dispatch --------------------------------
class _Model:
    """Stands in for the tool-bound model: always asks for `n` tool calls."""

    def __init__(self, n):
        self.n = n

    def invoke(self, messages):
        return AIMessage(content="", tool_calls=_calls(self.n))


def _orchestrate(n_requested, spent):
    return nodes.orchestrator(
        {"question": "q", "messages": [AIMessage(content="earlier")], "tool_call_count": spent},
        llm_with_tools=_Model(n_requested),
    )


def test_parallel_batches_cannot_exceed_the_cap():
    spent = 0
    for _ in range(4):
        spent += _orchestrate(8, spent)["tool_call_count"]
    assert spent <= config.MAX_TOOL_CALLS


def test_batch_is_trimmed_not_dropped_entirely():
    out = _orchestrate(5, config.MAX_TOOL_CALLS - 2)
    assert out["tool_call_count"] == 2
    assert len(out["messages"][-1].tool_calls) == 2
    assert out["tool_budget_exhausted"] is False


def test_trimming_to_zero_flags_exhaustion():
    out = _orchestrate(3, config.MAX_TOOL_CALLS)
    assert out["tool_call_count"] == 0 and out["tool_budget_exhausted"] is True


def test_batch_within_budget_is_untouched():
    out = _orchestrate(3, 0)
    assert out["tool_call_count"] == 3 and len(out["messages"][-1].tool_calls) == 3


def test_exhaustion_flag_routes_to_fallback():
    state = {
        "messages": [AIMessage(content="", tool_calls=_calls(1))],
        "iteration_count": 1,
        "tool_call_count": 0,
        "tool_budget_exhausted": True,
    }
    assert route_after_orchestrator_call(state) == "fallback_response"


# --- 1: the fallback path must be verified, and must terminate --------------
def _spent(**over):
    base = {
        "messages": [AIMessage(content="Section 24 is wrongful loss.")],
        "offered_parent_ids": {"ipc_parent_23"},
        "searches_run": {"definitions"},
        "tool_call_count": config.MAX_TOOL_CALLS,
        "iteration_count": config.MAX_ITERATIONS,
    }
    base.update(over)
    return base


def test_budget_exhausted_answer_is_released_not_looped():
    out = nodes.integrity_check(_spent())
    assert "messages" not in out, "retry feedback with no budget to act on it would loop"
    assert route_after_integrity_check({**_spent(), **out}) == "collect_answer"


def test_but_the_failure_is_still_recorded():
    """Report-only must not mean silent: the verdict still reaches the API."""
    report = nodes.integrity_check(_spent())["guardrail_report"]
    assert report["passed"] is False
    assert "budget exhausted" in report["reason"]


def test_gate_still_enforces_when_budget_remains():
    state = _spent(tool_call_count=1, iteration_count=1)
    out = nodes.integrity_check(state)
    assert "messages" in out
    assert route_after_integrity_check({**state, **out}) == "orchestrator"


# --- 3: parent IDs may not be guessed ---------------------------------------
@pytest.fixture
def retrieve_tool():
    store = ParentStoreManager(store_path=tempfile.mkdtemp())
    store.save("ipc_parent_23", "Wrongful gain...", {"source": "ipc.pdf"})
    tools = ToolFactory(collection=None, parent_store=store).create_tools()
    return next(t for t in tools if t.name == "retrieve_parent_chunks")


def test_injected_state_is_hidden_from_the_model(retrieve_tool):
    """If `state` leaked into the schema the model could forge it."""
    assert set(retrieve_tool.args) == {"parent_id"}


def test_retrieval_before_any_search_is_refused(retrieve_tool):
    out = retrieve_tool.invoke({"parent_id": "ipc_parent_23", "state": {}})
    assert out.startswith("SEARCH_REQUIRED")


def test_guessed_sequential_id_is_refused(retrieve_tool):
    out = retrieve_tool.invoke(
        {"parent_id": "ipc_parent_999", "state": {"offered_parent_ids": {"ipc_parent_23"}}}
    )
    assert out.startswith("UNVERIFIED_PARENT_ID")
    assert "ipc_parent_23" in out, "must tell the model which IDs are valid"


def test_searched_id_is_retrieved(retrieve_tool):
    out = retrieve_tool.invoke(
        {"parent_id": "ipc_parent_23", "state": {"offered_parent_ids": {"ipc_parent_23"}}}
    )
    assert "Wrongful gain" in out