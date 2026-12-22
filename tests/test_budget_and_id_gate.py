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
def test_parallel_batches_cannot_exceed_the_cap():
    total, spent = 0, 0
    for _ in range(4):
        msg = AIMessage(content="", tool_calls=_calls(8))
        _, executed, _ = nodes._enforce_tool_budget(msg, {"tool_call_count": spent})
        spent += executed
        total += executed
    assert total <= config.MAX_TOOL_CALLS


def test_batch_is_trimmed_not_dropped_entirely():
    msg = AIMessage(content="", tool_calls=_calls(5))
    trimmed, executed, exhausted = nodes._enforce_tool_budget(
        msg, {"tool_call_count": config.MAX_TOOL_CALLS - 2}
    )
    assert executed == 2
    assert len(trimmed.tool_calls) == 2
    assert exhausted is False


def test_trimming_to_zero_flags_exhaustion():
    msg = AIMessage(content="", tool_calls=_calls(3))
    _, executed, exhausted = nodes._enforce_tool_budget(
        msg, {"tool_call_count": config.MAX_TOOL_CALLS}
    )
    assert executed == 0 and exhausted is True


def test_batch_within_budget_is_untouched():
    msg = AIMessage(content="", tool_calls=_calls(3))
    same, executed, exhausted = nodes._enforce_tool_budget(msg, {"tool_call_count": 0})
    assert same is msg and executed == 3 and exhausted is False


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
        "retrieval_keys": {"search::definitions"},
        "tool_call_count": config.MAX_TOOL_CALLS,
        "iteration_count": config.MAX_ITERATIONS,
    }
    base.update(over)
    return base


def test_budget_exhausted_answer_is_released_not_looped():
    out = nodes.integrity_check(_spent())
    assert "messages" not in out, "retry feedback with no budget to act on it would loop"
    merged = {**_spent(), **out}
    assert route_after_integrity_check(merged) == "collect_answer"


def test_but_the_failure_is_still_recorded():
    """Report-only must not mean silent: the verdict still reaches the API."""
    report = nodes.integrity_check(_spent())["guardrail_report"]
    assert report["passed"] is False
    assert "budget exhausted" in report["reason"]


def test_gate_still_enforces_when_budget_remains():
    state = _spent(tool_call_count=1, iteration_count=1)
    out = nodes.integrity_check(state)
    assert "messages" in out
    merged = {**state, "messages": out["messages"]}
    assert route_after_integrity_check(merged) == "orchestrator"


@pytest.mark.parametrize(
    "state,expected",
    [
        ({"iteration_count": 0, "tool_call_count": 0}, False),
        ({"tool_call_count": config.MAX_TOOL_CALLS}, True),
        ({"iteration_count": config.MAX_ITERATIONS}, True),
    ],
)
def test_budget_exhausted_predicate(state, expected):
    assert nodes._budget_exhausted(state) is expected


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