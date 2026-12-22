"""Parent-retrieval gate tests.

The gate refuses to finalise an answer built from child chunks alone. The risky
part is not the happy path — it is not blocking a legitimate "I cannot answer
this", which would loop to the retry cap and emit a worse answer than the
abstention it suppressed.
"""

import importlib

import config
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from rag_agent import nodes
from rag_agent.edges import route_after_integrity_check

SEARCH_RESULT = (
    "Parent ID: ida_parent_15\n"
    "File Name: ida.pdf\n"
    "Content: [Omitted by the Indian Divorce (Amendment) Act, 2001]\n\n"
    "Parent ID: ida_parent_16\n"
    "File Name: ida.pdf\n"
    "Content: Every decree for a dissolution of marriage shall in the first instance"
)


@pytest.fixture(autouse=True)
def _restore_config():
    yield
    importlib.reload(config)
    importlib.reload(nodes)


def gate(**state):
    return nodes._parent_retrieval_gate(state)


# --- The failure this gate exists to catch -----------------------------------
def test_fragments_only_answer_is_rejected():
    out = gate(
        offered_parent_ids={"ida_parent_15", "ida_parent_16"},
        retrieval_keys={"search::decree absolute dissolution"},
    )
    assert out is not None
    assert out["parent_gate_retries"] == 1
    feedback = out["messages"][0].content
    assert nodes.PARENT_GATE_MARKER in feedback
    # The model must be told exactly what to fetch, not just that it erred.
    assert "ida_parent_16" in feedback
    assert "retrieve_parent_chunks" in feedback


def test_one_parent_retrieved_is_enough_to_pass():
    assert gate(
        offered_parent_ids={"ida_parent_15", "ida_parent_16"},
        retrieval_keys={"search::x", "parent::ida_parent_16"},
    ) is None


# --- The edge case that must not regress -------------------------------------
def test_no_search_hits_allows_abstention():
    """Nothing was offered, so nothing can be retrieved. Blocking here would
    loop to the cap and suppress a correct 'I cannot answer this'."""
    assert gate(offered_parent_ids=set(), retrieval_keys={"search::obscure query"}) is None


def test_empty_state_passes():
    assert gate() is None


# --- Retry budget ------------------------------------------------------------
def test_gate_gives_up_after_cap_and_reports_why():
    out = gate(
        offered_parent_ids={"ida_parent_16"},
        retrieval_keys={"search::x"},
        parent_gate_retries=config.MAX_PARENT_GATE_RETRIES,
    )
    assert out is not None
    assert "messages" not in out  # released, not looped
    report = out["guardrail_report"]
    assert report["passed"] is False
    assert "ida_parent_16" in report["offered_parent_ids"]


def test_gate_can_be_disabled(monkeypatch):
    monkeypatch.setattr(config, "REQUIRE_PARENT_RETRIEVAL", False)
    importlib.reload(nodes)
    assert nodes._parent_retrieval_gate(
        {"offered_parent_ids": {"ida_parent_16"}, "retrieval_keys": set()}
    ) is None


# --- Offered-ID extraction ---------------------------------------------------
def test_offered_ids_parsed_from_search_output():
    found = set(nodes._OFFERED_PARENT_RE.findall(SEARCH_RESULT))
    assert found == {"ida_parent_15", "ida_parent_16"}


def test_error_strings_yield_no_offered_ids():
    for text in ("NO_RELEVANT_CHUNKS", "RETRIEVAL_ERROR: boom", ""):
        assert nodes._OFFERED_PARENT_RE.findall(text) == []


def test_tracking_node_records_offered_ids():
    messages = [
        HumanMessage(content="q"),
        AIMessage(
            content="",
            tool_calls=[
                {"name": "search_child_chunks", "args": {"query": "theft"}, "id": "1"}
            ],
        ),
        ToolMessage(content=SEARCH_RESULT, tool_call_id="1"),
    ]
    cmd = nodes.should_compress_context({"messages": messages, "retrieval_keys": set()})
    assert cmd.update["offered_parent_ids"] == {"ida_parent_15", "ida_parent_16"}
    assert "search::theft" in cmd.update["retrieval_keys"]


# --- Routing -----------------------------------------------------------------
@pytest.mark.parametrize("marker", [nodes.PARENT_GATE_MARKER, nodes.GUARDRAIL_MARKER])
def test_both_markers_route_back_to_orchestrator(marker):
    state = {"messages": [HumanMessage(content=f"{marker}: fix it")]}
    assert route_after_integrity_check(state) == "orchestrator"


def test_clean_draft_routes_to_collect_answer():
    state = {"messages": [AIMessage(content="Section 16 still stands.")]}
    assert route_after_integrity_check(state) == "collect_answer"


def test_plain_human_message_does_not_trigger_a_retry():
    """A user turn must never be mistaken for gate feedback."""
    state = {"messages": [HumanMessage(content="what about section 20?")]}
    assert route_after_integrity_check(state) == "collect_answer"


# --- Ordering ----------------------------------------------------------------
def test_parent_gate_runs_before_the_nli_model_loads(monkeypatch):
    """The gate is cheaper and is a precondition, so a fragments-only draft
    must be rejected without ever loading the cross-encoder."""
    from rag_agent import guardrail

    def explode(*a, **k):
        raise AssertionError("guardrail must not run when the parent gate fails")

    monkeypatch.setattr(guardrail, "evaluate", explode)
    monkeypatch.setattr(guardrail, "get_model", explode)

    out = nodes.integrity_check(
        {
            "messages": [AIMessage(content="The decree is immediately absolute.")],
            "offered_parent_ids": {"ida_parent_16"},
            "retrieval_keys": {"search::x"},
        }
    )
    assert nodes.PARENT_GATE_MARKER in out["messages"][0].content
