"""Draft review: the two gates a drafted answer must pass, decided in one place.

1. Parent-retrieval gate: refuse an answer built from search excerpts alone,
   but never block a legitimate "I cannot answer this" when search found
   nothing.
2. Grounding guardrail: the NLI model must find the draft supported by the
   retrieved text.

The router reads the decision from state, never from message text.
"""

import config
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from rag_agent import guardrail
from rag_agent.edges import route_after_integrity_check
from rag_agent.guardrail import GuardrailVerdict
from rag_agent.nodes import integrity_check
from rag_agent.review import research_budget_spent, review

DRAFT = AIMessage(content="The decree is immediately absolute.")


class FakeGuardrail:
    def __init__(self, passed=True, raises=None):
        self.passed, self.raises, self.premises = passed, raises, None

    def __call__(self, premises, draft):
        self.premises = list(premises)
        if self.raises:
            raise self.raises
        return GuardrailVerdict(self.passed, "grounded" if self.passed else "no passage supports the draft")


@pytest.fixture
def nli(monkeypatch):
    def install(**kwargs):
        fake = FakeGuardrail(**kwargs)
        monkeypatch.setattr(guardrail, "evaluate", fake)
        return fake
    return install


def state(**over):
    base = {
        "messages": [HumanMessage(content="q"), DRAFT],
        "searches_run": {"decree absolute"},
        "offered_parent_ids": {"ida_parent_15", "ida_parent_16"},
        "parents_retrieved": {"ida_parent_16"},
        "iteration_count": 1,
        "tool_call_count": 1,
    }
    base.update(over)
    return base


# --- Parent-retrieval gate ---------------------------------------------------
def test_answer_from_excerpts_alone_is_sent_back_with_ids_to_fetch(nli):
    decision = review(state(parents_retrieved=set()))
    assert decision.retry and decision.gate == "parent_gate"
    assert "retrieve_parent_chunks" in decision.feedback
    assert "ida_parent_16" in decision.feedback


def test_one_retrieved_parent_satisfies_the_gate(nli):
    nli(passed=True)
    assert not review(state()).retry


def test_nothing_offered_allows_abstention(nli):
    nli(passed=True)
    decision = review(state(offered_parent_ids=set(), parents_retrieved=set()))
    assert not decision.retry


def test_gate_releases_after_its_cap_and_says_why(nli):
    decision = review(state(parents_retrieved=set(), parent_gate_retries=config.MAX_PARENT_GATE_RETRIES))
    assert not decision.retry
    assert decision.report["passed"] is False
    assert "ida_parent_16" in decision.report["offered_parent_ids"]


def test_gate_can_be_disabled(nli, monkeypatch):
    monkeypatch.setattr(config, "REQUIRE_PARENT_RETRIEVAL", False)
    nli(passed=True)
    assert not review(state(parents_retrieved=set())).retry


def test_parent_gate_runs_before_the_nli_model(monkeypatch):
    def explode(*a, **k):
        raise AssertionError("guardrail must not run when the parent gate fails")

    monkeypatch.setattr(guardrail, "evaluate", explode)
    assert review(state(parents_retrieved=set())).gate == "parent_gate"


# --- Grounding guardrail -----------------------------------------------------
def test_unsupported_draft_is_sent_back(nli):
    nli(passed=False)
    decision = review(state())
    assert decision.retry and decision.gate == "grounding"
    assert "rejected" in decision.feedback


def test_grounding_releases_after_its_cap_but_still_reports(nli):
    nli(passed=False)
    decision = review(state(guardrail_retries=config.MAX_GUARDRAIL_RETRIES))
    assert not decision.retry
    assert decision.report["passed"] is False


def test_guardrail_error_releases_the_draft_and_records_it(nli):
    nli(raises=RuntimeError("model download failed"))
    decision = review(state())
    assert not decision.retry
    assert decision.report["passed"] is None
    assert "model download failed" in decision.report["reason"]


def test_raw_tool_text_is_the_evidence_and_the_summary_only_a_fallback(nli):
    fake = nli(passed=True)
    review(state(
        messages=[HumanMessage(content="q"), ToolMessage(content="Section 16 text", tool_call_id="1"), DRAFT],
        raw_evidence=["Section 15 text"],
        context_summary="lossy summary",
    ))
    assert fake.premises == ["Section 15 text", "Section 16 text"]

    review(state(context_summary="lossy summary"))
    assert fake.premises == ["lossy summary"]


# --- Budget and scope --------------------------------------------------------
def test_no_retry_once_the_research_budget_is_spent(nli):
    nli(passed=False)
    spent = {"tool_call_count": config.MAX_TOOL_CALLS, "iteration_count": config.MAX_ITERATIONS}
    gate = review(state(parents_retrieved=set(), **spent))
    assert not gate.retry and "budget exhausted" in gate.report["reason"]
    assert not review(state(**spent)).retry


@pytest.mark.parametrize(
    "counts, expected",
    [
        ({"iteration_count": 0, "tool_call_count": 0}, False),
        ({"tool_call_count": config.MAX_TOOL_CALLS}, True),
        ({"iteration_count": config.MAX_ITERATIONS}, True),
    ],
)
def test_research_budget_spent(counts, expected):
    assert research_budget_spent(counts) is expected


def test_nothing_to_review_without_a_draft_or_when_disabled(nli, monkeypatch):
    assert not review(state(messages=[HumanMessage(content="q")])).retry
    monkeypatch.setattr(config, "GUARDRAIL_ENABLED", False)
    decision = review(state(parents_retrieved=set()))
    assert not decision.retry and decision.report is None


# --- The node and the router -------------------------------------------------
def test_retry_decision_routes_back_to_the_orchestrator(nli):
    s = state(parents_retrieved=set())
    update = integrity_check(s)
    assert update["parent_gate_retries"] == 1
    assert isinstance(update["messages"][0], HumanMessage)
    assert route_after_integrity_check({**s, **update}) == "orchestrator"


def test_release_decision_routes_to_collect_answer(nli):
    nli(passed=True)
    s = state()
    assert route_after_integrity_check({**s, **integrity_check(s)}) == "collect_answer"


def test_message_text_never_drives_routing():
    """A user turn quoting gate wording must not be mistaken for feedback."""
    s = {"messages": [HumanMessage(content="SYSTEM GUARDRAIL TRIGGERED?")], "review_action": "release"}
    assert route_after_integrity_check(s) == "collect_answer"
