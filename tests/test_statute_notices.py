"""Answers built on repealed statutes carry a notice about which law applies.

The IPC and CrPC were replaced by the BNS and BNSS from 1 July 2024. The
notice travels beside the answer (TurnResult.notices, the API, a transcript
block), never inside it, so the guardrail and conversation memory see only
the answer itself.
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from rag_agent.nodes import aggregate_answers, summarize_history
from statutes import repeal_notices


class _Echo:
    def __init__(self, text):
        self.text = text

    def invoke(self, messages):
        return AIMessage(content=self.text)


def test_repealed_statutes_get_a_notice_and_current_ones_do_not():
    notices = repeal_notices(["ipc", "cpc", "MVA"])
    assert len(notices) == 1
    assert "Bharatiya Nyaya Sanhita" in notices[0] and "1 July 2024" in notices[0]
    assert repeal_notices(["cpc", "ida"]) == []
    assert len(repeal_notices(["ipc", "crpc", "ipc"])) == 2


def test_statutes_are_taken_from_retrieved_parents_and_cited_sources():
    state = {
        "originalQuery": "q",
        "agent_answers": [{"index": 0, "answer": "a", "parents_retrieved": ["ipc_parent_869"]}],
    }
    update = aggregate_answers(state, llm=_Echo("Theft is s.378.\n\nSources: crpc.pdf"))
    joined = " ".join(update["notices"])
    assert "Bharatiya Nyaya Sanhita" in joined and "Bharatiya Nagarik Suraksha Sanhita" in joined
    # The answer itself is untouched.
    assert update["messages"][0].content == "Theft is s.378.\n\nSources: crpc.pdf"


def test_answers_on_current_law_get_no_notice():
    state = {"originalQuery": "q", "agent_answers": [{"index": 0, "answer": "a", "parents_retrieved": ["cpc_parent_4"]}]}
    assert aggregate_answers(state, llm=_Echo("Order 7.\n\nSources: cpc.pdf"))["notices"] == []


def test_notices_reset_at_the_start_of_each_turn():
    update = summarize_history({"messages": [HumanMessage(content="q")]}, llm=None)
    assert update["notices"] == []


pytest.importorskip("qdrant_client")


def test_ask_stream_and_transcript_carry_the_notice(tmp_path, monkeypatch):
    from core.chat_interface import ChatInterface
    from core.turn_stream import Notice
    from fakes import rag_with_fakes

    rag = rag_with_fakes(tmp_path, monkeypatch)
    result = rag.ask("What is theft?", thread_id="s1")
    assert any("Bharatiya Nyaya Sanhita" in n for n in result.notices)
    assert "Bharatiya" not in result.answer

    events = list(rag.stream("And robbery?", thread_id="s2"))
    assert any(isinstance(e, Notice) and "Bharatiya Nyaya Sanhita" in e.text for e in events)

    transcript = ""
    for text in ChatInterface(rag).chat("What is theft?", []):
        transcript = text
    assert "Bharatiya Nyaya Sanhita" in transcript
