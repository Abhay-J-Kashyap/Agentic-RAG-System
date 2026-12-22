"""RAGSystem.ask() and RAGSystem.stream(): the one way to run a turn.

Runs the real graph, tools and knowledge base on in-memory backends with a
scripted LLM. Every surface (API, evals, Gradio) goes through these two.
"""

import pytest

pytest.importorskip("qdrant_client")
pytest.importorskip("langchain_qdrant")

from core.turn_stream import AnswerText, ToolFinished, ToolStarted  # noqa: E402
from fakes import DRAFT_PREFIX, rag_with_fakes, streaming_scripted_llm  # noqa: E402


def test_ask_returns_the_final_answer(tmp_path, monkeypatch):
    rag = rag_with_fakes(tmp_path, monkeypatch)
    result = rag.ask("What is theft?", thread_id="s1")
    assert result.answer.startswith("FINAL ANSWER to What is theft?")
    assert result.awaiting_clarification is False
    assert isinstance(result.guardrail, list)


def test_ask_handles_a_clarifying_question_and_resumes(tmp_path, monkeypatch):
    llm = streaming_scripted_llm(clarify_first=True)
    rag = rag_with_fakes(tmp_path, monkeypatch, llm=llm)

    first = rag.ask("Is it punishable?", thread_id="s1")
    assert first.awaiting_clarification is True
    assert "Which statute" in first.answer

    second = rag.ask("Under the IPC", thread_id="s1")
    assert second.awaiting_clarification is False
    assert second.answer.startswith("FINAL ANSWER")
    assert "Under the IPC" in llm.rewrite_inputs[-1]  # the reply was fed in, not a new turn


def test_sessions_do_not_share_history(tmp_path, monkeypatch):
    llm = streaming_scripted_llm()
    rag = rag_with_fakes(tmp_path, monkeypatch, llm=llm)
    rag.ask("What is theft?", thread_id="a")
    rag.ask("What is robbery?", thread_id="b")
    assert "Conversation Context" not in llm.rewrite_inputs[-1]


def test_stream_yields_tool_and_answer_events_but_no_drafts(tmp_path, monkeypatch):
    rag = rag_with_fakes(tmp_path, monkeypatch)
    events = list(rag.stream("What is theft?", thread_id="s1"))
    started = [e for e in events if isinstance(e, ToolStarted)]
    finished = [e for e in events if isinstance(e, ToolFinished)]
    answer = "".join(e.text for e in events if isinstance(e, AnswerText))
    assert started and started[0].name == "search_child_chunks"
    assert finished and finished[0].call_id == started[0].call_id
    assert "Parent ID: ipc_parent_" in finished[0].output
    assert answer.startswith("FINAL ANSWER to What is theft?")
    assert DRAFT_PREFIX not in answer
