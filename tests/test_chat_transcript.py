"""The Gradio transcript, driven through the real graph with a streaming fake LLM.

The research agent runs as a subgraph. Its tool calls and results must reach
the transcript as they happen: by the time the subgraph finishes, compression
may have deleted them, and calls left over when the budget ran out never run.
"""

import config
import pytest

pytest.importorskip("qdrant_client")
pytest.importorskip("langchain_qdrant")

from core.chat_interface import ChatInterface  # noqa: E402
from fakes import DRAFT_PREFIX, rag_with_fakes  # noqa: E402


@pytest.fixture
def transcript(tmp_path, monkeypatch):
    def run(question="What is theft?"):
        rag = rag_with_fakes(tmp_path, monkeypatch)
        last = ""
        for text in ChatInterface(rag).chat(question, []):
            last = text
        return last

    return run


def _compress_after_every_tool_call(monkeypatch):
    monkeypatch.setattr(config, "BASE_TOKEN_THRESHOLD", 0)
    monkeypatch.setattr(config, "TOKEN_GROWTH_FACTOR", 0)


def test_tool_results_show_even_when_compression_later_drops_them(transcript, monkeypatch):
    _compress_after_every_tool_call(monkeypatch)
    text = transcript()
    assert "search_child_chunks" in text
    assert "Parent ID: ipc_parent_" in text  # the tool result itself


def test_research_drafts_never_appear_as_the_answer(transcript):
    # Uncompressed run: the research agent drafts an answer from the tool
    # result, and only the aggregated answer may reach the transcript.
    text = transcript()
    assert "FINAL ANSWER to What is theft?" in text
    assert DRAFT_PREFIX not in text


def test_calls_that_never_ran_are_marked_not_left_running(transcript, monkeypatch):
    # No budget left: the model's first tool call is trimmed before it runs.
    monkeypatch.setattr(config, "MAX_TOOL_CALLS", 0)
    text = transcript()
    assert "search_child_chunks" in text
    assert "Running" not in text
    assert "Not run" in text
