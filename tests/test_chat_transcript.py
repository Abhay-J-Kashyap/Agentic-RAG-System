"""The Gradio transcript, driven through the real graph with a streaming fake LLM.

The research agent runs as a subgraph. Its tool calls and results must reach
the transcript as they happen: by the time the subgraph finishes, compression
may have deleted them, and calls left over when the budget ran out never run.
"""

import config
import pytest
from core.chat_interface import ChatInterface
from fakes import DRAFT_PREFIX, search_child_chunks, streaming_scripted_llm
from langgraph.checkpoint.memory import InMemorySaver
from rag_agent.graph import create_agent_graph


@pytest.fixture
def transcript(monkeypatch):
    monkeypatch.setattr(config, "GUARDRAIL_ENABLED", False)
    monkeypatch.setattr(config, "REQUIRE_PARENT_RETRIEVAL", False)

    def run(question="What is theft?"):
        graph = create_agent_graph(
            streaming_scripted_llm(), [search_child_chunks], checkpointer=InMemorySaver()
        )

        class Rag:
            agent_graph = graph

            def get_config(self, thread_id=None):
                return {"configurable": {"thread_id": "t"}, "recursion_limit": 50}

        last = ""
        for text in ChatInterface(Rag()).chat(question, []):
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
    assert "Parent ID: ipc_parent_1" in text  # the tool result itself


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
