"""Mapping one LangGraph stream item to typed turn events.

This is the only place that knows graph node names and namespaces; the UI
renders events and never sees the graph.
"""

from core.turn_stream import Analysis, AnswerText, ToolFinished, ToolStarted, to_events
from langchain_core.messages import AIMessageChunk, ToolMessage

TOP, RESEARCH = (), ("agent:1234",)


def node(name):
    return {"langgraph_node": name}


def test_structured_output_streamed_as_tool_call_deltas_feeds_the_analysis_panel():
    """with_structured_output is function calling under the hood: Mistral and
    OpenAI-style providers stream QueryAnalysis as tool-call arg deltas with
    empty content. They must reach the analysis panel, never a tool card."""
    chunk = AIMessageChunk(content="", tool_call_chunks=[
        {"name": "QueryAnalysis", "args": '{"is_clear": true', "id": "1", "index": 0, "type": "tool_call_chunk"}])
    assert to_events(TOP, chunk, node("rewrite_query")) == [Analysis("rewrite", '{"is_clear": true')]


def test_structured_output_streamed_as_content_also_works():
    chunk = AIMessageChunk(content='{"is_clear": false}')
    assert to_events(TOP, chunk, node("rewrite_query")) == [Analysis("rewrite", '{"is_clear": false}')]


def test_history_summary_tokens_go_to_their_panel():
    assert to_events(TOP, AIMessageChunk(content="Theft..."), node("summarize_history")) == [
        Analysis("summary", "Theft...")]


def test_empty_chunks_produce_nothing():
    assert to_events(TOP, AIMessageChunk(content=""), node("rewrite_query")) == []


def test_research_tool_calls_and_results_become_tool_events():
    call = AIMessageChunk(content="", tool_call_chunks=[
        {"name": "search_child_chunks", "args": "", "id": "c1", "index": 0, "type": "tool_call_chunk"}])
    assert to_events(RESEARCH, call, node("orchestrator")) == [ToolStarted("c1", "search_child_chunks")]

    continuation = AIMessageChunk(content="", tool_call_chunks=[
        {"name": None, "args": '{"query": "theft"}', "id": None, "index": 0, "type": "tool_call_chunk"}])
    assert to_events(RESEARCH, continuation, node("orchestrator")) == []

    result = ToolMessage(content="Parent ID: ipc_parent_1", tool_call_id="c1")
    assert to_events(RESEARCH, result, node("tools")) == [ToolFinished("c1", "Parent ID: ipc_parent_1")]


def test_only_top_level_text_is_the_answer():
    assert to_events(TOP, AIMessageChunk(content="Theft is "), node("aggregate_answers")) == [AnswerText("Theft is ")]
    # Drafts, compression summaries and fallback text are working notes.
    for research_node in ("orchestrator", "compress_context", "fallback_response"):
        assert to_events(RESEARCH, AIMessageChunk(content="draft"), node(research_node)) == []
