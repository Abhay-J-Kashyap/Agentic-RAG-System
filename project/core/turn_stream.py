"""Typed events for one streamed turn, mapped from LangGraph's message stream.

This is the only module that knows the graph's node names and that the
research agent runs as a subgraph. RAGSystem.stream() yields these events;
the Gradio transcript renders them without knowing the graph exists, so
renaming a node or restructuring the graph changes this file, not the UI.
"""

import json
from dataclasses import dataclass
from typing import List

from langchain_core.messages import AIMessageChunk, ToolMessage

# Top-level nodes whose output feeds an analysis panel, not the answer.
_PANELS = {"summarize_history": "summary", "rewrite_query": "rewrite"}


@dataclass(frozen=True)
class Analysis:
    """A fragment of the history summary or the query analysis (JSON)."""

    panel: str  # "summary" | "rewrite"
    fragment: str


@dataclass(frozen=True)
class ToolStarted:
    call_id: str
    name: str


@dataclass(frozen=True)
class ToolFinished:
    call_id: str
    output: str


@dataclass(frozen=True)
class Notice:
    """A note shown after the answer, e.g. that the statute it relies on was
    repealed. Emitted once the turn has finished."""

    text: str


@dataclass(frozen=True)
class AnswerText:
    """A token of the user-facing answer."""

    text: str


def to_events(namespace, chunk, metadata) -> List[object]:
    """Events for one `graph.stream(stream_mode="messages", subgraphs=True)` item."""
    node = metadata.get("langgraph_node", "")
    in_research_agent = bool(namespace)

    if not in_research_agent and node in _PANELS:
        # Claimed before the tool branch: with_structured_output is function
        # calling, so the query analysis can arrive as tool-call deltas.
        fragment = _panel_fragment(chunk)
        return [Analysis(_PANELS[node], fragment)] if fragment else []

    if getattr(chunk, "tool_calls", None):
        return [ToolStarted(tc["id"], tc["name"]) for tc in chunk.tool_calls if tc.get("id")]

    if isinstance(chunk, ToolMessage):
        return [ToolFinished(chunk.tool_call_id, str(chunk.content))]

    if isinstance(chunk, AIMessageChunk) and chunk.content and not in_research_agent:
        # The research agent's drafts, compression summaries and fallback text
        # are working notes; only top-level text is the answer.
        return [AnswerText(str(chunk.content))]
    return []


def _panel_fragment(chunk) -> str:
    """Text for a panel node, from either streaming style.

    Providers differ: some stream structured output as JSON text in `content`,
    others (Mistral, OpenAI) as tool-call argument deltas.
    """
    content = getattr(chunk, "content", None)
    if content:
        return str(content)
    for tc in getattr(chunk, "tool_call_chunks", None) or []:
        if tc.get("args"):
            return str(tc["args"])
    for tc in getattr(chunk, "tool_calls", None) or []:
        args = tc.get("args")
        if isinstance(args, dict) and args:
            return json.dumps(args)
    return ""
