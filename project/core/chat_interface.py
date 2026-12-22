"""The Gradio transcript: renders RAGSystem.stream() events as Markdown.

Knows nothing about the graph. Turn events (core/turn_stream.py) arrive as
history-summary and query-analysis fragments, tool calls and results, and
answer tokens; this module only decides how they look.
"""

import json
import logging
import re

from core.turn_stream import Analysis, AnswerText, Notice, ToolFinished, ToolStarted

logger = logging.getLogger(__name__)

PANEL_TITLES = {
    "summary": "📋 Chat History Summary",
    "rewrite": "🔍 Query Analysis & Rewriting",
}

TOOL_PREVIEW_CHARS = 300
NOT_RUN_NOTICE = "⏭️ Not run: the research budget ran out before this call."


def make_message(content, *, title=None, node=None):
    msg = {"role": "assistant", "content": content}
    if title or node:
        msg["metadata"] = {k: v for k, v in {"title": title, "node": node}.items() if v}
    return msg


def find_msg_idx(messages, node):
    return next(
        (i for i, m in enumerate(messages) if m.get("metadata", {}).get("node") == node),
        None,
    )


def parse_rewrite_json(buffer):
    match = re.search(r"\{.*\}", buffer, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group())
    except (json.JSONDecodeError, ValueError):
        return None


def format_rewrite_content(buffer):
    data = parse_rewrite_json(buffer)
    if not data:
        return "⏳ Analyzing query..."
    if data.get("is_clear"):
        lines = ["✅ **Query is clear**"]
        if data.get("questions"):
            lines += ["\n**Rewritten queries:**"] + [f"- {q}" for q in data["questions"]]
    else:
        lines = ["❓ **Query is unclear**"]
        clarification = data.get("clarification_needed", "")
        if clarification and clarification.strip().lower() != "no":
            lines.append(f"\nClarification needed: *{clarification}*")
    return "\n".join(lines)


def render(response_messages) -> str:
    parts = []
    for m in response_messages:
        title = m.get("metadata", {}).get("title")
        content = m.get("content", "")
        parts.append(f"### {title}\n{content}\n\n---\n" if title else content)
    return "\n".join(parts).strip()


class ChatInterface:
    """Streams one turn's progress into a single Markdown transcript."""

    def __init__(self, rag_system, thread_id: str = None):
        self.rag_system = rag_system
        self.thread_id = thread_id

    def chat(self, message, history):
        if not self.rag_system.ready:
            yield "⚠️ System not initialized."
            return

        transcript = _Transcript()
        try:
            for event in self.rag_system.stream(message, self.thread_id):
                if transcript.apply(event):
                    text = transcript.render()
                    if text:
                        yield text
            if transcript.finish():
                yield transcript.render()
        except Exception as exc:
            logger.exception("Chat turn failed")
            yield f"❌ Error: {exc}"

    def clear_session(self):
        new_id = self.rag_system.reset_thread(self.thread_id)
        if self.thread_id is not None:
            self.thread_id = new_id
        self.rag_system.observability.flush()


class _Transcript:
    """The messages of one turn's transcript, built from events."""

    def __init__(self):
        self.messages = []
        self._panels = {}  # panel -> accumulated text
        self._tools = {}  # call_id -> message index

    def apply(self, event) -> bool:
        """Apply one event; True if the transcript changed."""
        if isinstance(event, Analysis):
            return self._analysis(event)
        if isinstance(event, ToolStarted):
            if event.call_id in self._tools:
                return False
            self.messages.append(make_message(f"Running `{event.name}`...", title=f"🛠️ {event.name}"))
            self._tools[event.call_id] = len(self.messages) - 1
            return True
        if isinstance(event, ToolFinished):
            idx = self._tools.get(event.call_id)
            if idx is None:
                return False
            preview = event.output[:TOOL_PREVIEW_CHARS]
            suffix = "\n..." if len(event.output) > TOOL_PREVIEW_CHARS else ""
            self.messages[idx]["content"] = f"```\n{preview}{suffix}\n```"
            return True
        if isinstance(event, Notice):
            self.messages.append(make_message(f"⚖️ {event.text}", node="notice"))
            return True
        if isinstance(event, AnswerText):
            last = self.messages[-1] if self.messages else None
            if not (last and "metadata" not in last):
                self.messages.append(make_message(""))
            self.messages[-1]["content"] += event.text
            return True
        return False

    def finish(self) -> bool:
        """Label calls that never produced a result: a batch trimmed to the
        remaining budget, or a final batch routed to the fallback answer once
        the budget was spent. True if anything changed."""
        changed = False
        for idx in self._tools.values():
            if self.messages[idx]["content"].startswith("Running "):
                self.messages[idx]["content"] = NOT_RUN_NOTICE
                changed = True
        return changed

    def render(self) -> str:
        return render(self.messages)

    def _analysis(self, event) -> bool:
        text = self._panels.get(event.panel, "") + event.fragment
        self._panels[event.panel] = text
        content = format_rewrite_content(text) if event.panel == "rewrite" else text

        idx = find_msg_idx(self.messages, event.panel)
        if idx is None:
            self.messages.append(make_message(content, title=PANEL_TITLES[event.panel], node=event.panel))
        else:
            self.messages[idx]["content"] = content

        if event.panel == "rewrite":
            self._surface_clarification(text)
        return True

    def _surface_clarification(self, text):
        data = parse_rewrite_json(text) or {}
        clarification = data.get("clarification_needed", "") or ""
        if not data.get("is_clear") and clarification.strip().lower() not in ("", "no"):
            idx = find_msg_idx(self.messages, "clarification")
            if idx is None:
                self.messages.append(make_message(clarification, node="clarification"))
            else:
                self.messages[idx]["content"] = clarification
