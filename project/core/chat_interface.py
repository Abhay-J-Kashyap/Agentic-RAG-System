import json
import logging
import re

from langchain_core.messages import AIMessageChunk, HumanMessage, ToolMessage

logger = logging.getLogger(__name__)

SILENT_NODES = {"rewrite_query"}
SYSTEM_NODES = {"summarize_history", "rewrite_query"}

SYSTEM_NODE_CONFIG = {
    "rewrite_query": {"title": "🔍 Query Analysis & Rewriting"},
    "summarize_history": {"title": "📋 Chat History Summary"},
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
    """Streams the agent's progress into a single Markdown transcript."""

    def __init__(self, rag_system, thread_id: str = None):
        self.rag_system = rag_system
        self.thread_id = thread_id

    @staticmethod
    def _system_fragment(chunk) -> str:
        """Text for a system node, from either streaming style.

        Providers differ: some stream structured output as JSON text in
        `content`, others (Mistral, OpenAI) emit it as tool-call argument
        deltas. Both are handled so the analysis panel populates either way.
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

    def _handle_system_node(self, chunk, node, response_messages, system_node_buffer):
        fragment = self._system_fragment(chunk)
        if not fragment:
            return
        system_node_buffer[node] = system_node_buffer.get(node, "") + fragment
        buffer = system_node_buffer[node]
        title = SYSTEM_NODE_CONFIG[node]["title"]
        content = format_rewrite_content(buffer) if node == "rewrite_query" else buffer

        idx = find_msg_idx(response_messages, node)
        if idx is None:
            response_messages.append(make_message(content, title=title, node=node))
        else:
            response_messages[idx]["content"] = content

        if node == "rewrite_query":
            self._surface_clarification(buffer, response_messages)

    def _surface_clarification(self, buffer, response_messages):
        data = parse_rewrite_json(buffer) or {}
        clarification = data.get("clarification_needed", "") or ""
        if not data.get("is_clear") and clarification.strip().lower() not in ("", "no"):
            cidx = find_msg_idx(response_messages, "clarification")
            if cidx is None:
                response_messages.append(make_message(clarification, node="clarification"))
            else:
                response_messages[cidx]["content"] = clarification

    def _handle_tool_call(self, chunk, response_messages, active_tool_calls):
        for tc in chunk.tool_calls:
            if tc.get("id") and tc["id"] not in active_tool_calls:
                response_messages.append(
                    make_message(f"Running `{tc['name']}`...", title=f"🛠️ {tc['name']}")
                )
                active_tool_calls[tc["id"]] = len(response_messages) - 1

    def _handle_tool_result(self, chunk, response_messages, active_tool_calls):
        idx = active_tool_calls.get(chunk.tool_call_id)
        if idx is not None:
            text = str(chunk.content)
            preview = text[:TOOL_PREVIEW_CHARS]
            suffix = "\n..." if len(text) > TOOL_PREVIEW_CHARS else ""
            response_messages[idx]["content"] = f"```\n{preview}{suffix}\n```"

    @staticmethod
    def _mark_unrun_calls(response_messages, active_tool_calls) -> bool:
        """After the turn, label calls that never produced a result.

        The model can request tool calls the agent then declines to run: a
        batch trimmed to the remaining budget, or a final batch routed to the
        fallback answer once the budget is spent. Returns True if any changed.
        """
        changed = False
        for idx in active_tool_calls.values():
            if response_messages[idx]["content"].startswith("Running "):
                response_messages[idx]["content"] = NOT_RUN_NOTICE
                changed = True
        return changed

    def _handle_llm_token(self, chunk, response_messages):
        last = response_messages[-1] if response_messages else None
        if not (last and last.get("role") == "assistant" and "metadata" not in last):
            response_messages.append(make_message(""))
        response_messages[-1]["content"] += chunk.content

    def chat(self, message, history):
        if not self.rag_system.agent_graph:
            yield "⚠️ System not initialized."
            return

        cfg = self.rag_system.get_config(self.thread_id)

        try:
            current_state = self.rag_system.agent_graph.get_state(cfg)

            # If the graph is paused awaiting clarification, feed the reply in
            # as a state update rather than starting a fresh run.
            if current_state.next:
                self.rag_system.agent_graph.update_state(
                    cfg, {"messages": [HumanMessage(content=message.strip())]}
                )
                stream_input = None
            else:
                stream_input = {"messages": [HumanMessage(content=message.strip())]}

            response_messages, active_tool_calls, system_node_buffer = [], {}, {}

            # subgraphs=True: the research agent is a subgraph, and without it
            # only the subgraph's *final* state is streamed. Tool calls and
            # results that compression deleted mid-research never appeared,
            # and calls left over when the budget ran out showed "Running..."
            # forever. Now each step is streamed as it happens.
            for namespace, (chunk, metadata) in self.rag_system.agent_graph.stream(
                stream_input, config=cfg, stream_mode="messages", subgraphs=True
            ):
                node = metadata.get("langgraph_node", "")
                in_research_agent = bool(namespace)
                dirty = True

                if node in SYSTEM_NODES:
                    # Claim system-node chunks BEFORE the tool branch.
                    # with_structured_output is implemented as function calling,
                    # so these arrive as tool_calls named after the schema
                    # ("QueryAnalysis") with empty content. Checking content
                    # first let them fall through and render as a user-facing
                    # tool, while the analysis panel never populated.
                    self._handle_system_node(chunk, node, response_messages, system_node_buffer)
                elif getattr(chunk, "tool_calls", None):
                    self._handle_tool_call(chunk, response_messages, active_tool_calls)
                elif isinstance(chunk, ToolMessage):
                    self._handle_tool_result(chunk, response_messages, active_tool_calls)
                elif (
                    isinstance(chunk, AIMessageChunk)
                    and chunk.content
                    and node not in SILENT_NODES
                    # Drafts, compression summaries and fallback text from the
                    # research agent are working notes; only the top-level
                    # aggregated answer is shown as the reply.
                    and not in_research_agent
                ):
                    self._handle_llm_token(chunk, response_messages)
                else:
                    dirty = False

                if dirty:
                    text = render(response_messages)
                    if text:
                        yield text

            if self._mark_unrun_calls(response_messages, active_tool_calls):
                yield render(response_messages)

        except Exception as exc:
            logger.exception("Chat turn failed")
            yield f"❌ Error: {exc}"

    def clear_session(self):
        new_id = self.rag_system.reset_thread(self.thread_id)
        if self.thread_id is not None:
            self.thread_id = new_id
        self.rag_system.observability.flush()
