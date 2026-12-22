"""Scripted stand-ins for the chat model and retrieval tools.

Lets tests run real turns through the compiled agent graph with no network,
API key or model download.
"""

from typing import Any, List

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from rag_agent.prompts import get_conversation_summary_prompt
from rag_agent.schemas import QueryAnalysis

DRAFT_PREFIX = "UNREVIEWED DRAFT"


class ScriptedLLM(BaseChatModel):
    """Searches once, drafts an answer, echoes summaries, labels the final answer.

    Records what it was sent: `rewrite_inputs`, `summary_inputs`, and the full
    message lists of research (orchestrator) calls in `research_calls`.
    """

    rewrite_inputs: List[str] = []
    summary_inputs: List[str] = []
    research_calls: List[list] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        def analyse(messages):
            text = messages[-1].content
            self.rewrite_inputs.append(text)
            return QueryAnalysis(is_clear=True, questions=[text.split("User Query:")[-1].strip()])

        return RunnableLambda(analyse)

    def _generate(self, messages: List[Any], stop=None, run_manager=None, **kwargs):
        system = next((m.content for m in messages if isinstance(m, SystemMessage)), "")
        last = messages[-1]
        if isinstance(last, HumanMessage) and "YOU MUST CALL" in last.content:
            self.research_calls.append(list(messages))
            msg = AIMessage(
                content="",
                tool_calls=[{"name": "search_child_chunks", "args": {"query": "q"}, "id": "tc"}],
            )
        elif isinstance(last, ToolMessage):
            self.research_calls.append(list(messages))
            question = next(m.content for m in messages if isinstance(m, HumanMessage))
            msg = AIMessage(content=f"{DRAFT_PREFIX} for {question}")
        elif system == get_conversation_summary_prompt():
            self.summary_inputs.append(last.content)
            msg = AIMessage(content=f"SUMMARY<{last.content}>")
        else:  # aggregation: the user-facing final answer
            question = last.content.splitlines()[0].replace("Original user question: ", "")
            msg = AIMessage(content=f"FINAL ANSWER to {question}")
        return ChatResult(generations=[ChatGeneration(message=msg)])


def scripted_llm() -> ScriptedLLM:
    return ScriptedLLM(rewrite_inputs=[], summary_inputs=[], research_calls=[])


@tool
def search_child_chunks(query: str) -> str:
    """Search."""
    return "Parent ID: ipc_parent_1\nFile Name: ipc.pdf\nContent: section text"


class StreamingScriptedLLM(ScriptedLLM):
    """ScriptedLLM that streams like a real provider: tool calls as tool-call
    chunks, text word by word. Needed wherever token streaming matters, e.g.
    the Gradio transcript."""

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        from langchain_core.messages import AIMessageChunk
        from langchain_core.outputs import ChatGenerationChunk

        msg = self._generate(messages).generations[0].message
        if msg.tool_calls:
            pieces = [
                AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {"name": tc["name"], "args": '{"query": "q"}', "id": tc["id"], "index": i}
                    ],
                )
                for i, tc in enumerate(msg.tool_calls)
            ]
        else:
            pieces = [AIMessageChunk(content=word + " ") for word in msg.content.split(" ")]
        for piece in pieces:
            chunk = ChatGenerationChunk(message=piece)
            if run_manager:
                run_manager.on_llm_new_token(piece.content, chunk=chunk)
            yield chunk


def streaming_scripted_llm() -> StreamingScriptedLLM:
    return StreamingScriptedLLM(rewrite_inputs=[], summary_inputs=[], research_calls=[])
