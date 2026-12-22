"""Conversation memory across turns, exercised through the compiled graph.

Each turn ends with rewrite_query wiping the message list, so memory has to be
carried in `conversation_summary`. These tests run real turns with a scripted
LLM whose "summary" simply echoes its input, which makes what was carried
forward directly observable.
"""

from typing import Any, List

import config
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from rag_agent.graph import create_agent_graph
from rag_agent.prompts import get_conversation_summary_prompt
from rag_agent.schemas import QueryAnalysis

DRAFT_PREFIX = "UNREVIEWED DRAFT"


class ScriptedLLM(BaseChatModel):
    """Searches once, drafts an answer, echoes summaries, labels the final answer."""

    rewrite_inputs: List[str] = []
    summary_inputs: List[str] = []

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
            msg = AIMessage(
                content="",
                tool_calls=[{"name": "search_child_chunks", "args": {"query": "q"}, "id": "tc"}],
            )
        elif isinstance(last, ToolMessage):
            msg = AIMessage(content=f"{DRAFT_PREFIX} for {messages[1].content}")
        elif system == get_conversation_summary_prompt():
            self.summary_inputs.append(last.content)
            msg = AIMessage(content=f"SUMMARY<{last.content}>")
        else:  # aggregation: the user-facing final answer
            question = last.content.splitlines()[0].replace("Original user question: ", "")
            msg = AIMessage(content=f"FINAL ANSWER to {question}")
        return ChatResult(generations=[ChatGeneration(message=msg)])


@tool
def search_child_chunks(query: str) -> str:
    """Search."""
    return "Parent ID: ipc_parent_1\nFile Name: ipc.pdf\nContent: section text"


@pytest.fixture
def run_turns(monkeypatch):
    monkeypatch.setattr(config, "GUARDRAIL_ENABLED", False)
    monkeypatch.setattr(config, "REQUIRE_PARENT_RETRIEVAL", False)
    llm = ScriptedLLM(rewrite_inputs=[], summary_inputs=[])
    graph = create_agent_graph(llm, [search_child_chunks], checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "t"}, "recursion_limit": 50}

    def run(*questions):
        states = []
        for q in questions:
            graph.invoke({"messages": [HumanMessage(content=q)]}, config=cfg)
            states.append(graph.get_state(cfg).values)
        return llm, states

    return run


def test_memory_reaches_back_more_than_one_turn(run_turns):
    llm, _ = run_turns("What is theft under IPC?", "What is the punishment for it?", "Is it bailable?")
    turn_3_context = llm.rewrite_inputs[-1]
    assert "theft" in turn_3_context, turn_3_context
    assert "punishment" in turn_3_context, turn_3_context


def test_summary_is_built_from_final_answers_not_research_drafts(run_turns):
    llm, _ = run_turns("What is theft under IPC?", "What is the punishment for it?")
    assert llm.summary_inputs, "no summary was produced on turn 2"
    summary_input = llm.summary_inputs[-1]
    assert "FINAL ANSWER to What is theft under IPC?" in summary_input
    assert DRAFT_PREFIX not in summary_input


def test_first_turn_makes_no_summary_call(run_turns):
    llm, states = run_turns("What is theft under IPC?")
    assert llm.summary_inputs == []
    assert states[0]["conversation_summary"] == ""


def test_each_turn_aggregates_only_its_own_answers(run_turns):
    _, states = run_turns("What is theft under IPC?", "What is the punishment for it?", "Is it bailable?")
    for state, question in zip(states, ["theft", "punishment", "bailable"]):
        answers = state["agent_answers"]
        assert len(answers) == 1, answers
        assert question in answers[0]["question"]
