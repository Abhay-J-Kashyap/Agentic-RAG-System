"""Conversation memory across turns, exercised through the compiled graph.

Each turn ends with rewrite_query wiping the message list, so memory has to be
carried in `conversation_summary`. These tests run real turns with a scripted
LLM whose "summary" simply echoes its input, which makes what was carried
forward directly observable.
"""

import config
import pytest
from fakes import DRAFT_PREFIX, scripted_llm, search_child_chunks
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from rag_agent.graph import create_agent_graph


@pytest.fixture
def run_turns(monkeypatch):
    monkeypatch.setattr(config, "GUARDRAIL_ENABLED", False)
    monkeypatch.setattr(config, "REQUIRE_PARENT_RETRIEVAL", False)
    llm = scripted_llm()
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


def test_research_model_gets_exactly_one_system_prompt(run_turns):
    llm, _ = run_turns("What is theft under IPC?")
    assert llm.research_calls
    for messages in llm.research_calls:
        systems = [m for m in messages if isinstance(m, SystemMessage)]
        assert len(systems) == 1, [m.content[:60] for m in systems]
        assert messages[0] is systems[0]
        # Citation rules must survive the merge into one prompt.
        assert "Never generate, invent or guess web URLs" in systems[0].content
        assert "not legal advice" in systems[0].content
