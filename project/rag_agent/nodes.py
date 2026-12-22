import logging
import re
from typing import Literal

import config
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.types import Command
from statutes import repeal_notices
from utils import estimate_context_tokens

from .graph_state import AgentState, State
from .ledger import ResearchLedger
from .review import RETRY_COUNTERS, review, unique_tool_contents
from .prompts import (
    get_aggregation_prompt,
    get_context_compression_prompt,
    get_conversation_summary_prompt,
    get_fallback_response_prompt,
    get_orchestrator_prompt,
    get_rewrite_query_prompt,
)
from .schemas import QueryAnalysis

_CITED_SOURCE_RE = re.compile(r"\b([A-Za-z0-9_-]+)\.pdf\b")

logger = logging.getLogger(__name__)



# --- Top-level nodes ---------------------------------------------------------
def summarize_history(state: State, llm):
    """Start a turn: clear last turn's answers and fold its exchange into memory.

    Memory lives in `conversation_summary`, not the message list: rewrite_query
    wipes the messages every turn, and what remains of them is the research
    subgraph's scratch work (tool calls, unreviewed drafts). Rebuilding the
    summary from those messages alone limited memory to the previous turn, so
    a follow-up two turns later lost its referent. Instead, the previous
    summary is merged with the last question and final answer, which
    aggregate_answers records in `last_exchange`.
    """
    start_of_turn = {"agent_answers": [{"__reset__": True}], "last_exchange": {}, "notices": []}
    previous = (state.get("conversation_summary") or "").strip()
    exchange = state.get("last_exchange") or {}

    if not (exchange.get("question") and exchange.get("answer")):
        return {"conversation_summary": previous, **start_of_turn}

    parts = [f"Summary of the conversation so far:\n{previous}"] if previous else []
    parts.append(
        f"Latest exchange:\nUser: {exchange['question']}\nAssistant: {exchange['answer']}"
    )
    summary_response = llm.with_config(temperature=0.2).invoke(
        [
            SystemMessage(content=get_conversation_summary_prompt()),
            HumanMessage(content="\n\n".join(parts)),
        ]
    )
    return {"conversation_summary": summary_response.content, **start_of_turn}


def rewrite_query(state: State, llm):
    last_message = state["messages"][-1]
    conversation_summary = state.get("conversation_summary", "")

    context_section = (
        f"Conversation Context:\n{conversation_summary}\n" if conversation_summary.strip() else ""
    ) + f"User Query:\n{last_message.content}\n"

    llm_with_structure = llm.with_config(temperature=0.1).with_structured_output(QueryAnalysis)
    response = llm_with_structure.invoke(
        [
            SystemMessage(content=get_rewrite_query_prompt()),
            HumanMessage(content=context_section),
        ]
    )

    if response.questions and response.is_clear:
        delete_all = [
            RemoveMessage(id=m.id) for m in state["messages"] if not isinstance(m, SystemMessage)
        ]
        return {
            "questionIsClear": True,
            "messages": delete_all,
            "originalQuery": last_message.content,
            "rewrittenQuestions": response.questions,
        }

    clarification = (
        response.clarification_needed
        if response.clarification_needed and len(response.clarification_needed.strip()) > 10
        else "I need more information to understand your question."
    )
    return {"questionIsClear": False, "messages": [AIMessage(content=clarification)]}


def request_clarification(state: State):
    return {}


# --- Agent subgraph nodes ----------------------------------------------------
def _enforce_tool_budget(response, state: AgentState):
    """Trim a tool-call batch to what the remaining budget allows.

    The budget was previously only checked *after* a batch executed, so a model
    that emits parallel tool calls could blow straight past MAX_TOOL_CALLS: a
    batch of 8 passes the `> 8` test, the next batch lands, and 16 calls have
    run. Trimming before dispatch makes the cap actually bind.

    Returns (response, executed_count, budget_exhausted).
    """
    tool_calls = list(getattr(response, "tool_calls", None) or [])
    if not tool_calls:
        return response, 0, False

    remaining = max(0, config.MAX_TOOL_CALLS - state.get("tool_call_count", 0))
    if len(tool_calls) <= remaining:
        return response, len(tool_calls), False

    kept = tool_calls[:remaining]
    logger.warning(
        "Tool budget: model requested %s call(s), %s remaining — dropping %s.",
        len(tool_calls), remaining, len(tool_calls) - len(kept),
    )
    # model_copy keeps the message id stable so RemoveMessage still matches it.
    trimmed = response.model_copy(update={"tool_calls": kept})
    return trimmed, len(kept), len(kept) == 0

def orchestrator(state: AgentState, llm_with_tools):
    context_summary = state.get("context_summary", "").strip()
    sys_msg = SystemMessage(content=get_orchestrator_prompt())
    summary_injection = (
        [HumanMessage(content=f"[COMPRESSED CONTEXT FROM PRIOR RESEARCH]\n\n{context_summary}")]
        if context_summary
        else []
    )

    # Injected on EVERY turn, not just after compression — see
    # ResearchLedger.render for why.
    ledger = ResearchLedger.from_state(state).render()
    ledger_injection = [HumanMessage(content=ledger)] if ledger else []
    preamble = summary_injection + ledger_injection

    first_turn = not state.get("messages")
    if first_turn:
        human_msg = HumanMessage(content=state["question"])
        force_search = HumanMessage(
            content=(
                "YOU MUST CALL 'search_child_chunks' AS THE FIRST STEP TO ANSWER THIS "
                "QUESTION, or 'lookup_section' if it names a specific section."
            )
        )
        response = llm_with_tools.invoke(
            [sys_msg] + summary_injection + [human_msg, force_search]
        )
    else:
        response = llm_with_tools.invoke([sys_msg] + preamble + state["messages"])

    response, executed, exhausted = _enforce_tool_budget(response, state)
    new_messages = [human_msg, response] if first_turn else [response]

    return {
        "messages": new_messages,
        "tool_call_count": executed,
        "iteration_count": 1,
        "tool_budget_exhausted": exhausted,
    }


def fallback_response(state: AgentState, llm):
    unique_contents = unique_tool_contents(state["messages"])
    context_summary = state.get("context_summary", "").strip()

    context_parts = []
    if context_summary:
        context_parts.append(
            f"## Compressed Research Context (from prior iterations)\n\n{context_summary}"
        )
    if unique_contents:
        context_parts.append(
            "## Retrieved Data (current iteration)\n\n"
            + "\n\n".join(
                f"--- DATA SOURCE {i} ---\n{content}"
                for i, content in enumerate(unique_contents, 1)
            )
        )

    context_text = "\n\n".join(context_parts) if context_parts else "No data was retrieved."

    prompt_content = (
        f"USER QUERY: {state.get('question')}\n\n"
        f"{context_text}\n\n"
        "INSTRUCTION:\nProvide the best possible answer using only the data above."
    )
    response = llm.invoke(
        [
            SystemMessage(content=get_fallback_response_prompt()),
            HumanMessage(content=prompt_content),
        ]
    )
    return {"messages": [response]}


def should_compress_context(state: AgentState) -> Command[Literal["compress_context", "orchestrator"]]:
    messages = state["messages"]

    # Record tool results in the research ledger here, before compress_context
    # can delete the ToolMessages.
    ledger_update = ResearchLedger.record(messages)

    tokens_messages = estimate_context_tokens(messages)
    tokens_summary = estimate_context_tokens(
        [HumanMessage(content=state.get("context_summary", "") or " ")]
    )
    current_tokens = tokens_messages + tokens_summary

    max_allowed = config.BASE_TOKEN_THRESHOLD + int(tokens_summary * config.TOKEN_GROWTH_FACTOR)

    goto = "compress_context" if current_tokens > max_allowed else "orchestrator"
    return Command(
        update=ledger_update,
        goto=goto,
    )


def compress_context(state: AgentState, llm):
    messages = state["messages"]
    existing_summary = state.get("context_summary", "").strip()
    if not messages:
        return {}

    conversation_text = (
        f"USER QUESTION:\n{state.get('question')}\n\nConversation to compress:\n\n"
    )
    if existing_summary:
        conversation_text += f"[PRIOR COMPRESSED CONTEXT]\n{existing_summary}\n\n"

    for msg in messages[1:]:
        if isinstance(msg, AIMessage):
            tool_calls_info = ""
            if getattr(msg, "tool_calls", None):
                calls = ", ".join(f"{tc['name']}({tc['args']})" for tc in msg.tool_calls)
                tool_calls_info = f" | Tool calls: {calls}"
            conversation_text += (
                f"[ASSISTANT{tool_calls_info}]\n{msg.content or '(tool call only)'}\n\n"
            )
        elif isinstance(msg, ToolMessage):
            tool_name = getattr(msg, "name", "tool")
            conversation_text += f"[TOOL RESULT — {tool_name}]\n{msg.content}\n\n"

    summary_response = llm.invoke(
        [
            SystemMessage(content=get_context_compression_prompt()),
            HumanMessage(content=conversation_text),
        ]
    )
    new_summary = summary_response.content

    # The ledger is no longer appended here: orchestrator injects it on every
    # turn, so duplicating it in the summary would waste tokens and let the two
    # copies drift apart.

    # The raw retrieved text is preserved for the guardrail before the messages
    # are dropped — checking a summary against a summary would hide exactly the
    # omissions the guardrail exists to catch.
    preserved = state.get("raw_evidence", []) or []
    preserved = list(preserved) + unique_tool_contents(messages)

    return {
        "context_summary": new_summary,
        "raw_evidence": preserved[-config.GUARDRAIL_MAX_PREMISE_CHUNKS :],
        "messages": [RemoveMessage(id=m.id) for m in messages[1:]],
    }


def integrity_check(state: AgentState):
    """Review the draft (rag_agent/review.py) and record the decision.

    The router reads `review_action`; retry feedback goes to the model as a
    HumanMessage, and the retrying gate's counter is bumped.
    """
    decision = review(state)
    update = {"review_action": "retry" if decision.retry else "release"}
    if decision.report is not None:
        update["guardrail_report"] = decision.report
    if decision.retry:
        update["messages"] = [HumanMessage(content=decision.feedback)]
        update[RETRY_COUNTERS[decision.gate]] = 1
    return update


def collect_answer(state: AgentState):
    last_message = state["messages"][-1]
    is_valid = (
        isinstance(last_message, AIMessage)
        and last_message.content
        and not getattr(last_message, "tool_calls", None)
    )
    answer = last_message.content if is_valid else "Unable to generate an answer."
    return {
        "final_answer": answer,
        "agent_answers": [
            {
                "index": state["question_index"],
                "question": state["question"],
                "answer": answer,
                "guardrail": state.get("guardrail_report", {}),
                "parents_retrieved": sorted(ResearchLedger.from_state(state).retrieved),
            }
        ],
    }


def aggregate_answers(state: State, llm):
    if not state.get("agent_answers"):
        return {"messages": [AIMessage(content="No answers were generated.")]}

    sorted_answers = sorted(state["agent_answers"], key=lambda x: x["index"])
    formatted_answers = ""
    for i, ans in enumerate(sorted_answers, start=1):
        formatted_answers += f"\nAnswer {i}:\n{ans['answer']}\n"

    user_message = HumanMessage(
        content=(
            f"Original user question: {state['originalQuery']}\n"
            f"Retrieved answers:{formatted_answers}"
        )
    )
    synthesis_response = llm.invoke(
        [SystemMessage(content=get_aggregation_prompt()), user_message]
    )
    return {
        "messages": [AIMessage(content=synthesis_response.content)],
        "notices": repeal_notices(_statutes_relied_on(sorted_answers, synthesis_response.content)),
        # Read by summarize_history at the start of the next turn.
        "last_exchange": {
            "question": state["originalQuery"],
            "answer": synthesis_response.content,
        },
    }


def _statutes_relied_on(answers, final_text: str) -> set:
    """Documents behind a turn's answer: parents its research retrieved, plus
    source files the final answer cites (e.g. 'ipc.pdf')."""
    stems = {
        pid.rsplit("_parent_", 1)[0]
        for answer in answers
        for pid in answer.get("parents_retrieved", [])
    }
    stems.update(_CITED_SOURCE_RE.findall(final_text or ""))
    return stems
