import logging
import re
from typing import List, Literal, Set

import config
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.types import Command
from utils import estimate_context_tokens

from . import guardrail
from .graph_state import AgentState, State
from .prompts import (
    get_aggregation_prompt,
    get_context_compression_prompt,
    get_conversation_summary_prompt,
    get_fallback_response_prompt,
    get_orchestrator_prompt,
    get_rewrite_query_prompt,
)
from .schemas import QueryAnalysis

logger = logging.getLogger(__name__)

GUARDRAIL_MARKER = "SYSTEM GUARDRAIL TRIGGERED"
PARENT_GATE_MARKER = "SYSTEM RETRIEVAL GATE TRIGGERED"
# Any of these appended as a HumanMessage sends the draft back for a rewrite.
RETRY_MARKERS = (GUARDRAIL_MARKER, PARENT_GATE_MARKER)

# search_child_chunks formats each hit as "Parent ID: <id>". This is how the
# gate learns which parents were on offer.
_OFFERED_PARENT_RE = re.compile(r"Parent ID:\s*(\S+)")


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
    start_of_turn = {"agent_answers": [{"__reset__": True}], "last_exchange": {}}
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

def format_retrieval_ledger(state: AgentState) -> str:
    """Render what this agent has already done, for injection into the prompt.

    Previously this block was only appended to the compressed summary, so it
    reached the model ONLY when the token budget was exceeded. Short
    conversations never compress, so the model never learned what it had
    already run and re-issued identical searches and parent fetches — observed
    burning ~30% of the tool budget on exact duplicates.

    Also lists parents that search offered but the agent has not yet fetched,
    which doubles as a nudge toward the step it most often skips (and supplies
    IDs that are guaranteed to pass the retrieve_parent_chunks gate).
    """
    keys = state.get("retrieval_keys", set()) or set()
    searches = sorted(k[len("search::") :] for k in keys if k.startswith("search::"))
    retrieved = {k[len("parent::") :] for k in keys if k.startswith("parent::")}
    offered = set(state.get("offered_parent_ids", set()) or set())
    pending = sorted(offered - retrieved)

    if not (searches or retrieved or pending):
        return ""

    lines = ["[ALREADY EXECUTED — DO NOT REPEAT]"]
    if searches:
        lines.append("\nSearch queries already run:")
        lines += [f"- {q}" for q in searches]
    if retrieved:
        lines.append("\nParent sections already retrieved:")
        lines += [f"- {p}" for p in sorted(retrieved)]
    if pending:
        lines.append(
            "\nParent IDs offered by search but NOT yet retrieved "
            "(fetch these before answering):"
        )
        lines += [f"- {p}" for p in pending[:12]]
    return "\n".join(lines)

def orchestrator(state: AgentState, llm_with_tools):
    context_summary = state.get("context_summary", "").strip()
    sys_msg = SystemMessage(content=get_orchestrator_prompt())
    summary_injection = (
        [HumanMessage(content=f"[COMPRESSED CONTEXT FROM PRIOR RESEARCH]\n\n{context_summary}")]
        if context_summary
        else []
    )

    # Injected on EVERY turn, not just after compression — see
    # format_retrieval_ledger for why.
    ledger = format_retrieval_ledger(state)
    ledger_injection = [HumanMessage(content=ledger)] if ledger else []
    preamble = summary_injection + ledger_injection

    first_turn = not state.get("messages")
    if first_turn:
        human_msg = HumanMessage(content=state["question"])
        force_search = HumanMessage(
            content="YOU MUST CALL 'search_child_chunks' AS THE FIRST STEP TO ANSWER THIS QUESTION."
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
    unique_contents = _unique_tool_contents(state["messages"])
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

    new_ids: Set[str] = set()
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                if tc["name"] == "retrieve_parent_chunks":
                    raw = tc["args"].get("parent_id") or []
                    if isinstance(raw, str):
                        new_ids.add(f"parent::{raw}")
                    else:
                        new_ids.update(f"parent::{r}" for r in raw)
                elif tc["name"] == "search_child_chunks":
                    query = tc["args"].get("query", "")
                    if query:
                        new_ids.add(f"search::{query}")
            break

    updated_ids = state.get("retrieval_keys", set()) | new_ids

    # Record which parents the search results put on the table. Collected here
    # because compress_context deletes the raw ToolMessages afterwards.
    offered: Set[str] = set(state.get("offered_parent_ids", set()))
    for msg in messages:
        if isinstance(msg, ToolMessage):
            offered.update(_OFFERED_PARENT_RE.findall(str(msg.content)))

    tokens_messages = estimate_context_tokens(messages)
    tokens_summary = estimate_context_tokens(
        [HumanMessage(content=state.get("context_summary", "") or " ")]
    )
    current_tokens = tokens_messages + tokens_summary

    max_allowed = config.BASE_TOKEN_THRESHOLD + int(tokens_summary * config.TOKEN_GROWTH_FACTOR)

    goto = "compress_context" if current_tokens > max_allowed else "orchestrator"
    return Command(
        update={"retrieval_keys": updated_ids, "offered_parent_ids": offered},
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
    preserved = list(preserved) + _unique_tool_contents(messages)

    return {
        "context_summary": new_summary,
        "raw_evidence": preserved[-config.GUARDRAIL_MAX_PREMISE_CHUNKS :],
        "messages": [RemoveMessage(id=m.id) for m in messages[1:]],
    }


def integrity_check(state: AgentState):
    """Verify the draft answer is grounded in what was actually retrieved.

    Premises are the raw tool outputs still in the message list, plus any raw
    evidence preserved across a compression step. The compressed summary is
    only a last resort — it is lossy, and comparing a summary against a summary
    defeats the purpose of the check.
    """
    if not config.GUARDRAIL_ENABLED:
        return {}

    last_message = state["messages"][-1]
    draft = getattr(last_message, "content", "") or ""
    if not isinstance(last_message, AIMessage) or not draft.strip():
        return {}

    # --- Gate 1: was this answered from parent sections, or from fragments? --
    # Cheaper than the NLI pass and a structural precondition, so it runs
    # first: there is no point scoring the groundedness of an answer we
    # already know is under-sourced.
    gate = _parent_retrieval_gate(state)
    if gate is not None:
        return gate

    # --- Gate 2: is the draft grounded in the retrieved text? ----------------
    retries = state.get("guardrail_retries", 0)
    report_only = retries >= config.MAX_GUARDRAIL_RETRIES or _budget_exhausted(state)

    premises: List[str] = list(state.get("raw_evidence", []) or [])
    premises.extend(_unique_tool_contents(state["messages"]))
    if not premises:
        summary = state.get("context_summary", "").strip()
        if summary:
            premises = [summary]

    try:
        verdict = guardrail.evaluate(premises, draft)
    except Exception as exc:  # model download failure, OOM, etc.
        logger.warning("Guardrail could not run (%s) — passing draft through.", exc)
        return {"guardrail_report": {"passed": None, "reason": f"guardrail error: {exc}"}}

    if verdict.passed:
        logger.info("Guardrail PASS — %s", verdict.reason)
        return {"guardrail_report": verdict.as_dict()}

    if report_only:
        # Still scored and reported, but no retry: either the retry budget or
        # the research budget is gone, so feedback cannot be acted on.
        logger.warning("Guardrail FAIL (report-only) — %s", verdict.reason)
        return {"guardrail_report": verdict.as_dict()}

    logger.warning("Guardrail FAIL — %s (retry %s)", verdict.reason, retries + 1)
    feedback = (
        f"{GUARDRAIL_MARKER}: your draft answer was checked against the retrieved "
        f"source text and rejected — {verdict.reason}.\n\n"
        "Rewrite the answer so that every statement is directly supported by the "
        "retrieved passages. Preserve all obligations, conditions, time limits, "
        "provisos and penalties verbatim. Do not add anything the sources do not "
        "state. If the sources genuinely do not answer the question, say so "
        "explicitly instead of inferring."
    )
    return {
        "messages": [HumanMessage(content=feedback)],
        "guardrail_retries": 1,
        "guardrail_report": verdict.as_dict(),
    }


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
                "parents_retrieved": sorted(
                    key[len("parent::") :]
                    for key in state.get("retrieval_keys", set()) or set()
                    if key.startswith("parent::")
                ),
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
        # Read by summarize_history at the start of the next turn.
        "last_exchange": {
            "question": state["originalQuery"],
            "answer": synthesis_response.content,
        },
    }


# --- Helpers -----------------------------------------------------------------
def _budget_exhausted(state: AgentState) -> bool:
    """True once the agent can no longer act on rejection feedback.

    When this holds, both gates run in report-only mode: they still record a
    verdict (useful for the API response and evals) but never emit retry
    feedback, because there is no budget left to satisfy it. Without this,
    routing fallback_response through integrity_check would loop.
    """
    return (
        state.get("iteration_count", 0) >= config.MAX_ITERATIONS
        or state.get("tool_call_count", 0) >= config.MAX_TOOL_CALLS
    )

def _parent_retrieval_gate(state: AgentState):
    """Reject a draft written from child chunks alone.

    Returns a state update to send the answer back for more retrieval, or None
    to let it proceed.

    Fires only when search results actually offered parent IDs. If every search
    came back empty there is nothing to retrieve, and a legitimate "I cannot
    answer this based on the provided documents" must not be blocked — gating
    that case would loop until the retry cap and then emit a worse answer.
    """
    if not config.REQUIRE_PARENT_RETRIEVAL:
        return None

    offered = state.get("offered_parent_ids", set()) or set()
    if not offered:
        return None  # nothing was found; abstention is a valid answer

    retrieved = {
        key[len("parent::") :]
        for key in state.get("retrieval_keys", set()) or set()
        if key.startswith("parent::")
    }
    if retrieved:
        return None  # at least one full section was pulled

    retries = state.get("parent_gate_retries", 0)
    if retries >= config.MAX_PARENT_GATE_RETRIES or _budget_exhausted(state):
        reason = (
            "budget exhausted; answer built from child chunks only"
            if _budget_exhausted(state)
            else "parent gate exhausted; answer built from child chunks only"
        )
        logger.warning(
            "Parent-retrieval gate releasing unverified (%s). "
            "Offered but never retrieved: %s",
            reason,
            ", ".join(sorted(offered)[:5]),
        )
        return {
            "guardrail_report": {
                "passed": False,
                "reason": reason,
                "offered_parent_ids": sorted(offered)[:10],
            }
        }

    shortlist = sorted(offered)[:8]
    logger.warning(
        "Parent-retrieval gate FAIL (attempt %s) — %s parent(s) offered, none retrieved.",
        retries + 1,
        len(offered),
    )
    feedback = (
        f"{PARENT_GATE_MARKER}: you drafted an answer from search excerpts only. "
        "Those excerpts are ~500-character windows cut out of the middle of a "
        "section; a proviso, exception or time limit sitting just outside the "
        "window will be missing, and an answer built on them can be confidently "
        "wrong.\n\n"
        "Before answering, call 'retrieve_parent_chunks' on the most relevant "
        "IDs below, ONE AT A TIME, and read the full sections:\n"
        + "\n".join(f"- {pid}" for pid in shortlist)
        + "\n\nThen rewrite the answer from the full section text. If the full "
        "sections turn out not to answer the question, say so explicitly."
    )
    return {"messages": [HumanMessage(content=feedback)], "parent_gate_retries": 1}


def _unique_tool_contents(messages) -> List[str]:
    seen, out = set(), []
    for m in messages:
        if isinstance(m, ToolMessage):
            content = str(m.content)
            if content and content not in seen:
                out.append(content)
                seen.add(content)
    return out
