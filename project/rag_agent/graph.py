import logging
from functools import partial

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from .edges import (
    route_after_integrity_check,
    route_after_orchestrator_call,
    route_after_rewrite,
)
from .graph_state import AgentState, State
from .nodes import (
    aggregate_answers,
    collect_answer,
    compress_context,
    fallback_response,
    integrity_check,
    orchestrator,
    request_clarification,
    rewrite_query,
    should_compress_context,
    summarize_history,
)

logger = logging.getLogger(__name__)

CITATION_SYSTEM_MESSAGE = """You are an expert Indian legal research assistant.
Answer the user's question using ONLY the provided retrieved context.

CRITICAL CITATION RULES:
1. Cite the source for every claim you make.
2. Use ONLY the file names given in the context metadata (e.g. 'ipc.pdf', 'cpc.pdf').
3. Never generate, invent or guess web URLs, hyperlinks or external sources.
4. If the answer is not contained in the context, say
   "I cannot answer this based on the provided documents."
5. This is research assistance, not legal advice.
"""


def create_agent_graph(llm, tools_list, checkpointer=None):
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", CITATION_SYSTEM_MESSAGE),
            MessagesPlaceholder(variable_name="messages"),
        ]
    )
    llm_with_tools = prompt | llm.bind_tools(tools_list)

    # --- Per-question research subgraph ---
    agent_builder = StateGraph(AgentState)
    agent_builder.add_node("orchestrator", partial(orchestrator, llm_with_tools=llm_with_tools))
    agent_builder.add_node("tools", ToolNode(tools_list))
    agent_builder.add_node("compress_context", partial(compress_context, llm=llm))
    agent_builder.add_node("fallback_response", partial(fallback_response, llm=llm))
    agent_builder.add_node(should_compress_context)
    agent_builder.add_node("integrity_check", integrity_check)
    agent_builder.add_node(collect_answer)

    agent_builder.add_edge(START, "orchestrator")
    agent_builder.add_conditional_edges(
        "orchestrator",
        route_after_orchestrator_call,
        {
            "tools": "tools",
            "fallback_response": "fallback_response",
            "integrity_check": "integrity_check",
        },
    )
    agent_builder.add_edge("tools", "should_compress_context")
    agent_builder.add_edge("compress_context", "orchestrator")
    agent_builder.add_edge("fallback_response", "integrity_check")
    agent_builder.add_conditional_edges(
        "integrity_check",
        route_after_integrity_check,
        {"orchestrator": "orchestrator", "collect_answer": "collect_answer"},
    )
    agent_builder.add_edge("collect_answer", END)
    agent_subgraph = agent_builder.compile()

    # --- Top-level turn graph ---
    graph_builder = StateGraph(State)
    graph_builder.add_node("summarize_history", partial(summarize_history, llm=llm))
    graph_builder.add_node("rewrite_query", partial(rewrite_query, llm=llm))
    graph_builder.add_node(request_clarification)
    graph_builder.add_node("agent", agent_subgraph)
    graph_builder.add_node("aggregate_answers", partial(aggregate_answers, llm=llm))

    graph_builder.add_edge(START, "summarize_history")
    graph_builder.add_edge("summarize_history", "rewrite_query")
    graph_builder.add_conditional_edges("rewrite_query", route_after_rewrite)
    graph_builder.add_edge("request_clarification", "rewrite_query")
    graph_builder.add_edge(["agent"], "aggregate_answers")
    graph_builder.add_edge("aggregate_answers", END)

    agent_graph = graph_builder.compile(
        checkpointer=checkpointer or InMemorySaver(),
        interrupt_before=["request_clarification"],
    )
    logger.info("Agent graph compiled")
    return agent_graph
