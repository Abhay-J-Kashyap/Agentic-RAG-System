import json
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Iterator, List

import config
from core.conversations import open_conversations
from core.knowledge_base import KnowledgeBase
from core.observability import Observability
from core.turn_stream import Notice, to_events
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage
from db.parent_store_manager import ParentStoreManager
from db.vector_db_manager import VectorDbManager
from core.llm_factory import build_chat_model
from document_chunker import DocumentChunker
from rag_agent.graph import create_agent_graph
from rag_agent.tools import ToolFactory

logger = logging.getLogger(__name__)
# One JSON line per turn: what it cost and how review went.
turn_logger = logging.getLogger("rag.turn")


class _TurnCounter(BaseCallbackHandler):
    """Counts LLM and tool calls across a turn, sub-agents included."""

    def __init__(self):
        self.llm_calls = self.tool_calls = 0
        self._lock = threading.Lock()

    def on_chat_model_start(self, serialized, messages, **kwargs):
        with self._lock:
            self.llm_calls += 1

    def on_llm_start(self, serialized, prompts, **kwargs):
        with self._lock:
            self.llm_calls += 1

    def on_tool_start(self, serialized, input_str, **kwargs):
        with self._lock:
            self.tool_calls += 1


@dataclass
class TurnResult:
    answer: str
    # True when the agent asked a clarifying question; the caller's next
    # message in the same session is taken as the reply.
    awaiting_clarification: bool = False
    guardrail: List[dict] = field(default_factory=list)
    # Shown beside the answer, e.g. that a statute it relies on was repealed.
    notices: List[str] = field(default_factory=list)
    # seconds, llm_calls, tool_calls, sub_questions, guardrail verdicts.
    metrics: dict = field(default_factory=dict)


class RAGSystem:
    """Owns the models, stores and compiled graph, and runs turns.

    Every surface runs a turn through `ask()` (one result) or `stream()`
    (typed events, see core/turn_stream.py); none drives the graph itself.
    A single instance is shared across requests. Conversation state is keyed
    by `thread_id`, which callers pass per session.
    """

    def __init__(
        self,
        collection_name: str = config.CHILD_COLLECTION,
        *,
        vector_db: VectorDbManager = None,
        parent_store: ParentStoreManager = None,
        markdown_dir=config.MARKDOWN_DIR,
        llm=None,
        conversations: str = None,
    ):
        """Dependencies default to the configured backends; tests pass
        in-memory substitutes."""
        self.collection_name = collection_name
        self.vector_db = vector_db or VectorDbManager()
        self.parent_store = parent_store or ParentStoreManager()
        self.knowledge_base = KnowledgeBase(
            self.vector_db, self.parent_store, DocumentChunker(), collection_name, markdown_dir
        )
        self.observability = Observability()
        self.agent_graph = None
        self.recursion_limit = config.GRAPH_RECURSION_LIMIT
        # Default thread for single-user surfaces such as the Gradio app.
        self.thread_id = str(uuid.uuid4())
        self._llm = llm
        # Outlives graph rebuilds, so refresh_tools() keeps conversations.
        # SQLite by default, so conversations also survive restarts.
        self._checkpointer, self.sessions, self._close_conversations = open_conversations(
            conversations or config.CONVERSATIONS_DB
        )

    def initialize(self) -> None:
        self.vector_db.create_collection(self.collection_name)
        self.vector_db.assert_mode_matches(self.collection_name)

        indexed = self.vector_db.count(self.collection_name)
        if indexed == 0:
            logger.warning(
                "Collection '%s' is empty — run `python scripts/ingest.py` before querying.",
                self.collection_name,
            )
        else:
            logger.info("Collection '%s' holds %s child chunks", self.collection_name, indexed)
        stale = self.knowledge_base.staleness()
        if stale:
            logger.warning(
                "The index is out of date — run `python scripts/ingest.py` "
                "(add --rebuild if settings changed):\n  %s",
                "\n  ".join(stale),
            )

        if self._llm is None:
            self._llm = build_chat_model(streaming=True)
        self.refresh_tools()
        if config.SESSION_TTL_DAYS > 0:
            pruned = self.prune_sessions(config.SESSION_TTL_DAYS)
            if pruned:
                logger.info("Deleted %s session(s) unused for %s+ days", len(pruned), config.SESSION_TTL_DAYS)
        logger.info(
            "RAG system ready (llm=%s/%s, embeddings=%s/%s)",
            config.LLM_PROVIDER,
            config.LLM_MODEL,
            config.EMBEDDING_PROVIDER,
            config.EMBEDDING_MODEL,
        )

    @property
    def ready(self) -> bool:
        return self.agent_graph is not None

    def ask(self, question: str, thread_id: str = None) -> TurnResult:
        """Run one turn to completion."""
        cfg, counter, started = self._start_turn(thread_id)
        result = self.agent_graph.invoke(self._turn_input(cfg, question), config=cfg)
        reports = [a["guardrail"] for a in result.get("agent_answers", []) if a.get("guardrail")]
        paused = bool(self.agent_graph.get_state(cfg).next)
        return TurnResult(
            answer=result["messages"][-1].content,
            awaiting_clarification=paused,
            guardrail=reports,
            notices=[] if paused else list(result.get("notices") or []),
            metrics=self._finish_turn(cfg, counter, started, result, paused),
        )

    def stream(self, question: str, thread_id: str = None) -> Iterator[object]:
        """Run one turn, yielding Analysis / ToolStarted / ToolFinished /
        AnswerText events as they happen."""
        cfg, counter, started = self._start_turn(thread_id)
        # subgraphs=True: the research agent is a subgraph, and without it only
        # its final state is streamed, after compression may have deleted tool
        # results and with never-run calls left dangling.
        for namespace, (chunk, metadata) in self.agent_graph.stream(
            self._turn_input(cfg, question), config=cfg, stream_mode="messages", subgraphs=True
        ):
            yield from to_events(namespace, chunk, metadata)

        final = self.agent_graph.get_state(cfg)
        self._finish_turn(cfg, counter, started, final.values, bool(final.next))
        if not final.next:  # finished, not paused on a clarifying question
            for text in final.values.get("notices") or []:
                yield Notice(text)

    def _start_turn(self, thread_id):
        cfg = self.get_config(thread_id)
        counter = _TurnCounter()
        cfg["callbacks"] = list(cfg.get("callbacks") or []) + [counter]
        self.sessions.touch(cfg["configurable"]["thread_id"])
        return cfg, counter, time.time()

    @staticmethod
    def _finish_turn(cfg, counter, started, values, paused) -> dict:
        answers = [] if paused else list(values.get("agent_answers") or [])
        metrics = {
            "thread_id": cfg["configurable"]["thread_id"],
            "seconds": round(time.time() - started, 2),
            "llm_calls": counter.llm_calls,
            "tool_calls": counter.tool_calls,
            "sub_questions": len(answers),
            "guardrail": [(a.get("guardrail") or {}).get("passed") for a in answers],
            "awaiting_clarification": paused,
        }
        turn_logger.info(json.dumps(metrics))
        return metrics

    def _turn_input(self, cfg: dict, question: str):
        """Graph input for a new turn, or None to resume a paused one.

        When the graph is paused on a clarifying question, the message is the
        user's reply: it is added to the paused state and the run resumes,
        instead of starting a fresh turn that would discard the question.
        """
        message = HumanMessage(content=question.strip())
        if self.agent_graph.get_state(cfg).next:
            self.agent_graph.update_state(cfg, {"messages": [message]})
            return None
        return {"messages": [message]}

    def prune_sessions(self, older_than_days: float) -> list:
        """Delete conversations unused for `older_than_days`; returns their IDs."""
        stale = self.sessions.stale(older_than_days)
        for thread_id in stale:
            self._checkpointer.delete_thread(thread_id)
            self.sessions.forget(thread_id)
        return stale

    def close(self) -> None:
        """Release the conversation store (SQLite connections)."""
        self._close_conversations()

    def refresh_tools(self) -> None:
        """Rebuild the agent around the knowledge base as it is now.

        The search tool's description lists the statutes it can scope to, and
        that text is fixed when the tools are bound. Call this after documents
        are added or cleared so new statutes are searchable by name.
        """
        collection = self.vector_db.get_collection(self.collection_name)
        tools = ToolFactory(
            collection,
            parent_store=self.parent_store,
            statutes=self.knowledge_base.statutes(),
        ).create_tools()
        self.agent_graph = create_agent_graph(self._llm, tools, checkpointer=self._checkpointer)

    def get_config(self, thread_id: str = None) -> dict:
        cfg = {
            "configurable": {"thread_id": thread_id or self.thread_id},
            "recursion_limit": self.recursion_limit,
        }
        handler = self.observability.get_handler()
        if handler:
            cfg["callbacks"] = [handler]
        return cfg

    def reset_thread(self, thread_id: str = None) -> str:
        """Drop a conversation's checkpoint and return a fresh thread ID."""
        target = thread_id or self.thread_id
        try:
            self._checkpointer.delete_thread(target)
        except Exception as exc:
            logger.debug("Could not delete thread %s: %s", target, exc)
        self.sessions.forget(target)
        if thread_id is None or thread_id == self.thread_id:
            self.thread_id = str(uuid.uuid4())
            return self.thread_id
        return str(uuid.uuid4())
