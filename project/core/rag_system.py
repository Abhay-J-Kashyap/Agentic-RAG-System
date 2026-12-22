import logging
import uuid

import config
from core.knowledge_base import KnowledgeBase
from core.observability import Observability
from langgraph.checkpoint.memory import InMemorySaver
from db.parent_store_manager import ParentStoreManager
from db.vector_db_manager import VectorDbManager
from core.llm_factory import build_chat_model
from document_chunker import DocumentChunker
from rag_agent.graph import create_agent_graph
from rag_agent.tools import ToolFactory

logger = logging.getLogger(__name__)


class RAGSystem:
    """Owns the models, stores and compiled graph.

    A single instance is shared across requests. Conversation state is keyed by
    `thread_id`, which callers pass per session — the instance itself holds no
    per-user conversation state.
    """

    def __init__(
        self,
        collection_name: str = config.CHILD_COLLECTION,
        *,
        vector_db: VectorDbManager = None,
        parent_store: ParentStoreManager = None,
        markdown_dir=config.MARKDOWN_DIR,
        llm=None,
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
        self._checkpointer = InMemorySaver()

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

        if self._llm is None:
            self._llm = build_chat_model(streaming=True)
        self.refresh_tools()
        logger.info(
            "RAG system ready (llm=%s/%s, embeddings=%s/%s)",
            config.LLM_PROVIDER,
            config.LLM_MODEL,
            config.EMBEDDING_PROVIDER,
            config.EMBEDDING_MODEL,
        )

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
            self.agent_graph.checkpointer.delete_thread(target)
        except Exception as exc:
            logger.debug("Could not delete thread %s: %s", target, exc)
        if thread_id is None or thread_id == self.thread_id:
            self.thread_id = str(uuid.uuid4())
            return self.thread_id
        return str(uuid.uuid4())
