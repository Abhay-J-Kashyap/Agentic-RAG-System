import logging
import uuid

import config
from core.observability import Observability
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

    def __init__(self, collection_name: str = config.CHILD_COLLECTION):
        self.collection_name = collection_name
        self.vector_db = VectorDbManager()
        self.parent_store = ParentStoreManager()
        self.chunker = DocumentChunker()
        self.observability = Observability()
        self.agent_graph = None
        self.recursion_limit = config.GRAPH_RECURSION_LIMIT
        # Default thread for single-user surfaces such as the Gradio app.
        self.thread_id = str(uuid.uuid4())

    def initialize(self) -> None:
        self.vector_db.create_collection(self.collection_name)
        self.vector_db.assert_mode_matches(self.collection_name)
        collection = self.vector_db.get_collection(self.collection_name)

        indexed = self.vector_db.count(self.collection_name)
        if indexed == 0:
            logger.warning(
                "Collection '%s' is empty — run `python scripts/ingest.py` before querying.",
                self.collection_name,
            )
        else:
            logger.info("Collection '%s' holds %s child chunks", self.collection_name, indexed)

        llm = build_chat_model(streaming=True)

        tools = ToolFactory(collection, parent_store=self.parent_store).create_tools()
        self.agent_graph = create_agent_graph(llm, tools)
        logger.info(
            "RAG system ready (llm=%s/%s, embeddings=%s/%s)",
            config.LLM_PROVIDER,
            config.LLM_MODEL,
            config.EMBEDDING_PROVIDER,
            config.EMBEDDING_MODEL,
        )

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
