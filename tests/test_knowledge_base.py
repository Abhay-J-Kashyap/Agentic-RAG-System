"""The knowledge base: one way to put documents into the parent store and Qdrant.

Runs against in-memory Qdrant, a temp directory and a fake embedding, so the
real write paths (chunking, parent files, vectors, cleanup) are exercised with
no network or model download.
"""

import config
import pytest

pytest.importorskip("qdrant_client")
pytest.importorskip("langchain_qdrant")

from core.knowledge_base import KnowledgeBase  # noqa: E402
from db.parent_store_manager import ParentStoreManager  # noqa: E402
from db.vector_db_manager import VectorDbManager  # noqa: E402
from document_chunker import DocumentChunker  # noqa: E402
from langchain_core.embeddings import DeterministicFakeEmbedding  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

DIM = 32
POISON = "EXPLODE"

IPC = """# Chapter XVII

## 378. Theft
Whoever, intending to take dishonestly any movable property out of the
possession of any person without that person's consent, moves that property
is said to commit theft.

## 379. Punishment for theft
Whoever commits theft shall be punished with imprisonment of either
description for a term which may extend to three years, or with fine, or with
both.
"""

CRPC = """# Chapter V

## 41. When police may arrest without warrant
Any police officer may without an order from a Magistrate and without a
warrant arrest any person who has been concerned in any cognizable offence.
"""


class PoisonableEmbedding(DeterministicFakeEmbedding):
    """Fails on any text containing POISON, to simulate an indexing crash."""

    def embed_documents(self, texts):
        if any(POISON in t for t in texts):
            raise RuntimeError("embedding backend failed")
        return super().embed_documents(texts)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RETRIEVAL_MODE", "dense")
    monkeypatch.setattr(config, "EMBEDDING_DIM", DIM)
    vector_db = VectorDbManager(
        client=QdrantClient(":memory:"), embeddings=PoisonableEmbedding(size=DIM)
    )
    parent_store = ParentStoreManager(store_path=tmp_path / "parent_store")
    md_dir = tmp_path / "markdown_docs"
    kb = KnowledgeBase(
        vector_db, parent_store, DocumentChunker(), collection_name="t", markdown_dir=md_dir
    )
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    return kb, md_dir, uploads, vector_db, parent_store


def _write(directory, name, text):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.md"
    path.write_text(text, encoding="utf-8")
    return path


# --- ingest.py path: index() --------------------------------------------------
def test_reindexing_does_not_duplicate_vectors(setup):
    kb, md_dir, *_ = setup
    _write(md_dir, "ipc", IPC)
    kb.index()
    first = kb.stats()
    assert first["vectors"] > 0 and first["parents"] > 0

    kb.index()
    assert kb.stats() == first


def test_index_skips_indexed_documents_and_picks_up_new_ones(setup):
    kb, md_dir, *_ = setup
    _write(md_dir, "ipc", IPC)
    kb.index()

    _write(md_dir, "crpc", CRPC)
    report = kb.index()
    assert report.indexed == ["crpc"]
    assert report.skipped == ["ipc"]


def test_rebuild_replaces_an_edited_document(setup):
    kb, md_dir, *_ = setup
    _write(md_dir, "ipc", IPC)
    kb.index()

    shorter = IPC.split("## 379.")[0]
    path = _write(md_dir, "ipc", shorter)
    report = kb.index(rebuild=True)
    assert report.indexed == ["ipc"]

    # Exactly what the edited text chunks into: nothing left from the old version.
    parents, children = DocumentChunker().create_chunks_single(path)
    stats = kb.stats()
    assert (stats["parents"], stats["vectors"]) == (len(parents), len(children))


def test_failed_document_leaves_nothing_behind_and_retry_is_clean(setup):
    kb, md_dir, *_ = setup
    _write(md_dir, "ipc", IPC.replace("three years", f"three years {POISON}"))
    report = kb.index()
    assert list(report.failed) == ["ipc"]
    assert kb.stats()["vectors"] == 0
    assert kb.stats()["parents"] == 0

    _write(md_dir, "ipc", IPC)
    kb.index()
    recovered = kb.stats()
    kb.index(rebuild=True)
    assert kb.stats() == recovered  # no leftovers from the failed attempt


def test_every_vector_points_at_a_stored_parent(setup):
    kb, md_dir, _, vector_db, parent_store = setup
    _write(md_dir, "ipc", IPC)
    _write(md_dir, "crpc", CRPC)
    kb.index()

    points, _ = vector_db.client.scroll("t", limit=1000, with_payload=True)
    parent_ids = {p.payload["metadata"]["parent_id"] for p in points}
    assert parent_ids
    assert all(parent_store.exists(pid) for pid in parent_ids)


# --- Gradio path: add_files() -------------------------------------------------
def test_upload_adds_a_document_once(setup):
    kb, _, uploads, *_ = setup
    path = _write(uploads, "ipc", IPC)

    assert kb.add_files([str(path)]).indexed == ["ipc"]
    after_first = kb.stats()

    report = kb.add_files([str(path)])
    assert report.skipped == ["ipc"]
    assert kb.stats() == after_first


def test_failed_upload_can_be_retried_without_duplicates(setup):
    kb, md_dir, uploads, *_ = setup
    bad = _write(uploads, "ipc", IPC.replace("three years", f"three years {POISON}"))
    report = kb.add_files([str(bad)])
    assert list(report.failed) == ["ipc"]
    assert not (md_dir / "ipc.md").exists()
    assert kb.stats()["vectors"] == 0

    good = _write(uploads, "ipc", IPC)
    assert kb.add_files([str(good)]).indexed == ["ipc"]
    retried = kb.stats()
    kb.index(rebuild=True)
    assert kb.stats() == retried


def test_unsupported_files_are_ignored(setup):
    kb, _, uploads, *_ = setup
    notes = uploads / "notes.txt"
    notes.write_text("hello", encoding="utf-8")
    report = kb.add_files([str(notes)])
    assert report.indexed == [] and report.skipped == [] and not report.failed


# --- What the rest of the app reads ------------------------------------------
def test_uploaded_statutes_are_listed_immediately(setup):
    kb, md_dir, uploads, *_ = setup
    _write(md_dir, "ipc", IPC)
    kb.index()
    kb.add_files([str(_write(uploads, "crpc", CRPC))])

    assert kb.statutes() == ["crpc", "ipc"]
    assert kb.document_names() == ["crpc.pdf", "ipc.pdf"]


class RecordingLLM:
    """Stands in for the chat model; records what the tools say to the model."""

    def __init__(self):
        self.search_descriptions = []

    def bind_tools(self, tools, **kwargs):
        from langchain_core.runnables import RunnableLambda

        search = next(t for t in tools if t.name == "search_child_chunks")
        self.search_descriptions.append(search.description)
        return RunnableLambda(lambda messages: messages)


def _available_statutes(description):
    line = next(ln for ln in description.splitlines() if "Available:" in ln)
    return line.split("Available:")[1].strip().rstrip(".")


def test_uploaded_statute_reaches_the_search_tool_and_clear_removes_it(setup, tmp_path):
    from core.rag_system import RAGSystem

    _, md_dir, uploads, vector_db, parent_store = setup
    llm = RecordingLLM()
    rag = RAGSystem("t", vector_db=vector_db, parent_store=parent_store, markdown_dir=md_dir, llm=llm)
    rag.initialize()
    checkpointer = rag.agent_graph.checkpointer
    assert _available_statutes(llm.search_descriptions[-1]) == "(none indexed)"

    rag.knowledge_base.add_files([str(_write(uploads, "crpc", CRPC))])
    rag.refresh_tools()
    assert _available_statutes(llm.search_descriptions[-1]) == "crpc"
    assert rag.agent_graph.checkpointer is checkpointer  # conversations survive

    rag.knowledge_base.clear()
    rag.refresh_tools()
    assert _available_statutes(llm.search_descriptions[-1]) == "(none indexed)"


def test_clear_empties_everything(setup):
    kb, md_dir, *_ = setup
    _write(md_dir, "ipc", IPC)
    kb.index()

    kb.clear()
    assert kb.stats() == {"documents": [], "vectors": 0, "parents": 0}
    assert kb.statutes() == []
