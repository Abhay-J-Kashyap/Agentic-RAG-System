"""Statute scoping must narrow searches WITHOUT breaking cross-statute questions.

Indian legal questions routinely span statutes ("what is the offence and how do
I report it" = IPC + CrPC). A hard filter would silently amputate half the
answer, so scoping is an optional argument the agent opts into, with automatic
widening when a scoped search finds nothing.
"""

import tempfile

import pytest
from db.parent_store_manager import ParentStoreManager
from rag_agent.tools import ToolFactory

qdrant = pytest.importorskip("qdrant_client")
pytest.importorskip("langchain_qdrant")

from langchain_core.documents import Document  # noqa: E402
from langchain_core.embeddings import DeterministicFakeEmbedding  # noqa: E402
from langchain_qdrant import QdrantVectorStore, RetrievalMode  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.http import models as qm  # noqa: E402

CORPUS = [
    ("theft is defined here", "ipc.pdf", "ipc_parent_1"),
    ("theft reporting procedure", "crpc.pdf", "crpc_parent_1"),
    ("civil suit about theft", "cpc.pdf", "cpc_parent_1"),
]


def _factory(docs=CORPUS):
    client = QdrantClient(path=tempfile.mkdtemp() + "/qd")
    client.create_collection(
        "t", vectors_config=qm.VectorParams(size=64, distance=qm.Distance.COSINE)
    )
    store = QdrantVectorStore(
        client=client,
        collection_name="t",
        embedding=DeterministicFakeEmbedding(size=64),
        retrieval_mode=RetrievalMode.DENSE,
    )
    store.add_documents(
        [Document(page_content=c, metadata={"source": s, "parent_id": p}) for c, s, p in docs]
    )
    return ToolFactory(
        store,
        parent_store=ParentStoreManager(store_path=tempfile.mkdtemp()),
        statutes=["ipc", "crpc", "cpc"],
    )


def _sources(out):
    return sorted({ln.split(": ", 1)[1] for ln in out.split("\n") if ln.startswith("File Name")})


@pytest.fixture
def search():
    return _factory().create_tools()[0]


# --- the regression this must never cause -----------------------------------
def test_omitting_statutes_searches_everything(search):
    """Cross-statute questions depend on this. Non-negotiable."""
    assert len(_sources(search.invoke({"query": "theft", "limit": 10}))) > 1


def test_multiple_statutes_can_be_scoped_together(search):
    got = _sources(search.invoke({"query": "theft", "statutes": ["ipc", "crpc"], "limit": 10}))
    assert "ipc.pdf" in got and "crpc.pdf" in got


def test_wrongly_scoped_search_widens_instead_of_dead_ending():
    """A mis-guessed scope must not look like 'the corpus has no answer'."""
    factory = _factory([("arrest without warrant", "crpc.pdf", "crpc_parent_9")])
    out = factory.create_tools()[0].invoke({"query": "arrest without warrant", "statutes": ["ipc"]})
    assert "NO_RELEVANT_CHUNKS" not in out
    assert "crpc.pdf" in out
    assert "full corpus" in out, "the model must be told the scope was widened"


# --- narrowing still works ---------------------------------------------------
def test_single_statute_scope_excludes_others(search):
    assert _sources(search.invoke({"query": "theft", "statutes": ["ipc"], "limit": 10})) == ["ipc.pdf"]


@pytest.mark.parametrize("name", ["IPC", "ipc.pdf", "  Ipc  ", "ipc.md"])
def test_statute_names_are_forgiving(search, name):
    """Results show 'ipc.pdf', so the model will often echo that back."""
    assert _sources(search.invoke({"query": "theft", "statutes": [name], "limit": 10})) == ["ipc.pdf"]


def test_unknown_statute_is_reported_but_does_not_lose_results(search):
    out = search.invoke({"query": "theft", "statutes": ["bns"], "limit": 10})
    assert "IGNORED_UNKNOWN_STATUTES" in out
    assert "cpc, crpc, ipc" in out, "must list what IS available"
    assert len(_sources(out)) > 1, "an unknown scope must not silently filter everything out"


def test_statutes_is_visible_to_the_model(search):
    assert "statutes" in search.args
    assert "OMIT THIS unless the question names a statute" in search.description


def test_available_statutes_appear_in_the_description(search):
    for name in ("ipc", "crpc", "cpc"):
        assert name in search.description


def test_statutes_discovered_from_corpus_when_not_supplied(tmp_path, monkeypatch):
    import config

    (tmp_path / "ipc.md").write_text("# x", encoding="utf-8")
    (tmp_path / "mva.md").write_text("# x", encoding="utf-8")
    monkeypatch.setattr(config, "MARKDOWN_DIR", str(tmp_path))
    assert ToolFactory._discover_statutes() == ["ipc", "mva"]