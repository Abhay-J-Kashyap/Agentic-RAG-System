"""CorpusSearch: the one retrieval path, shared by the agent's search tool and
the retrieval eval, so recall numbers describe what the agent actually sees.

In-memory Qdrant with a deterministic fake embedding: a query identical to a
chunk's text scores ~1.0; anything else scores far lower.
"""

from pathlib import Path

import config
import pytest

pytest.importorskip("qdrant_client")
pytest.importorskip("langchain_qdrant")

from langchain_core.documents import Document  # noqa: E402
from langchain_core.embeddings import DeterministicFakeEmbedding  # noqa: E402
from langchain_qdrant import QdrantVectorStore, RetrievalMode  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.http import models as qm  # noqa: E402
from rag_agent.search import CorpusSearch  # noqa: E402

CORPUS = [
    ("theft is defined here", "ipc.pdf", "ipc_parent_1"),
    ("arrest without warrant", "crpc.pdf", "crpc_parent_9"),
    ("civil suit procedure", "cpc.pdf", "cpc_parent_4"),
]


@pytest.fixture
def store(monkeypatch):
    monkeypatch.setattr(config, "RETRIEVAL_MODE", "dense")
    monkeypatch.setattr(config, "SEARCH_SCORE_THRESHOLD", 0.99)
    client = QdrantClient(":memory:")
    client.create_collection("t", vectors_config=qm.VectorParams(size=64, distance=qm.Distance.COSINE))
    vs = QdrantVectorStore(client=client, collection_name="t", embedding=DeterministicFakeEmbedding(size=64),
                           retrieval_mode=RetrievalMode.DENSE)
    vs.add_documents([Document(page_content=c, metadata={"source": s, "parent_id": p}) for c, s, p in CORPUS])
    return vs


def _parents(result):
    return [d.metadata["parent_id"] for d in result.hits]


def test_hits_below_the_score_threshold_are_dropped(store, monkeypatch):
    search = CorpusSearch(store, statutes=["ipc", "crpc", "cpc"])
    assert _parents(search.search("theft is defined here", limit=3)) == ["ipc_parent_1"]

    monkeypatch.setattr(config, "SEARCH_SCORE_THRESHOLD", -1.0)
    assert len(search.search("theft is defined here", limit=3).hits) == 3


def test_scoping_narrows_to_the_named_statutes(store, monkeypatch):
    monkeypatch.setattr(config, "SEARCH_SCORE_THRESHOLD", -1.0)
    result = CorpusSearch(store, statutes=["ipc", "crpc", "cpc"]).search("x", limit=3, statutes=["CrPC.pdf"])
    assert _parents(result) == ["crpc_parent_9"]
    assert result.notes == []


def test_empty_scoped_search_widens_and_says_so(store):
    result = CorpusSearch(store, statutes=["ipc", "crpc", "cpc"]).search(
        "theft is defined here", limit=3, statutes=["crpc"]
    )
    assert _parents(result) == ["ipc_parent_1"]
    assert any("full corpus" in note for note in result.notes)


def test_unknown_statutes_are_ignored_with_a_note(store):
    result = CorpusSearch(store, statutes=["ipc", "crpc"]).search(
        "theft is defined here", limit=3, statutes=["bns"]
    )
    assert _parents(result) == ["ipc_parent_1"]
    assert any("IGNORED_UNKNOWN_STATUTES: bns" in note for note in result.notes)


def test_retrieval_eval_uses_the_same_search(store, monkeypatch):
    """The eval used collection.similarity_search directly, skipping the
    threshold: below-threshold chunks counted as retrieved."""
    dotenv = pytest.importorskip("dotenv")
    # Never load the developer's real .env into the test process.
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "evals"))
    import run_eval

    rows = [
        {"question": "theft is defined here", "answer": "theft is defined here", "dataset": "ipc_qa.json"},
        # Only a below-threshold chunk contains these words.
        {"question": "something unrelated", "answer": "civil suit procedure", "dataset": "cpc_qa.json"},
    ]
    summary = run_eval.eval_retrieval(rows, k=3, overlap_threshold=0.5,
                                      search=CorpusSearch(store, statutes=["ipc", "crpc", "cpc"]))["summary"]
    assert summary["recall_at_3"] == 0.5
    assert summary["score_threshold"] == 0.99
