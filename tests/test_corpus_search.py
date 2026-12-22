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


# --- Reranking -----------------------------------------------------------------
def _overlap_reranker(calls=None):
    """Scores a hit by how many query words it contains: a stand-in for a
    cross-encoder, which reads query and passage together."""
    def score(query, docs):
        if calls is not None:
            calls.append(len(docs))
        words = set(query.lower().split())
        return [len(words & set(d.page_content.lower().split())) for d in docs]
    return score


@pytest.fixture
def deep_store(monkeypatch):
    """Dense ranking puts the passage that answers the question last."""
    monkeypatch.setattr(config, "RETRIEVAL_MODE", "dense")
    monkeypatch.setattr(config, "SEARCH_SCORE_THRESHOLD", -1.0)
    client = QdrantClient(":memory:")
    client.create_collection("t", vectors_config=qm.VectorParams(size=64, distance=qm.Distance.COSINE))
    vs = QdrantVectorStore(client=client, collection_name="t", embedding=DeterministicFakeEmbedding(size=64),
                           retrieval_mode=RetrievalMode.DENSE)
    vs.add_documents([Document(page_content=f"unrelated filler number {i}", metadata={"source": "ipc.pdf", "parent_id": f"ipc_parent_{i}"})
                      for i in range(12)]
                     + [Document(page_content="punishment for theft is imprisonment up to three years",
                                 metadata={"source": "ipc.pdf", "parent_id": "ipc_parent_99"})])
    return vs


def test_reranker_lifts_the_answer_from_deep_in_the_candidate_pool(deep_store, monkeypatch):
    monkeypatch.setattr(config, "RERANK_CANDIDATES", 20)
    query = "punishment for theft"
    plain = CorpusSearch(deep_store, statutes=["ipc"]).search(query, limit=2)
    reranked = CorpusSearch(deep_store, statutes=["ipc"], reranker=_overlap_reranker()).search(query, limit=2)
    assert "ipc_parent_99" not in _parents(plain)
    assert _parents(reranked)[0] == "ipc_parent_99"
    assert len(reranked.hits) == 2


def test_reranker_scores_a_deeper_pool_than_the_limit(deep_store, monkeypatch):
    monkeypatch.setattr(config, "RERANK_CANDIDATES", 10)
    calls = []
    CorpusSearch(deep_store, statutes=["ipc"], reranker=_overlap_reranker(calls)).search("theft", limit=3)
    assert calls == [10]


def test_a_failing_reranker_falls_back_to_first_stage_order(deep_store):
    def broken(query, docs):
        raise RuntimeError("model failed to load")

    plain = CorpusSearch(deep_store, statutes=["ipc"]).search("punishment for theft", limit=3)
    fallback = CorpusSearch(deep_store, statutes=["ipc"], reranker=broken).search("punishment for theft", limit=3)
    assert _parents(fallback) == _parents(plain)


def test_reranking_is_on_by_default_unless_disabled(monkeypatch):
    from rag_agent import reranker

    monkeypatch.setattr(config, "RERANKER_ENABLED", True)
    assert CorpusSearch(None)._reranker is reranker.score
    monkeypatch.setattr(config, "RERANKER_ENABLED", False)
    assert CorpusSearch(None)._reranker is None
