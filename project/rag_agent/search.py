"""CorpusSearch: the one retrieval path over the child-chunk collection.

Used by the agent's search tool and by the retrieval eval, so recall numbers
describe what the agent actually sees: the same score threshold, statute
scoping, automatic widening and cross-encoder reranking.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Tuple

import config
from document_chunker import source_name
from langchain_core.documents import Document
from qdrant_client.http import models as qmodels

from . import reranker as _reranker_module

logger = logging.getLogger(__name__)

_DEFAULT = object()


@dataclass(frozen=True)
class SearchResult:
    hits: List[Document]
    # Things the caller (the model) should be told: ignored statute names, or
    # that a scoped search was widened to the full corpus.
    notes: List[str] = field(default_factory=list)


class CorpusSearch:
    def __init__(self, collection, statutes: Optional[Iterable[str]] = None, reranker=_DEFAULT):
        """`collection` is a vector store; `statutes` are the document names
        scoping may name, e.g. ['crpc', 'ipc']. `reranker(query, docs) ->
        scores` defaults to the cross-encoder when RERANKER_ENABLED; None
        keeps first-stage order."""
        self._collection = collection
        self.statutes = sorted(statutes or [])
        if reranker is _DEFAULT:
            reranker = _reranker_module.score if config.RERANKER_ENABLED else None
        self._reranker = reranker

    def resolve_statute(self, name: str) -> Optional[str]:
        """A document name as the corpus spells it ('IPC.pdf' -> 'ipc'), or None."""
        valid, _ = self._normalise([name])
        return valid[0] if valid else None

    def search(self, query: str, limit: int = 5, statutes=None) -> SearchResult:
        """Hits at or above the configured score threshold, best first.

        With `statutes`, the search is narrowed to those documents; if that
        finds nothing it widens to the whole corpus and says so, because the
        scope may simply have been guessed wrong. Backend errors propagate.
        """
        limit = max(1, int(limit or 1))
        selected, unknown = self._normalise(statutes)
        notes = []
        if unknown:
            notes.append(
                f"IGNORED_UNKNOWN_STATUTES: {', '.join(unknown)} "
                f"(available: {', '.join(self.statutes)})"
            )

        hits = self._run(query, limit, self._filter(selected) if selected else None)
        if not hits and selected:
            logger.info("Scoped search (%s) empty — retrying across the full corpus.", ", ".join(selected))
            hits = self._run(query, limit, None)
            if hits:
                notes.append(
                    f"NOTE: nothing matched in {', '.join(selected)}; "
                    "these results come from the full corpus instead."
                )
        return SearchResult(hits=hits, notes=notes)

    def _run(self, query: str, limit: int, qfilter) -> List[Document]:
        pool = max(limit, config.RERANK_CANDIDATES) if self._reranker else limit
        kwargs = {"k": pool}
        if qfilter is not None:
            kwargs["filter"] = qfilter
        scored = self._collection.similarity_search_with_relevance_scores(query, **kwargs)
        threshold = config.active_score_threshold()
        candidates = [doc for doc, score in scored if score >= threshold]
        return self._rerank(query, candidates)[:limit]

    def _rerank(self, query: str, candidates: List[Document]) -> List[Document]:
        if not self._reranker or len(candidates) < 2:
            return candidates
        try:
            scores = self._reranker(query, candidates)
        except Exception as exc:  # model download failure, OOM, ...
            logger.warning("Reranker failed (%s) — keeping first-stage order.", exc)
            return candidates
        order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
        return [candidates[i] for i in order]

    def _normalise(self, statutes) -> Tuple[List[str], List[str]]:
        """(valid, unknown). Case-insensitive; tolerates a '.pdf'/'.md' suffix."""
        if not statutes:
            return [], []
        if isinstance(statutes, str):
            statutes = [statutes]
        known = {s.lower(): s for s in self.statutes}
        valid, unknown = [], []
        for raw in statutes:
            key = re.sub(r"\.(pdf|md)$", "", str(raw).strip(), flags=re.I).lower()
            if key in known:
                valid.append(known[key])
            else:
                unknown.append(str(raw))
        return valid, unknown

    @staticmethod
    def _filter(statutes: List[str]):
        return qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="metadata.source",
                    match=qmodels.MatchAny(any=[source_name(s) for s in statutes]),
                )
            ]
        )
