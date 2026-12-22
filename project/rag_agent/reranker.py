"""Second-stage reranking with a cross-encoder.

First-stage retrieval (dense + BM25) scores the query and each chunk
separately: fast, but rough. A cross-encoder reads the query and a candidate
together and scores how well the passage answers the query, which separates
"the section that defines theft" from "a section that mentions theft".
CorpusSearch fetches RERANK_CANDIDATES first-stage hits and keeps the best
`limit` by this score.

The model loads on first use (not at import), like the guardrail's.
"""

import logging
from functools import lru_cache
from typing import List, Sequence

import config

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import CrossEncoder

    logger.info("Loading reranker model: %s", config.RERANKER_MODEL)
    return CrossEncoder(config.RERANKER_MODEL)


def score(query: str, docs: Sequence) -> List[float]:
    """Relevance of each document to `query`; higher is better."""
    if not docs:
        return []
    pairs = [(query, doc.page_content) for doc in docs]
    return [float(s) for s in _model().predict(pairs)]
