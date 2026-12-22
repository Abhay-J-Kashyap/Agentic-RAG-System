import logging
import os

import config
from core.llm_factory import build_embeddings
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

logger = logging.getLogger(__name__)


class VectorDbManager:
    """Thin wrapper over Qdrant plus whichever embedding backend is configured.

    Retrieval mode comes from `config.RETRIEVAL_MODE` ("hybrid" or "dense") and
    the embedding provider from `config.EMBEDDING_PROVIDER` — see
    `core/llm_factory.py`.
    """

    def __init__(self, client: QdrantClient = None, embeddings=None):
        """Both default to the configured backends; pass them to substitute,
        e.g. `QdrantClient(":memory:")` and a fake embedding in tests."""
        self._client = client or self._connect()
        self._dense_embeddings = embeddings or build_embeddings()
        self._sparse_embeddings = None  # built lazily; see sparse_embeddings

    @staticmethod
    def _connect() -> QdrantClient:
        qdrant_url = os.getenv("QDRANT_URL")
        if qdrant_url:
            logger.info("Connecting to Qdrant at %s", qdrant_url)
            return QdrantClient(url=qdrant_url, api_key=os.getenv("QDRANT_API_KEY"))
        logger.info("Connecting to local Qdrant at %s", config.QDRANT_DB_PATH)
        return QdrantClient(path=config.QDRANT_DB_PATH)

    @property
    def client(self) -> QdrantClient:
        return self._client

    @property
    def hybrid(self) -> bool:
        return config.RETRIEVAL_MODE == "hybrid"

    @property
    def retrieval_mode(self) -> RetrievalMode:
        return RetrievalMode.HYBRID if self.hybrid else RetrievalMode.DENSE

    @property
    def sparse_embeddings(self):
        """BM25 sparse encoder, loaded on first use.

        Downloads the model once (~a few MB) via fastembed. Lazy so that dense
        mode never pays the cost and offline unit tests can avoid it.
        """
        if not self.hybrid:
            return None
        if self._sparse_embeddings is None:
            from langchain_qdrant import FastEmbedSparse

            logger.info("Loading sparse model: %s", config.SPARSE_MODEL)
            self._sparse_embeddings = FastEmbedSparse(model_name=config.SPARSE_MODEL)
        return self._sparse_embeddings

    def create_collection(self, collection_name: str) -> None:
        if self._client.collection_exists(collection_name):
            logger.info("Collection already exists: %s", collection_name)
            return

        logger.info(
            "Creating collection: %s (%s / %s, dim=%s)",
            collection_name,
            config.EMBEDDING_PROVIDER,
            config.EMBEDDING_MODEL,
            config.EMBEDDING_DIM,
        )
        # In hybrid mode the dense vector must be NAMED (langchain-qdrant uses
        # the empty string) and a sparse config declared up front. A collection
        # created without sparse_vectors_config cannot be upgraded in place —
        # switching RETRIEVAL_MODE requires `scripts/ingest.py --rebuild`.
        create_kwargs = {
            "collection_name": collection_name,
            "vectors_config": {
                "": qmodels.VectorParams(
                    size=config.EMBEDDING_DIM,
                    distance=qmodels.Distance.COSINE,
                )
            },
        }
        if self.hybrid:
            create_kwargs["sparse_vectors_config"] = {
                config.SPARSE_VECTOR_NAME: qmodels.SparseVectorParams()
            }

        self._client.create_collection(**create_kwargs)
        logger.info(
            "Created collection: %s (mode=%s)", collection_name, config.RETRIEVAL_MODE
        )

    def get_collection(self, collection_name: str) -> QdrantVectorStore:
        """Return a vector store handle.

        Raises rather than returning None: a caller that silently receives None
        fails much later with an unrelated AttributeError.
        """
        try:
            return QdrantVectorStore(
                client=self._client,
                collection_name=collection_name,
                embedding=self._dense_embeddings,
                sparse_embedding=self.sparse_embeddings,
                retrieval_mode=self.retrieval_mode,
                sparse_vector_name=config.SPARSE_VECTOR_NAME,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Unable to open collection '{collection_name}': {exc}"
            ) from exc

    def delete_collection(self, collection_name: str) -> None:
        if self._client.collection_exists(collection_name):
            self._client.delete_collection(collection_name)
            logger.info("Deleted collection: %s", collection_name)

    def assert_mode_matches(self, collection_name: str) -> None:
        """Fail loudly if the collection was indexed in a different mode.

        A dense-built collection has no sparse vector, so hybrid search returns
        wrong or empty results rather than erroring — the worst failure mode.
        """
        if not self._client.collection_exists(collection_name):
            return

        info = self._client.get_collection(collection_name)
        sparse_cfg = getattr(info.config.params, "sparse_vectors", None) or {}
        has_sparse = config.SPARSE_VECTOR_NAME in sparse_cfg

        if self.hybrid and not has_sparse:
            raise RuntimeError(
                f"RETRIEVAL_MODE=hybrid but collection '{collection_name}' was "
                "indexed without sparse vectors. Run: "
                "python scripts/ingest.py --rebuild  (or set RETRIEVAL_MODE=dense)"
            )
        if not self.hybrid and has_sparse:
            logger.warning(
                "Collection '%s' has sparse vectors but RETRIEVAL_MODE=dense — "
                "the BM25 index is being ignored.",
                collection_name,
            )

    def count(self, collection_name: str, source: str = None) -> int:
        """Vectors in the collection, optionally only those from one source."""
        if not self._client.collection_exists(collection_name):
            return 0
        query = self._source_filter(source) if source else None
        return self._client.count(collection_name, count_filter=query, exact=True).count

    def delete_source(self, collection_name: str, source: str) -> None:
        """Delete every vector whose `metadata.source` equals `source`."""
        if not self._client.collection_exists(collection_name):
            return
        self._client.delete(
            collection_name,
            points_selector=qmodels.FilterSelector(filter=self._source_filter(source)),
            wait=True,
        )

    @staticmethod
    def _source_filter(source: str) -> qmodels.Filter:
        return qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="metadata.source", match=qmodels.MatchValue(value=source)
                )
            ]
        )