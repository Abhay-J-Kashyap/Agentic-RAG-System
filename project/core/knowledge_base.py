"""The knowledge base: the one way documents get into, and out of, the corpus.

A document lives in three places that must agree: its markdown in
`markdown_docs/`, its parent sections in the parent store, and its child
vectors in Qdrant. Both entry points (the Gradio upload and
`scripts/ingest.py`) go through this module, so they share one write order,
one cleanup path and one dedupe rule.

Guarantees:
- Indexing a document replaces anything previously indexed for it, so running
  ingestion twice, or retrying a failed upload, never duplicates vectors.
- Parents are written before vectors, so a search hit never points at a
  missing parent section.
- A document that fails part-way leaves no vectors or parents behind.
- The index records what built it (index_manifest.json): the settings that
  shape vectors and chunks, and a content hash per document. An edited
  document is re-indexed, a deleted one is removed, and changed settings stop
  ingestion until --rebuild instead of silently mixing old and new chunks.
"""

import hashlib
import json
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

import config
from db.parent_store_manager import ParentStoreManager
from db.vector_db_manager import VectorDbManager
from document_chunker import CHUNKER_VERSION, DocumentChunker, source_name

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".pdf", ".md"}

# progress(fraction_done, message)
Progress = Optional[Callable[[float, str], None]]


@dataclass
class IndexReport:
    indexed: List[str] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)
    failed: Dict[str, str] = field(default_factory=dict)  # document -> error
    removed: List[str] = field(default_factory=list)  # markdown gone, index cleaned


class IndexSettingsChanged(RuntimeError):
    """The index was built with different settings; it needs --rebuild."""


def index_settings() -> dict:
    """Everything that shapes the vectors and chunks in the index."""
    settings = {
        "EMBEDDING_PROVIDER": config.EMBEDDING_PROVIDER,
        "EMBEDDING_MODEL": config.EMBEDDING_MODEL,
        "EMBEDDING_DIM": config.EMBEDDING_DIM,
        "RETRIEVAL_MODE": config.RETRIEVAL_MODE,
        "CHILD_CHUNK_SIZE": config.CHILD_CHUNK_SIZE,
        "CHILD_CHUNK_OVERLAP": config.CHILD_CHUNK_OVERLAP,
        "MAX_PARENT_SIZE": config.MAX_PARENT_SIZE,
        "HEADERS_TO_SPLIT_ON": [list(h) for h in config.HEADERS_TO_SPLIT_ON],
        "CHUNKER_VERSION": CHUNKER_VERSION,
    }
    if config.RETRIEVAL_MODE == "hybrid":
        settings["SPARSE_MODEL"] = config.SPARSE_MODEL
    return settings


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _Manifest:
    """index_manifest.json: {"settings": {...}, "documents": {name: sha256}}."""

    def __init__(self, path: Path):
        self.path = path
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        self.exists = data is not None
        self.settings = (data or {}).get("settings", {})
        self.documents = dict((data or {}).get("documents", {}))

    def reset(self) -> None:
        self.settings, self.documents, self.exists = index_settings(), {}, True
        self.save()

    def record(self, name: str, digest: str) -> None:
        self.documents[name] = digest
        self.save()

    def forget(self, name: str) -> None:
        if self.documents.pop(name, None) is not None:
            self.save()

    def settings_diff(self) -> List[str]:
        current = index_settings()
        return [
            f"{key}: indexed with {self.settings.get(key)!r}, now {current.get(key)!r}"
            for key in sorted(set(current) | set(self.settings))
            if self.settings.get(key) != current.get(key)
        ]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps({"settings": self.settings, "documents": self.documents}, indent=2),
            encoding="utf-8",
        )


class KnowledgeBase:
    def __init__(
        self,
        vector_db: VectorDbManager,
        parent_store: ParentStoreManager,
        chunker: DocumentChunker = None,
        collection_name: str = config.CHILD_COLLECTION,
        markdown_dir=config.MARKDOWN_DIR,
        manifest_path=None,
    ):
        self._vector_db = vector_db
        self._parents = parent_store
        self._chunker = chunker or DocumentChunker()
        self._collection = collection_name
        self._markdown_dir = Path(markdown_dir)
        self._markdown_dir.mkdir(parents=True, exist_ok=True)
        # Beside markdown_docs/ by default, i.e. index_manifest.json at the repo root.
        self._manifest = _Manifest(Path(manifest_path or self._markdown_dir.parent / "index_manifest.json"))

    # --- Writing -------------------------------------------------------------
    def index(self, rebuild: bool = False, progress: Progress = None) -> IndexReport:
        """Bring the index in line with markdown_docs/.

        New and edited documents are (re)indexed, unchanged ones skipped, and
        documents whose markdown was deleted are removed. Raises
        IndexSettingsChanged if the index was built with different settings;
        `rebuild` drops the whole index first (markdown is kept).
        """
        if rebuild:
            self._drop_index()
            self._manifest.reset()
        else:
            self._load_or_adopt_manifest()
            diff = self._manifest.settings_diff()
            if diff:
                raise IndexSettingsChanged(
                    "The index was built with different settings:\n  "
                    + "\n  ".join(diff)
                    + "\nRe-index everything with: python scripts/ingest.py --rebuild"
                )
        self._vector_db.create_collection(self._collection)

        report = IndexReport()
        docs = self._markdown_files()
        present = {p.stem for p in docs}
        for name in sorted(set(self._manifest.documents) - present):
            self._remove_document(name)
            self._manifest.forget(name)
            report.removed.append(name)

        for i, md_path in enumerate(docs, 1):
            name = md_path.stem
            self._progress(progress, i, len(docs), name)
            digest = _file_hash(md_path)
            if self._manifest.documents.get(name) == digest and self._is_indexed(name):
                report.skipped.append(name)
                continue
            if self._index_into(report, md_path):
                self._manifest.record(name, digest)
            else:
                self._manifest.forget(name)
        return report

    def add_files(self, paths: Iterable[str], progress: Progress = None) -> IndexReport:
        """Add uploaded PDF or markdown files. A document already in the
        knowledge base is skipped; other file types are ignored."""
        self._vector_db.create_collection(self._collection)
        files = [Path(p) for p in (paths or []) if p and Path(p).suffix.lower() in SUPPORTED_SUFFIXES]

        report = IndexReport()
        for i, src in enumerate(files, 1):
            name = src.stem
            self._progress(progress, i, len(files), name)
            md_path = self._markdown_dir / f"{name}.md"
            if md_path.exists():
                report.skipped.append(name)
                continue
            try:
                self._import_markdown(src, md_path)
            except Exception as exc:
                logger.exception("Could not convert %s", src)
                md_path.unlink(missing_ok=True)
                report.failed[name] = str(exc)
                continue
            if self._index_into(report, md_path):
                self._load_or_adopt_manifest()
                self._manifest.record(name, _file_hash(md_path))
            else:
                # Leave no markdown behind, so the upload can simply be retried.
                md_path.unlink(missing_ok=True)
        return report

    def clear(self) -> None:
        """Remove every document: markdown, parents and vectors."""
        shutil.rmtree(self._markdown_dir, ignore_errors=True)
        self._markdown_dir.mkdir(parents=True, exist_ok=True)
        self._drop_index()
        self._manifest.reset()
        self._vector_db.create_collection(self._collection)
        logger.info("Knowledge base cleared")

    # --- Reading -------------------------------------------------------------
    def statutes(self) -> List[str]:
        """Document names the search tools can scope to, e.g. ['crpc', 'ipc']."""
        return [p.stem for p in self._markdown_files()]

    def document_names(self) -> List[str]:
        """Documents as users and citations see them, e.g. ['ipc.pdf']."""
        return [source_name(stem) for stem in self.statutes()]

    def staleness(self) -> List[str]:
        """Why the index no longer matches markdown_docs/ and the settings
        ([] if it does). Shown at startup; fixed by scripts/ingest.py."""
        if not self._manifest.exists:
            return []  # adopted on the next index(); nothing recorded to compare
        reasons = self._manifest.settings_diff()
        docs = {p.stem: p for p in self._markdown_files()}
        for name, path in docs.items():
            recorded = self._manifest.documents.get(name)
            if recorded is None:
                reasons.append(f"{name}: not indexed yet")
            elif recorded != _file_hash(path):
                reasons.append(f"{name}: changed since it was indexed")
        for name in sorted(set(self._manifest.documents) - set(docs)):
            reasons.append(f"{name}: markdown deleted but still indexed")
        return reasons

    def stats(self) -> dict:
        return {
            "documents": self.document_names(),
            "vectors": self._vector_db.count(self._collection),
            "parents": self._parents.count(),
        }

    # --- Internals -----------------------------------------------------------
    def _markdown_files(self) -> List[Path]:
        return sorted(self._markdown_dir.glob("*.md"))

    def _load_or_adopt_manifest(self) -> None:
        """An index built before manifests existed is adopted, not rebuilt:
        documents that already have vectors are recorded as indexed as they
        are now, with the current settings."""
        if self._manifest.exists:
            return
        self._manifest.reset()
        adopted = [p for p in self._markdown_files() if self._is_indexed(p.stem)]
        for path in adopted:
            self._manifest.documents[path.stem] = _file_hash(path)
        self._manifest.save()
        if adopted:
            logger.warning(
                "Adopted an existing index without a manifest (%s document(s)). If it may "
                "have been built with other settings, run: python scripts/ingest.py --rebuild",
                len(adopted),
            )

    def _is_indexed(self, name: str) -> bool:
        return self._vector_db.count(self._collection, source=source_name(name)) > 0

    def _index_into(self, report: IndexReport, md_path: Path) -> bool:
        name = md_path.stem
        try:
            n_parents, n_children = self._index_document(md_path)
        except Exception as exc:
            logger.exception("Indexing %s failed", name)
            report.failed[name] = str(exc)
            return False
        if n_children == 0:
            report.failed[name] = "no chunks produced"
            return False
        logger.info("Indexed %s: %s parents, %s children", name, n_parents, n_children)
        report.indexed.append(name)
        return True

    def _index_document(self, md_path: Path):
        name = md_path.stem
        parents, children = self._chunker.create_chunks_single(md_path)
        self._remove_document(name)  # replace, never append
        if not children:
            return len(parents), 0
        try:
            self._parents.save_many(parents)
            self._vector_db.get_collection(self._collection).add_documents(children)
        except Exception:
            self._remove_document(name)
            raise
        return len(parents), len(children)

    def _remove_document(self, name: str) -> None:
        self._vector_db.delete_source(self._collection, source_name(name))
        self._parents.delete_document(name)

    def _drop_index(self) -> None:
        self._parents.clear_store()
        self._vector_db.delete_collection(self._collection)

    def _import_markdown(self, src: Path, md_path: Path) -> None:
        if src.suffix.lower() == ".md":
            shutil.copyfile(src, md_path)
            return
        from utils import pdf_to_markdown

        written = pdf_to_markdown(src, self._markdown_dir)
        if Path(written) != md_path:
            Path(written).replace(md_path)

    @staticmethod
    def _progress(progress: Progress, i: int, total: int, name: str) -> None:
        if progress:
            progress(i / max(total, 1), f"Processing {name}")
