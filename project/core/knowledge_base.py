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
"""

import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

import config
from db.parent_store_manager import ParentStoreManager
from db.vector_db_manager import VectorDbManager
from document_chunker import DocumentChunker, source_name

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".pdf", ".md"}

# progress(fraction_done, message)
Progress = Optional[Callable[[float, str], None]]


@dataclass
class IndexReport:
    indexed: List[str] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)
    failed: Dict[str, str] = field(default_factory=dict)  # document -> error


class KnowledgeBase:
    def __init__(
        self,
        vector_db: VectorDbManager,
        parent_store: ParentStoreManager,
        chunker: DocumentChunker = None,
        collection_name: str = config.CHILD_COLLECTION,
        markdown_dir=config.MARKDOWN_DIR,
    ):
        self._vector_db = vector_db
        self._parents = parent_store
        self._chunker = chunker or DocumentChunker()
        self._collection = collection_name
        self._markdown_dir = Path(markdown_dir)
        self._markdown_dir.mkdir(parents=True, exist_ok=True)

    # --- Writing -------------------------------------------------------------
    def index(self, rebuild: bool = False, progress: Progress = None) -> IndexReport:
        """Index every markdown document. Already-indexed documents are skipped
        unless `rebuild`, which drops the whole index first (markdown is kept)."""
        if rebuild:
            self._drop_index()
        self._vector_db.create_collection(self._collection)

        report = IndexReport()
        docs = self._markdown_files()
        for i, md_path in enumerate(docs, 1):
            name = md_path.stem
            self._progress(progress, i, len(docs), name)
            if self._is_indexed(name):
                report.skipped.append(name)
                continue
            self._index_into(report, md_path)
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
            if not self._index_into(report, md_path):
                # Leave no markdown behind, so the upload can simply be retried.
                md_path.unlink(missing_ok=True)
        return report

    def clear(self) -> None:
        """Remove every document: markdown, parents and vectors."""
        shutil.rmtree(self._markdown_dir, ignore_errors=True)
        self._markdown_dir.mkdir(parents=True, exist_ok=True)
        self._drop_index()
        self._vector_db.create_collection(self._collection)
        logger.info("Knowledge base cleared")

    # --- Reading -------------------------------------------------------------
    def statutes(self) -> List[str]:
        """Document names the search tools can scope to, e.g. ['crpc', 'ipc']."""
        return [p.stem for p in self._markdown_files()]

    def document_names(self) -> List[str]:
        """Documents as users and citations see them, e.g. ['ipc.pdf']."""
        return [source_name(stem) for stem in self.statutes()]

    def stats(self) -> dict:
        return {
            "documents": self.document_names(),
            "vectors": self._vector_db.count(self._collection),
            "parents": self._parents.count(),
        }

    # --- Internals -----------------------------------------------------------
    def _markdown_files(self) -> List[Path]:
        return sorted(self._markdown_dir.glob("*.md"))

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
