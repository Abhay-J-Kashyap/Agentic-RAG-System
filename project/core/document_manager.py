import logging
import shutil
from pathlib import Path

import config
from utils import pdfs_to_markdowns

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".pdf", ".md"}


class DocumentManager:
    """Ingest, list and clear documents in the knowledge base."""

    def __init__(self, rag_system):
        self.rag_system = rag_system
        self.markdown_dir = Path(config.MARKDOWN_DIR)
        self.markdown_dir.mkdir(parents=True, exist_ok=True)

    def add_documents(self, document_paths, progress_callback=None):
        if not document_paths:
            return 0, 0

        if isinstance(document_paths, str):
            document_paths = [document_paths]
        document_paths = [
            p for p in document_paths if p and Path(p).suffix.lower() in SUPPORTED_SUFFIXES
        ]
        if not document_paths:
            return 0, 0

        added = skipped = 0
        for i, doc_path in enumerate(document_paths):
            if progress_callback:
                progress_callback((i + 1) / len(document_paths), f"Processing {Path(doc_path).name}")

            doc_name = Path(doc_path).stem
            md_path = self.markdown_dir / f"{doc_name}.md"

            if md_path.exists():
                logger.info("Skipping %s — already in knowledge base", doc_name)
                skipped += 1
                continue

            try:
                if Path(doc_path).suffix.lower() == ".md":
                    shutil.copy(doc_path, md_path)
                else:
                    pdfs_to_markdowns(str(doc_path), overwrite=False)

                parent_chunks, child_chunks = self.rag_system.chunker.create_chunks_single(md_path)
                if not child_chunks:
                    logger.warning("No chunks produced from %s", doc_name)
                    skipped += 1
                    continue

                collection = self.rag_system.vector_db.get_collection(
                    self.rag_system.collection_name
                )
                collection.add_documents(child_chunks)
                self.rag_system.parent_store.save_many(parent_chunks)

                logger.info(
                    "Indexed %s: %s parents, %s children",
                    doc_name,
                    len(parent_chunks),
                    len(child_chunks),
                )
                added += 1
            except Exception:
                logger.exception("Error processing %s", doc_path)
                # Leave no half-ingested markdown behind.
                md_path.unlink(missing_ok=True)
                skipped += 1

        return added, skipped

    def get_markdown_files(self):
        if not self.markdown_dir.exists():
            return []
        return sorted(f"{p.stem}.pdf" for p in self.markdown_dir.glob("*.md"))

    def clear_all(self):
        if self.markdown_dir.exists():
            shutil.rmtree(self.markdown_dir)
        self.markdown_dir.mkdir(parents=True, exist_ok=True)

        self.rag_system.parent_store.clear_store()
        self.rag_system.vector_db.delete_collection(self.rag_system.collection_name)
        self.rag_system.vector_db.create_collection(self.rag_system.collection_name)
        logger.info("Knowledge base cleared")
