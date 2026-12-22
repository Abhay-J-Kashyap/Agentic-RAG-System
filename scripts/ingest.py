#!/usr/bin/env python
"""Build the knowledge base from source documents.

This replaces committing `parent_store/` (2,200+ generated JSON files) and
`qdrant_db/` to git: both are derived artefacts and are rebuilt from
`markdown_docs/` in a few minutes.

    python scripts/ingest.py                  # index new or edited documents
    python scripts/ingest.py --rebuild        # wipe the index and re-index everything
    python scripts/ingest.py --pdfs 'docs/*.pdf'
    python scripts/ingest.py --dry-run        # report chunk counts, index nothing

Safe to re-run: unchanged documents are skipped, edited ones re-indexed (never
duplicated), and documents whose markdown was deleted are removed. If the index
was built with different settings (embedding model, chunk sizes, ...), it stops
and asks for --rebuild.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "project"))

import config  # noqa: E402
from document_chunker import DocumentChunker  # noqa: E402
from utils import configure_logging, pdfs_to_markdowns  # noqa: E402

logger = logging.getLogger("ingest")


def dry_run(md_files) -> int:
    chunker = DocumentChunker()
    total_parents = total_children = 0
    for md_path in md_files:
        parents, children = chunker.create_chunks_single(md_path)
        total_parents += len(parents)
        total_children += len(children)
        logger.info("  %-24s %5d parents %6d children", md_path.stem, len(parents), len(children))
    logger.info("Total: %s parents, %s children. Dry run: nothing written.", total_parents, total_children)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rebuild", action="store_true", help="Drop the whole index first, then re-index every document")
    parser.add_argument("--pdfs", help="Glob of PDFs to convert to markdown before indexing")
    parser.add_argument("--dry-run", action="store_true", help="Chunk and report, but do not index")
    args = parser.parse_args()

    configure_logging()

    if args.pdfs:
        written = pdfs_to_markdowns(args.pdfs, overwrite=args.rebuild)
        logger.info("Converted %s PDF(s) to markdown", len(written))

    md_files = sorted(Path(config.MARKDOWN_DIR).glob("*.md"))
    if not md_files:
        logger.error("No markdown files in %s: nothing to ingest.", config.MARKDOWN_DIR)
        return 1
    logger.info("Found %s source document(s) in %s", len(md_files), config.MARKDOWN_DIR)

    if args.dry_run:
        return dry_run(md_files)

    # Imported here so --dry-run never loads the embedding model.
    from core.knowledge_base import IndexSettingsChanged, KnowledgeBase
    from db.parent_store_manager import ParentStoreManager
    from db.vector_db_manager import VectorDbManager

    kb = KnowledgeBase(VectorDbManager(), ParentStoreManager(), DocumentChunker())
    if args.rebuild:
        logger.info("Rebuilding the index from scratch")

    started = time.time()
    try:
        report = kb.index(
            rebuild=args.rebuild,
            progress=lambda frac, msg: logger.info("[%3.0f%%] %s (%.0fs)", frac * 100, msg, time.time() - started),
        )
    except IndexSettingsChanged as exc:
        logger.error("%s", exc)
        return 1

    stats = kb.stats()
    logger.info(
        "Done in %.0fs. Indexed %s, skipped %s (unchanged), removed %s, failed %s. "
        "Collection '%s' holds %s vectors; parent store holds %s sections.",
        time.time() - started,
        len(report.indexed),
        len(report.skipped),
        len(report.removed),
        len(report.failed),
        config.CHILD_COLLECTION,
        stats["vectors"],
        stats["parents"],
    )
    for name, error in report.failed.items():
        logger.error("  %s: %s", name, error)
    return 1 if report.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
