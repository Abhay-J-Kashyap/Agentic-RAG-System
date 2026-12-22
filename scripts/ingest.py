#!/usr/bin/env python
"""Build the knowledge base from source documents.

This replaces committing `parent_store/` (2,200+ generated JSON files) and
`qdrant_db/` to git — both are derived artefacts and are rebuilt from
`markdown_docs/` in a few minutes.

    python scripts/ingest.py                  # index anything not yet indexed
    python scripts/ingest.py --rebuild        # wipe and re-index from scratch
    python scripts/ingest.py --pdfs 'docs/*.pdf'
    python scripts/ingest.py --dry-run        # report chunk counts, index nothing
"""

import argparse
import logging
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "project"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(_ROOT / ".env")

import config  # noqa: E402
from db.parent_store_manager import ParentStoreManager  # noqa: E402
from db.vector_db_manager import VectorDbManager  # noqa: E402
from document_chunker import DocumentChunker  # noqa: E402
from utils import configure_logging, pdfs_to_markdowns  # noqa: E402

logger = logging.getLogger("ingest")

BATCH_SIZE = 64


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rebuild", action="store_true", help="Delete the collection and parent store first")
    parser.add_argument("--pdfs", help="Glob of PDFs to convert to markdown before indexing")
    parser.add_argument("--dry-run", action="store_true", help="Chunk and report, but do not index")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    configure_logging()

    if args.pdfs:
        written = pdfs_to_markdowns(args.pdfs, overwrite=args.rebuild)
        logger.info("Converted %s PDF(s) to markdown", len(written))

    md_dir = Path(config.MARKDOWN_DIR)
    md_files = sorted(md_dir.glob("*.md"))
    if not md_files:
        logger.error("No markdown files in %s — nothing to ingest.", md_dir)
        return 1
    logger.info("Found %s source document(s) in %s", len(md_files), md_dir)

    chunker = DocumentChunker()
    parents, children = chunker.create_chunks(str(md_dir))
    logger.info("Produced %s parent chunks and %s child chunks", len(parents), len(children))

    if args.dry_run:
        by_doc = {}
        for pid, _ in parents:
            by_doc[pid.rsplit("_parent_", 1)[0]] = by_doc.get(pid.rsplit("_parent_", 1)[0], 0) + 1
        for doc, count in sorted(by_doc.items()):
            logger.info("  %-24s %4d parents", doc, count)
        logger.info("Dry run — nothing written.")
        return 0

    parent_store = ParentStoreManager()
    vector_db = VectorDbManager()

    if args.rebuild:
        logger.info("Rebuilding from scratch")
        parent_store.clear_store()
        vector_db.delete_collection(config.CHILD_COLLECTION)

    vector_db.create_collection(config.CHILD_COLLECTION)
    collection = vector_db.get_collection(config.CHILD_COLLECTION)

    parent_store.save_many(parents)
    logger.info("Wrote %s parent chunks to %s", len(parents), config.PARENT_STORE_PATH)

    # Embeddings go through a rate-limited API, so batch and report progress.
    started = time.time()
    for i in range(0, len(children), args.batch_size):
        batch = children[i : i + args.batch_size]
        collection.add_documents(batch)
        done = min(i + args.batch_size, len(children))
        logger.info("Embedded %s/%s child chunks (%.0fs elapsed)", done, len(children), time.time() - started)

    logger.info(
        "Done in %.0fs. Collection '%s' now holds %s vectors.",
        time.time() - started,
        config.CHILD_COLLECTION,
        vector_db.count(config.CHILD_COLLECTION),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
