#!/usr/bin/env python
"""Probe retrieval directly, without running the agent.

Debugging ranking through the chat UI is slow and indirect: every question
costs LLM calls, and the trace only shows the top hit of each search. This
queries the vector store straight and prints ranks, scores and section titles.

    python scripts/probe.py "dishonestly definition Indian Penal Code section 24"
    python scripts/probe.py "dishonestly" --limit 10
    python scripts/probe.py "wrongful gain" --statutes ipc
    python scripts/probe.py "section 24" --expect ipc_parent_44

--expect reports the rank of a specific parent ID, or says it was not
retrieved at all — which is the difference between a ranking problem and an
indexing problem.
"""

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "project"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(_ROOT / ".env")

import config  # noqa: E402
from db.vector_db_manager import VectorDbManager  # noqa: E402
from document_chunker import source_name  # noqa: E402
from utils import configure_logging  # noqa: E402


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("query")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--statutes", nargs="*", help="Narrow to these documents")
    parser.add_argument("--expect", help="Parent ID that SHOULD be retrieved")
    parser.add_argument("--chars", type=int, default=110, help="Preview length")
    parser.add_argument("--quiet", action="store_true", help="Suppress log noise")
    args = parser.parse_args()

    configure_logging("ERROR" if args.quiet else "INFO")

    vector_db = VectorDbManager()
    vector_db.assert_mode_matches(config.CHILD_COLLECTION)
    collection = vector_db.get_collection(config.CHILD_COLLECTION)

    print()
    print(f"  mode       : {config.RETRIEVAL_MODE}")
    print(f"  embeddings : {config.EMBEDDING_PROVIDER} / {config.EMBEDDING_MODEL}")
    if vector_db.hybrid:
        print(f"  sparse     : {config.SPARSE_MODEL}")
    print(f"  threshold  : {config.active_score_threshold()} (mode-aware)")
    print(f"  indexed    : {vector_db.count(config.CHILD_COLLECTION)} child chunks")
    print(f"  query      : {args.query!r}")

    kwargs = {"k": args.limit}
    if args.statutes:
        from qdrant_client.http import models as qmodels

        kwargs["filter"] = qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="metadata.source",
                    match=qmodels.MatchAny(any=[source_name(s) for s in args.statutes]),
                )
            ]
        )
        print(f"  scoped to  : {', '.join(args.statutes)}")

    scored = collection.similarity_search_with_relevance_scores(args.query, **kwargs)

    print()
    print(f"  {'#':>3}  {'score':>7}  {'parent_id':<22}  content")
    print("  " + "-" * 96)

    threshold = config.active_score_threshold()
    found_rank = None
    for rank, (doc, score) in enumerate(scored, 1):
        pid = doc.metadata.get("parent_id", "?")
        if args.expect and pid == args.expect and found_rank is None:
            found_rank = rank
        text = " ".join(doc.page_content.split())[: args.chars]
        mark = " " if score >= threshold else "x"  # x = filtered out by threshold
        print(f"  {rank:>3}{mark} {score:>7.4f}  {pid:<22}  {text}")

    kept = sum(1 for _, s in scored if s >= threshold)
    print()
    print(f"  {kept}/{len(scored)} pass the threshold (rows marked 'x' are dropped)")

    if args.expect:
        print()
        if found_rank:
            print(f"  EXPECTED {args.expect}: found at rank {found_rank}")
            if found_rank > 5:
                print("  -> indexed but outranked. This is a RANKING problem.")
        else:
            print(f"  EXPECTED {args.expect}: NOT in the top {args.limit}")
            print("  -> re-run with a larger --limit. If it never appears, it may")
            print("     not be indexed at all, which is an INGESTION problem.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())