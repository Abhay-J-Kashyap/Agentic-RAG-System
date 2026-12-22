import glob
import logging
import os
import re
from typing import Annotated, List, Optional

import config
from db.parent_store_manager import InvalidParentIdError, ParentStoreManager
from document_chunker import source_name
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from qdrant_client.http import models as qmodels
logger = logging.getLogger(__name__)

MAX_SEARCH_LIMIT = 10


class ToolFactory:
    """Builds the retrieval tools bound to a specific collection."""

    def __init__(self, collection, parent_store: ParentStoreManager = None, statutes=None):
        self.collection = collection
        self.parent_store_manager = parent_store or ParentStoreManager()
        # `is not None`: an empty knowledge base is a real answer, not "unknown".
        self.statutes = sorted(statutes) if statutes is not None else self._discover_statutes()

    @staticmethod
    def _discover_statutes() -> List[str]:
        """Derive the corpus vocabulary from the markdown sources."""
        try:
            return sorted(
                os.path.splitext(os.path.basename(p))[0]
                for p in glob.glob(os.path.join(config.MARKDOWN_DIR, "*.md"))
            )
        except Exception:  # pragma: no cover - unreadable dir
            return []

    def _normalise_statutes(self, statutes) -> (List[str], List[str]):
        """Return (valid, unknown). Case-insensitive, tolerates a '.pdf'/'.md' suffix."""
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

    def _build_filter(self, statutes: List[str]):
        return qmodels.Filter(
            must=[qmodels.FieldCondition(
                key="metadata.source",
                match=qmodels.MatchAny(any=[source_name(s) for s in statutes]),
            )]
        )

    def _format_hits(self, docs) -> str:
        return "\n\n".join(
            f"Parent ID: {doc.metadata.get('parent_id', '')}\n"
            f"File Name: {doc.metadata.get('source', '')}\n"
            f"Content: {doc.page_content.strip()}"
            for doc in docs
        )

    def _run_search(self, query: str, limit: int, qfilter=None):
        kwargs = {"k": limit}
        if qfilter is not None:
            kwargs["filter"] = qfilter
        scored = self.collection.similarity_search_with_relevance_scores(query, **kwargs)
        return [doc for doc, score in scored if score >= config.active_score_threshold()]

    def _search_child_chunks(
        self, query: str, limit: int = 5, statutes: Optional[List[str]] = None) -> str:
        limit = max(1, min(int(limit or 5), MAX_SEARCH_LIMIT))

        selected, unknown = self._normalise_statutes(statutes)
        notes = []
        if unknown:
            notes.append(
                f"IGNORED_UNKNOWN_STATUTES: {', '.join(unknown)} "
                f"(available: {', '.join(self.statutes)})"
            )

        try:
            qfilter = self._build_filter(selected) if selected else None
            results = self._run_search(query, limit, qfilter)

            # A narrowed search that finds nothing must not dead-end the agent:
            # the scope may simply have been guessed wrong. Widen automatically
            # and say so, so the model can see what happened.
            if not results and selected:
                logger.info(
                    "Scoped search (%s) empty — retrying across the full corpus.",
                    ", ".join(selected),
                )
                results = self._run_search(query, limit, None)
                if results:
                    notes.append(
                        f"NOTE: nothing matched in {', '.join(selected)}; "
                        "these results come from the full corpus instead."
                    )

            if not results:
                return "\n".join(notes + ["NO_RELEVANT_CHUNKS"])

            return "\n".join(notes + [self._format_hits(results)]) if notes else self._format_hits(results)
        except Exception as exc:
            logger.exception("Child chunk search failed")
            return f"RETRIEVAL_ERROR: {exc}"

    def _retrieve_parent_chunks(self, parent_id: str, state: Annotated[dict, InjectedState]) -> str:
        """Retrieve the full parent section for a parent ID returned by search.

        Args:
            parent_id: A parent chunk ID, e.g. 'ipc_parent_312'.
        """
        # Parent IDs are predictable by construction ("<doc>_parent_<n>"), which
        # lets a model enumerate the corpus by counting instead of searching —
        # bypassing relevance ranking entirely and burning the tool budget. Only
        # IDs a search actually surfaced may be fetched.
        #
        # `state` is injected by LangGraph and is hidden from the model's tool
        # schema, so this cannot be argued around by the model.
        offered = (state or {}).get("offered_parent_ids") or set()
        if not offered:
            return (
                "SEARCH_REQUIRED: no search results yet, so there are no valid "
                "Parent IDs to retrieve. Call 'search_child_chunks' first and "
                "use only the Parent IDs it returns."
            )
        if parent_id not in offered:
            sample = ", ".join(sorted(offered)[:8])
            return (
                f"UNVERIFIED_PARENT_ID: '{parent_id}' was not returned by any "
                "search, so it must not be guessed. Retrieve only IDs that "
                f"appeared in search results. Available now: {sample}"
            )
        try:
            parent = self.parent_store_manager.load_content(parent_id)
        except InvalidParentIdError:
            return (
                f"INVALID_PARENT_ID: '{parent_id}' is not a valid ID. "
                "Use a Parent ID exactly as returned by search_child_chunks."
            )
        except FileNotFoundError:
            return f"NO_PARENT_DOCUMENT: no stored section for '{parent_id}'."
        except Exception as exc:
            logger.exception("Parent retrieval failed")
            return f"PARENT_RETRIEVAL_ERROR: {exc}"

        return (
            f"Parent ID: {parent.get('parent_id', 'n/a')}\n"
            f"File Name: {parent.get('metadata', {}).get('source', 'unknown')}\n"
            f"Content: {parent.get('content', '').strip()}"
        )

    def _search_description(self) -> str:
        available = ", ".join(self.statutes) if self.statutes else "(none indexed)"
        return (
            "Search the legal corpus and return the most relevant excerpts.\n\n"
            "Args:\n"
            "    query: SHORT keyword query — two to five content words. Prefer\n"
            "        the statutory term itself ('dishonestly', 'wrongful gain')\n"
            "        over a sentence. Do NOT include the statute name, the word\n"
            "        'definition', or a bare section number: matching is partly\n"
            "        lexical, so those common words outrank the term you want\n"
            "        and pull in cross-references from other statutes. Scope with\n"
            "        the `statutes` argument instead of naming the Act in the\n"
            "        query text.\n"
            "    limit: Maximum number of excerpts to return (1-10).\n"
            "    statutes: OPTIONAL list narrowing the search to specific "
            f"documents. Available: {available}.\n"
            "        OMIT THIS unless the question names a statute. Omitting it "
            "searches everything, which is what you want for cross-statute "
            "questions (e.g. an IPC offence and the CrPC procedure for it).\n"
            "        For a cross-statute question, prefer one unfiltered search, "
            "or several scoped searches (one per statute) — never a single "
            "search scoped to only part of what was asked.\n"
            "        If a scoped search finds nothing, it automatically widens "
            "to the whole corpus and tells you it did."
        )

    def create_tools(self) -> List:
        # The description is built at runtime so the available statute names
        # come from the actual corpus, not a hardcoded list that goes stale
        # when a document is added through the UI.
        search_tool = tool(
            "search_child_chunks", description=self._search_description()
        )(self._search_child_chunks)
        return [
            search_tool,
            tool("retrieve_parent_chunks")(self._retrieve_parent_chunks),
        ]
