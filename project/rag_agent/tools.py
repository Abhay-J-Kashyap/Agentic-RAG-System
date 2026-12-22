import glob
import logging
import os
from typing import Annotated, List, Optional

import config
from db.parent_store_manager import InvalidParentIdError, ParentStoreManager
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from rag_agent.ledger import ResearchLedger, fetch_artifact, lookup_artifact, search_artifact
from rag_agent.search import CorpusSearch
from rag_agent.sections import SectionIndex

logger = logging.getLogger(__name__)

MAX_SEARCH_LIMIT = 10


class ToolFactory:
    """Builds the retrieval tools bound to a specific collection."""

    def __init__(self, collection, parent_store: ParentStoreManager = None, statutes=None):
        self.collection = collection
        self.parent_store_manager = parent_store or ParentStoreManager()
        # `is not None`: an empty knowledge base is a real answer, not "unknown".
        self.statutes = sorted(statutes) if statutes is not None else self._discover_statutes()
        self._search = CorpusSearch(collection, self.statutes)
        self._sections = SectionIndex(self.parent_store_manager)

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

    def _format_hits(self, docs) -> str:
        return "\n\n".join(
            f"Parent ID: {doc.metadata.get('parent_id', '')}\n"
            f"File Name: {doc.metadata.get('source', '')}\n"
            f"Content: {doc.page_content.strip()}"
            for doc in docs
        )

    def _search_child_chunks(
        self, query: str, limit: int = 5, statutes: Optional[List[str]] = None):
        """Returns (text for the model, artifact for the research ledger)."""
        limit = max(1, min(int(limit or 5), MAX_SEARCH_LIMIT))
        try:
            result = self._search.search(query, limit, statutes)
        except Exception as exc:
            logger.exception("Child chunk search failed")
            return f"RETRIEVAL_ERROR: {exc}", search_artifact(query, [])

        if not result.hits:
            return "\n".join(result.notes + ["NO_RELEVANT_CHUNKS"]), search_artifact(query, [])
        text = "\n".join(result.notes + [self._format_hits(result.hits)])
        offered = [d.metadata.get("parent_id") for d in result.hits if d.metadata.get("parent_id")]
        return text, search_artifact(query, offered)

    def _retrieve_parent_chunks(self, parent_id: str, state: Annotated[dict, InjectedState]):
        """Retrieve the full parent section for a parent ID returned by search.

        Args:
            parent_id: A parent chunk ID, e.g. 'ipc_parent_312'.
        """
        # `state` is injected by LangGraph and hidden from the model's tool
        # schema, so the fetch rule cannot be argued around by the model.
        refusal = ResearchLedger.from_state(state).check_fetch(parent_id)
        if refusal:
            return refusal, fetch_artifact(None)
        try:
            parent = self.parent_store_manager.load_content(parent_id)
        except InvalidParentIdError:
            return (
                f"INVALID_PARENT_ID: '{parent_id}' is not a valid ID. "
                "Use a Parent ID exactly as returned by search_child_chunks."
            ), fetch_artifact(None)
        except FileNotFoundError:
            return f"NO_PARENT_DOCUMENT: no stored section for '{parent_id}'.", fetch_artifact(None)
        except Exception as exc:
            logger.exception("Parent retrieval failed")
            return f"PARENT_RETRIEVAL_ERROR: {exc}", fetch_artifact(None)

        text = (
            f"Parent ID: {parent.get('parent_id', 'n/a')}\n"
            f"File Name: {parent.get('metadata', {}).get('source', 'unknown')}\n"
            f"Content: {parent.get('content', '').strip()}"
        )
        return text, fetch_artifact(parent.get("parent_id") or parent_id)

    def _lookup_section(self, statute: str, section: str):
        """Fetch one section of a statute by its number, in full.

        Use this whenever the question names a specific section (e.g. 's.379
        IPC', 'section 41 CrPC'). Faster and more reliable than searching.

        Args:
            statute: The document, e.g. 'ipc', 'crpc', 'cpc', 'MVA', 'ida'.
            section: The section number, e.g. '379' or '498A'.
        """
        name = self._search.resolve_statute(statute)
        if name is None:
            return (
                f"UNKNOWN_STATUTE: '{statute}' is not in the corpus. "
                f"Available: {', '.join(self.statutes)}"
            ), lookup_artifact([])
        ids = self._sections.find(name, section)
        if not ids:
            return (
                f"SECTION_NOT_FOUND: no section '{section}' in {name}. Check the number, "
                "or use search_child_chunks to find the provision by its subject."
            ), lookup_artifact([])
        source = self.parent_store_manager.load_content(ids[0])["metadata"].get("source", name)
        text = f"Parent ID: {ids[0]}\nFile Name: {source}\nContent: {self._sections.text(name, section)}"
        return text, lookup_artifact(ids)

    def _search_description(self) -> str:
        available = ", ".join(self.statutes) if self.statutes else "(none indexed)"
        return (
            "Search the legal corpus and return the most relevant excerpts.\n\n"
            "Args:\n"
            "    query: SHORT keyword query — two to five content words. Prefer\n"
            "        the statutory term itself ('dishonestly', 'wrongful gain')\n"
            "        over a sentence. Do NOT include the statute name, the word\n"
            "        'definition', or a bare section number (use lookup_section for a\n"
            "        named section): matching is partly\n"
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
        # content_and_artifact: the model sees the text; the research ledger
        # reads the structured artifact (rag_agent/ledger.py).
        search_tool = tool(
            "search_child_chunks",
            description=self._search_description(),
            response_format="content_and_artifact",
        )(self._search_child_chunks)
        retrieve_tool = tool(
            "retrieve_parent_chunks", response_format="content_and_artifact"
        )(self._retrieve_parent_chunks)
        lookup_tool = tool(
            "lookup_section", response_format="content_and_artifact"
        )(self._lookup_section)
        return [search_tool, retrieve_tool, lookup_tool]
