"""Exact section lookup over the parent store.

Every statute's markdown uses '## Section <n>: <title>' headings, which the
chunker records on each parent as `Section_Title`. This index maps
(document, section number) to those parents, so a question that names a
section can fetch it directly instead of hoping semantic search ranks it.
Sections longer than MAX_PARENT_SIZE were split into consecutive parents;
they come back whole, in order.
"""

import re
import threading
from typing import Dict, List, Optional, Tuple

_SECTION_TITLE_RE = re.compile(r"^Section\s+([0-9]+[A-Za-z]*)\s*:", re.I)
_PREFIX_RE = re.compile(r"^(section|sec\.?|s\.)\s*", re.I)
_PARENT_ORDER_RE = re.compile(r"_parent_(\d+)$")


def normalise_section(raw: str) -> str:
    """'s. 378' / 'Section 498A' / '378.' -> '378' / '498a'."""
    text = _PREFIX_RE.sub("", str(raw).strip())
    return re.sub(r"[^0-9A-Za-z]", "", text).lower()


class SectionIndex:
    """(document stem, section number) -> parent IDs, built lazily."""

    def __init__(self, parent_store):
        self._store = parent_store
        self._map: Optional[Dict[Tuple[str, str], List[str]]] = None
        self._lock = threading.Lock()

    def find(self, statute: str, section: str) -> List[str]:
        """Parent IDs of the section, in document order ([] if absent)."""
        return list(self._index().get((statute.lower(), normalise_section(section)), []))

    def text(self, statute: str, section: str) -> Optional[str]:
        """The section's full text, joined across parts, or None."""
        ids = self.find(statute, section)
        if not ids:
            return None
        return "\n\n".join(self._store.load_content(pid)["content"].strip() for pid in ids)

    def _index(self) -> Dict[Tuple[str, str], List[str]]:
        with self._lock:
            if self._map is None:
                index: Dict[Tuple[str, str], List[str]] = {}
                for parent_id, metadata in self._store.iter_metadata():
                    match = _SECTION_TITLE_RE.match(metadata.get("Section_Title") or "")
                    if not match:
                        continue  # chapter headings and the like
                    stem = parent_id.rsplit("_parent_", 1)[0].lower()
                    index.setdefault((stem, match.group(1).lower()), []).append(parent_id)
                for ids in index.values():
                    ids.sort(key=lambda pid: int(_PARENT_ORDER_RE.search(pid).group(1)))
                self._map = index
            return self._map
