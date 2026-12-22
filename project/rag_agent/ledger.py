"""The research ledger: what one research agent has searched, been offered and
actually retrieved.

This module owns those three facts and the state keys that hold them. Nothing
else reads or writes the keys:

- `record(messages)` turns tool results into a state update. It reads the
  tools' structured artifacts, never their printed text, so rewording a tool's
  output cannot silently break the parent-retrieval gate. Any tool can feed
  it: `parent_ids` are offered, `retrieved` (or the retrieve tool's
  `parent_id`) are read.
- A parent counts as retrieved only when the fetch succeeded. A refused or
  missing fetch does not satisfy the gate.
- `check_fetch` is the one rule for which parent IDs may be fetched, used by
  the retrieve tool.
- `render` is the do-not-repeat block injected into every orchestrator turn.
"""

from dataclasses import dataclass, field
from typing import FrozenSet, List, Optional

from langchain_core.messages import ToolMessage

SEARCH_TOOL = "search_child_chunks"
RETRIEVE_TOOL = "retrieve_parent_chunks"

# State keys (AgentState), each merged with set union.
SEARCHES = "searches_run"
OFFERED = "offered_parent_ids"
RETRIEVED = "parents_retrieved"

_PENDING_SHOWN = 12
_SAMPLE_IN_REFUSAL = 8


def search_artifact(query: str, parent_ids) -> dict:
    """What the search tool attaches to its result."""
    return {"query": query, "parent_ids": list(parent_ids)}


def fetch_artifact(parent_id: Optional[str]) -> dict:
    """What the retrieve tool attaches: the ID only when the fetch succeeded."""
    return {"parent_id": parent_id} if parent_id else {}


def lookup_artifact(parent_ids) -> dict:
    """What an exact-lookup tool attaches: parents both offered and read."""
    ids = list(parent_ids)
    return {"parent_ids": ids, "retrieved": ids}


@dataclass(frozen=True)
class ResearchLedger:
    searches: FrozenSet[str] = field(default_factory=frozenset)
    offered: FrozenSet[str] = field(default_factory=frozenset)
    retrieved: FrozenSet[str] = field(default_factory=frozenset)

    @classmethod
    def from_state(cls, state) -> "ResearchLedger":
        state = state or {}
        return cls(
            frozenset(state.get(SEARCHES) or ()),
            frozenset(state.get(OFFERED) or ()),
            frozenset(state.get(RETRIEVED) or ()),
        )

    @staticmethod
    def record(messages) -> dict:
        """State update for every tool result in `messages` (idempotent)."""
        searches, offered, retrieved = set(), set(), set()
        for msg in messages:
            if not isinstance(msg, ToolMessage):
                continue
            artifact = msg.artifact if isinstance(msg.artifact, dict) else {}
            if msg.name == SEARCH_TOOL and artifact.get("query"):
                searches.add(artifact["query"])
            offered.update(artifact.get("parent_ids") or ())
            retrieved.update(artifact.get("retrieved") or ())
            if msg.name == RETRIEVE_TOOL and artifact.get("parent_id"):
                retrieved.add(artifact["parent_id"])
        return {SEARCHES: searches, OFFERED: offered, RETRIEVED: retrieved}

    @property
    def pending(self) -> List[str]:
        """Offered by search but not yet retrieved, sorted."""
        return sorted(self.offered - self.retrieved)

    def check_fetch(self, parent_id: str) -> Optional[str]:
        """None if `parent_id` may be fetched, else the refusal for the model.

        Parent IDs are predictable ("<doc>_parent_<n>"), which lets a model
        enumerate the corpus by counting instead of searching. Only IDs a
        search actually surfaced may be fetched.
        """
        if not self.offered:
            return (
                "SEARCH_REQUIRED: no search results yet, so there are no valid "
                "Parent IDs to retrieve. Call 'search_child_chunks' first and "
                "use only the Parent IDs it returns."
            )
        if parent_id not in self.offered:
            sample = ", ".join(sorted(self.offered)[:_SAMPLE_IN_REFUSAL])
            return (
                f"UNVERIFIED_PARENT_ID: '{parent_id}' was not returned by any "
                "search, so it must not be guessed. Retrieve only IDs that "
                f"appeared in search results. Available now: {sample}"
            )
        return None

    def render(self) -> str:
        """The do-not-repeat block for the orchestrator prompt ('' if empty).

        Injected on every turn, not only after compression: short research
        never compresses, and without it the model re-ran identical searches
        and fetches. The pending list doubles as a nudge toward the step the
        agent most often skips, with IDs guaranteed to pass check_fetch.
        """
        pending = self.pending
        if not (self.searches or self.retrieved or pending):
            return ""

        lines = ["[ALREADY EXECUTED — DO NOT REPEAT]"]
        if self.searches:
            lines.append("\nSearch queries already run:")
            lines += [f"- {q}" for q in sorted(self.searches)]
        if self.retrieved:
            lines.append("\nParent sections already retrieved:")
            lines += [f"- {p}" for p in sorted(self.retrieved)]
        if pending:
            lines.append(
                "\nParent IDs offered by search but NOT yet retrieved "
                "(fetch these before answering):"
            )
            lines += [f"- {p}" for p in pending[:_PENDING_SHOWN]]
        return "\n".join(lines)
