"""Which statutes in the corpus are still in force, and what replaced the rest.

The three new criminal codes came into force on 1 July 2024, replacing the
IPC, CrPC and Indian Evidence Act. The old codes still govern acts committed
before that date, so answers from them stay useful but must say which law
they reflect. Documents not listed here (CPC, MVA, Divorce Act) are in force.

When the corpus gains the new codes, this registry is also where a "which
code applies on this date" step would look.
"""

from dataclasses import dataclass
from typing import Iterable, List, Optional


@dataclass(frozen=True)
class Statute:
    title: str
    short: str
    repealed_from: Optional[str] = None
    replaced_by: Optional[str] = None


STATUTES = {
    "ipc": Statute(
        "Indian Penal Code, 1860", "IPC",
        repealed_from="1 July 2024", replaced_by="Bharatiya Nyaya Sanhita, 2023 (BNS)",
    ),
    "crpc": Statute(
        "Code of Criminal Procedure, 1973", "CrPC",
        repealed_from="1 July 2024", replaced_by="Bharatiya Nagarik Suraksha Sanhita, 2023 (BNSS)",
    ),
}


def repeal_notices(document_stems: Iterable[str]) -> List[str]:
    """One notice per repealed statute among `document_stems` (e.g. 'ipc')."""
    notices = []
    for stem in sorted({s.lower() for s in document_stems}):
        statute = STATUTES.get(stem)
        if statute is None or not statute.repealed_from:
            continue
        notices.append(
            f"The {statute.title} was replaced by the {statute.replaced_by} with effect "
            f"from {statute.repealed_from}. This answer is based on the {statute.short}, "
            "which generally governs acts committed before that date; for later acts, "
            "check the corresponding provision of the new code."
        )
    return notices
