"""Grounding guardrail.

Checks a drafted answer against the *raw retrieved text* using an NLI
cross-encoder, and decides whether the draft is supported.

Two failure modes are caught:

1. **Contradiction** — a retrieved passage directly conflicts with the draft.
2. **No support** — no retrieved passage entails the draft. This is the
   ungrounded / invented-answer case, and it shows up as high *neutral*
   probability, not high contradiction. Checking contradiction alone misses it
   entirely, which is why both thresholds exist.

Known limitations, stated plainly:
- `nli-deberta-v3-small` has a 512-token window. Premises are chunked and the
  hypothesis is truncated to fit; a claim whose support is split across a chunk
  boundary can be scored as unsupported.
- NLI entailment is a proxy for legal correctness, not a proof of it. It
  catches gross fabrication and dropped obligations. It does not verify that a
  cited section number is the right one.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import lru_cache
from typing import List, Sequence

import config

logger = logging.getLogger(__name__)

# Label order for cross-encoder/nli-deberta-v3-* is
# ['contradiction', 'entailment', 'neutral'].
_CONTRADICTION, _ENTAILMENT, _NEUTRAL = 0, 1, 2


@dataclass
class GuardrailVerdict:
    passed: bool
    reason: str
    max_contradiction: float = 0.0
    max_entailment: float = 0.0
    premise_count: int = 0
    per_chunk: List[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "passed": self.passed,
            "reason": self.reason,
            "max_contradiction": round(self.max_contradiction, 4),
            "max_entailment": round(self.max_entailment, 4),
            "premise_count": self.premise_count,
        }


@lru_cache(maxsize=1)
def get_model():
    """Load the cross-encoder on first use.

    Deliberately not loaded at import time: that made this module impossible to
    import offline and forced a model download during unit tests.
    """
    from sentence_transformers import CrossEncoder

    logger.info("Loading guardrail model: %s", config.GUARDRAIL_MODEL)
    return CrossEncoder(config.GUARDRAIL_MODEL)


def _softmax(scores) -> List[float]:
    import numpy as np

    arr = np.asarray(scores, dtype=float)
    shifted = arr - np.max(arr)
    exp = np.exp(shifted)
    return (exp / np.sum(exp)).tolist()


def chunk_premise(text: str, size: int = None, limit: int = None) -> List[str]:
    """Split retrieved text into cross-encoder-sized premises on paragraph
    boundaries where possible."""
    size = size or config.GUARDRAIL_PREMISE_CHARS
    limit = limit or config.GUARDRAIL_MAX_PREMISE_CHUNKS

    text = (text or "").strip()
    if not text:
        return []

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, current = [], ""

    for para in paragraphs:
        # A single oversized paragraph is hard-split.
        while len(para) > size:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(para[:size])
            para = para[size:]

        if len(current) + len(para) + 2 <= size:
            current = f"{current}\n\n{para}" if current else para
        else:
            if current:
                chunks.append(current)
            current = para

    if current:
        chunks.append(current)

    return chunks[:limit]


def evaluate(premise_texts: Sequence[str], draft: str) -> GuardrailVerdict:
    """Score a draft answer against retrieved passages."""
    draft = (draft or "").strip()
    if not draft:
        return GuardrailVerdict(True, "empty draft — nothing to check")

    premises: List[str] = []
    for text in premise_texts:
        premises.extend(chunk_premise(text))
    premises = premises[: config.GUARDRAIL_MAX_PREMISE_CHUNKS]

    if not premises:
        # No retrieved evidence at all. The guardrail cannot form an opinion;
        # failing here would block legitimate "I cannot answer" responses.
        return GuardrailVerdict(True, "no retrieved context available to check against")

    hypothesis = draft[: config.GUARDRAIL_HYPOTHESIS_CHARS]
    model = get_model()
    raw = model.predict([(p, hypothesis) for p in premises])

    per_chunk, max_contra, max_entail = [], 0.0, 0.0
    for i, scores in enumerate(raw):
        probs = _softmax(scores)
        per_chunk.append(
            {
                "chunk": i,
                "contradiction": round(probs[_CONTRADICTION], 4),
                "entailment": round(probs[_ENTAILMENT], 4),
                "neutral": round(probs[_NEUTRAL], 4),
            }
        )
        max_contra = max(max_contra, probs[_CONTRADICTION])
        max_entail = max(max_entail, probs[_ENTAILMENT])

    base = {
        "max_contradiction": max_contra,
        "max_entailment": max_entail,
        "premise_count": len(premises),
        "per_chunk": per_chunk,
    }

    if max_contra > config.GUARDRAIL_CONTRADICTION_THRESHOLD:
        return GuardrailVerdict(
            False,
            f"a retrieved passage contradicts the draft "
            f"(contradiction={max_contra:.2f} > {config.GUARDRAIL_CONTRADICTION_THRESHOLD})",
            **base,
        )

    if max_entail < config.GUARDRAIL_MIN_ENTAILMENT:
        return GuardrailVerdict(
            False,
            f"no retrieved passage supports the draft "
            f"(best entailment={max_entail:.2f} < {config.GUARDRAIL_MIN_ENTAILMENT})",
            **base,
        )

    return GuardrailVerdict(
        True,
        f"grounded (entailment={max_entail:.2f}, contradiction={max_contra:.2f})",
        **base,
    )
