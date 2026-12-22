"""Guardrail logic tests.

The NLI model is stubbed: these verify the *decision rule*, which is where the
original implementation was wrong (contradiction-only, so ungrounded answers
scoring as 'neutral' passed silently).
"""

import config
import pytest
from rag_agent import guardrail


class _StubModel:
    """Returns fixed logits per premise. Order: contradiction, entailment, neutral."""

    def __init__(self, rows):
        self.rows = rows

    def predict(self, pairs):
        return self.rows[: len(pairs)]


@pytest.fixture(autouse=True)
def _clear_model_cache():
    guardrail.get_model.cache_clear()
    yield
    guardrail.get_model.cache_clear()


def _use(monkeypatch, rows):
    monkeypatch.setattr(guardrail, "get_model", lambda: _StubModel(rows))


def test_entailed_draft_passes(monkeypatch):
    _use(monkeypatch, [[-4.0, 5.0, -1.0]])
    v = guardrail.evaluate(["Theft is punishable by up to three years."], "Theft carries up to 3 years.")
    assert v.passed
    assert v.max_entailment > 0.9


def test_contradiction_fails(monkeypatch):
    _use(monkeypatch, [[6.0, -2.0, -1.0]])
    v = guardrail.evaluate(["The limit is 30 days."], "The limit is 90 days.")
    assert not v.passed
    assert "contradicts" in v.reason


def test_neutral_draft_fails_as_unsupported(monkeypatch):
    """The regression that mattered: an invented answer looks neutral to NLI,
    not contradictory, so a contradiction-only rule would wave it through."""
    _use(monkeypatch, [[0.1, 0.1, 6.0]])
    v = guardrail.evaluate(["Section 378 defines theft."], "Bail must be granted within 24 hours.")
    assert not v.passed
    assert "no retrieved passage supports" in v.reason


def test_one_supporting_chunk_is_enough(monkeypatch):
    _use(monkeypatch, [[0.0, 0.0, 5.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]])
    v = guardrail.evaluate(["a" * 1500 + "\n\n" + "b" * 1500 + "\n\n" + "c" * 500], "draft")
    assert v.passed
    assert v.premise_count >= 2


def test_any_contradicting_chunk_fails_even_if_another_entails(monkeypatch):
    _use(monkeypatch, [[0.0, 6.0, 0.0], [6.0, 0.0, 0.0]])
    v = guardrail.evaluate(["x" * 1300 + "\n\n" + "y" * 1300], "draft")
    assert not v.passed


def test_empty_draft_passes(monkeypatch):
    _use(monkeypatch, [[0.0, 0.0, 0.0]])
    assert guardrail.evaluate(["some context"], "   ").passed


def test_no_context_passes_rather_than_blocking_abstention(monkeypatch):
    _use(monkeypatch, [[0.0, 0.0, 0.0]])
    v = guardrail.evaluate([], "I cannot answer this based on the provided documents.")
    assert v.passed
    assert "no retrieved context" in v.reason


def test_chunker_respects_size_and_cap():
    text = "\n\n".join("para " + "z" * 400 for _ in range(40))
    chunks = guardrail.chunk_premise(text, size=1000, limit=5)
    assert len(chunks) == 5
    assert all(len(c) <= 1000 for c in chunks)


def test_chunker_hard_splits_an_oversized_paragraph():
    chunks = guardrail.chunk_premise("q" * 2500, size=1000, limit=10)
    assert len(chunks) == 3
    assert all(len(c) <= 1000 for c in chunks)


def test_chunker_handles_empty_input():
    assert guardrail.chunk_premise("") == []
    assert guardrail.chunk_premise(None) == []


def test_thresholds_are_sane():
    assert 0 < config.GUARDRAIL_MIN_ENTAILMENT < 1
    assert 0 < config.GUARDRAIL_CONTRADICTION_THRESHOLD < 1
