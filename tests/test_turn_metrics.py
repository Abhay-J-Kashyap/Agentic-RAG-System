"""Every turn reports what it cost: LLM calls, tool calls, time, verdicts."""

import json
import logging

import pytest

pytest.importorskip("qdrant_client")

from fakes import rag_with_fakes  # noqa: E402


def test_ask_reports_turn_metrics_and_logs_one_line(tmp_path, monkeypatch, caplog):
    rag = rag_with_fakes(tmp_path, monkeypatch)
    with caplog.at_level(logging.INFO, logger="rag.turn"):
        result = rag.ask("What is theft?", thread_id="s1")

    m = result.metrics
    # Scripted turn: research model twice (search, then draft) + aggregation once.
    assert m["llm_calls"] == 3
    assert m["tool_calls"] == 1
    assert m["sub_questions"] == 1
    assert m["seconds"] >= 0
    assert m["guardrail"] == [None]  # guardrail disabled in this fixture

    lines = [json.loads(r.getMessage()) for r in caplog.records if r.name == "rag.turn"]
    assert len(lines) == 1 and lines[0]["thread_id"] == "s1" and lines[0]["llm_calls"] == 3


def test_stream_logs_metrics_too(tmp_path, monkeypatch, caplog):
    rag = rag_with_fakes(tmp_path, monkeypatch)
    with caplog.at_level(logging.INFO, logger="rag.turn"):
        list(rag.stream("What is theft?", thread_id="s2"))
    lines = [json.loads(r.getMessage()) for r in caplog.records if r.name == "rag.turn"]
    assert len(lines) == 1 and lines[0]["tool_calls"] == 1
