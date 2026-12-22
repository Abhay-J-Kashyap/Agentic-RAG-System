"""Conversations survive a restart, stale sessions expire, and the API never
blocks while a question is being answered."""

import threading
import time

import pytest

pytest.importorskip("qdrant_client")
pytest.importorskip("langgraph.checkpoint.sqlite")

from fakes import rag_with_fakes, streaming_scripted_llm  # noqa: E402


def test_a_conversation_survives_a_restart(tmp_path, monkeypatch):
    db = tmp_path / "conversations.sqlite"
    first = rag_with_fakes(tmp_path, monkeypatch, conversations=str(db), store_dir=tmp_path / "a")
    first.ask("What is theft under IPC?", thread_id="s1")
    first.close()

    llm = streaming_scripted_llm()
    restarted = rag_with_fakes(tmp_path, monkeypatch, llm=llm, conversations=str(db), store_dir=tmp_path / "b")
    restarted.ask("What is the punishment for it?", thread_id="s1")
    assert "theft" in llm.rewrite_inputs[-1], "turn 1 was forgotten across the restart"
    restarted.close()


def test_stale_sessions_are_pruned_and_fresh_ones_kept(tmp_path, monkeypatch):
    db = str(tmp_path / "conversations.sqlite")
    rag = rag_with_fakes(tmp_path, monkeypatch, conversations=db)
    rag.ask("What is theft?", thread_id="old")
    rag.ask("What is robbery?", thread_id="new")

    rag.sessions.touch("old", at=time.time() - 40 * 86400)
    assert rag.prune_sessions(older_than_days=30) == ["old"]
    assert rag.sessions.known() == {"new"}
    # The pruned conversation starts over; the kept one still has its history.
    assert not rag.agent_graph.get_state(rag.get_config("old")).values
    assert rag.agent_graph.get_state(rag.get_config("new")).values
    rag.close()


def test_in_memory_mode_still_works(tmp_path, monkeypatch):
    rag = rag_with_fakes(tmp_path, monkeypatch, conversations="memory")
    assert rag.ask("What is theft?", thread_id="s1").answer.startswith("FINAL ANSWER")
    assert rag.prune_sessions(older_than_days=30) == []


def test_api_answers_health_checks_while_a_question_is_running(monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from contextlib import asynccontextmanager

    from fastapi.testclient import TestClient

    import api
    from core.rag_system import TurnResult

    class SlowRag:
        collection_name = "t"

        class vector_db:
            @staticmethod
            def count(_):
                return 0

        def ask(self, question, thread_id=None):
            time.sleep(1.5)
            return TurnResult(answer="done")

    @asynccontextmanager
    async def no_startup(app):
        app.state.rag = SlowRag()
        app.state.startup_error = None
        yield

    monkeypatch.setattr(api.app.router, "lifespan_context", no_startup)
    # One client, one event loop: a blocking endpoint would stall every request.
    with TestClient(api.app) as client:
        slow = threading.Thread(target=lambda: client.post("/ask", json={"query": "q"}))
        slow.start()
        time.sleep(0.2)
        started = time.time()
        assert client.get("/health").status_code == 200
        waited = time.time() - started
        slow.join()
    assert waited < 1.0, f"/health waited {waited:.1f}s for /ask: the event loop is blocked"
