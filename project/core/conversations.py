"""Where conversations live: the LangGraph checkpointer plus a session registry.

The checkpoint holds each conversation's graph state (messages, running
summary, research ledger). With a SQLite file it survives restarts; the
registry records when each session was last used, so stale ones can be
deleted instead of accumulating forever.

    open_conversations("memory")                  # in-process only (tests)
    open_conversations("/path/conversations.sqlite")
"""

import sqlite3
import threading
import time
from typing import Callable, Optional, Set, Tuple

MEMORY = "memory"
_DAY = 86400


class SessionRegistry:
    """thread_id -> last-used time, in a SQLite table or in memory."""

    def __init__(self, conn: Optional[sqlite3.Connection] = None):
        self._conn = conn
        self._mem = {}
        self._lock = threading.Lock()
        if conn is not None:
            with self._lock:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS rag_sessions "
                    "(thread_id TEXT PRIMARY KEY, last_used REAL NOT NULL)"
                )
                conn.commit()

    def touch(self, thread_id: str, at: float = None) -> None:
        at = time.time() if at is None else at
        with self._lock:
            if self._conn is None:
                self._mem[thread_id] = at
                return
            self._conn.execute(
                "INSERT INTO rag_sessions (thread_id, last_used) VALUES (?, ?) "
                "ON CONFLICT(thread_id) DO UPDATE SET last_used = excluded.last_used",
                (thread_id, at),
            )
            self._conn.commit()

    def forget(self, thread_id: str) -> None:
        with self._lock:
            if self._conn is None:
                self._mem.pop(thread_id, None)
                return
            self._conn.execute("DELETE FROM rag_sessions WHERE thread_id = ?", (thread_id,))
            self._conn.commit()

    def known(self) -> Set[str]:
        with self._lock:
            if self._conn is None:
                return set(self._mem)
            return {row[0] for row in self._conn.execute("SELECT thread_id FROM rag_sessions")}

    def stale(self, older_than_days: float) -> list:
        cutoff = time.time() - older_than_days * _DAY
        with self._lock:
            if self._conn is None:
                return sorted(t for t, at in self._mem.items() if at < cutoff)
            rows = self._conn.execute(
                "SELECT thread_id FROM rag_sessions WHERE last_used < ? ORDER BY thread_id", (cutoff,)
            )
            return [row[0] for row in rows]


def open_conversations(target: str) -> Tuple[object, SessionRegistry, Callable[[], None]]:
    """(checkpointer, session registry, close) for `target`: "memory" or a file path."""
    if not target or target == MEMORY:
        from langgraph.checkpoint.memory import InMemorySaver

        return InMemorySaver(), SessionRegistry(), lambda: None

    from langgraph.checkpoint.sqlite import SqliteSaver

    # check_same_thread=False: Gradio and FastAPI call in from worker threads;
    # SqliteSaver serialises access with its own lock.
    graph_conn = sqlite3.connect(target, check_same_thread=False, timeout=30)
    registry_conn = sqlite3.connect(target, check_same_thread=False, timeout=30)
    checkpointer = SqliteSaver(graph_conn)
    checkpointer.setup()

    def close():
        graph_conn.close()
        registry_conn.close()

    return checkpointer, SessionRegistry(registry_conn), close
