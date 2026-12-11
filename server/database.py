"""Small SQLite store plus ephemeral in-memory multi-turn session cache.

Conversation text is only persisted to disk when save_history is explicitly enabled.
Ephemeral in-memory turns (last 10 turns / 20 messages) give multi-turn context
within an active session without writing user messages to disk.
"""
import os
import sqlite3
import threading
from collections import deque
from pathlib import Path
from typing import Any

DB_PATH = Path(os.getenv("SAHAAYA_DB_PATH", str(Path(__file__).resolve().parent / "data" / "sahaaya.sqlite3")))
MAX_MEMORY_MESSAGES = 20  # 10 user/assistant turns
_lock = threading.RLock()
_ephemeral_sessions: dict[str, deque[dict[str, Any]]] = {}


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA foreign_keys=ON")
    return connection


def initialize() -> None:
    with _lock:
        db = _connect()
        try:
            with db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS messages ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "session_id TEXT NOT NULL, "
                    "role TEXT NOT NULL CHECK(role IN ('user','assistant')), "
                    "content TEXT NOT NULL, "
                    "created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')))"
                )
                db.execute("CREATE INDEX IF NOT EXISTS messages_session_id_id ON messages(session_id, id)")
        finally:
            db.close()


def add_message(session_id: str, role: str, content: str, persist: bool = True) -> None:
    with _lock:
        bucket = _ephemeral_sessions.setdefault(session_id, deque(maxlen=MAX_MEMORY_MESSAGES))
        bucket.append({"role": role, "content": content})
        if persist:
            db = _connect()
            try:
                with db:
                    db.execute("INSERT INTO messages(session_id, role, content) VALUES(?,?,?)", (session_id, role, content))
            finally:
                db.close()


def get_messages(
    session_id: str,
    limit: int = MAX_MEMORY_MESSAGES,
    persist: bool = True,
    ephemeral_fallback: bool = True,
) -> list[dict[str, Any]]:
    with _lock:
        if persist:
            db = _connect()
            try:
                rows = db.execute(
                    "SELECT role, content, created_at FROM ("
                    "SELECT id, role, content, created_at FROM messages WHERE session_id=? ORDER BY id DESC LIMIT ?"
                    ") ORDER BY id",
                    (session_id, limit),
                ).fetchall()
            finally:
                db.close()
            if rows or not ephemeral_fallback:
                return [dict(row) for row in rows]
        bucket = _ephemeral_sessions.get(session_id)
        if not bucket:
            return []
        return list(bucket)[-limit:]


def clear_session(session_id: str) -> None:
    with _lock:
        _ephemeral_sessions.pop(session_id, None)
        db = _connect()
        try:
            with db:
                db.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
        finally:
            db.close()
