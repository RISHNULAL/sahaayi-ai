"""Small SQLite store. Conversation text is opt-in, erasable, and never logged."""
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any

DB_PATH = Path(os.getenv("SAHAAYA_DB_PATH", str(Path(__file__).resolve().parent / "data" / "sahaaya.sqlite3")))
_lock = threading.RLock()


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA foreign_keys=ON")
    return connection


def initialize() -> None:
    with _lock, _connect() as db:
        db.execute("CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, role TEXT NOT NULL CHECK(role IN ('user','assistant')), content TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))) ")
        db.execute("CREATE INDEX IF NOT EXISTS messages_session_id_id ON messages(session_id, id)")


def add_message(session_id: str, role: str, content: str) -> None:
    with _lock, _connect() as db:
        db.execute("INSERT INTO messages(session_id, role, content) VALUES(?,?,?)", (session_id, role, content))


def get_messages(session_id: str, limit: int = 16) -> list[dict[str, Any]]:
    with _lock, _connect() as db:
        rows = db.execute("SELECT role, content, created_at FROM (SELECT id, role, content, created_at FROM messages WHERE session_id=? ORDER BY id DESC LIMIT ?) ORDER BY id", (session_id, limit)).fetchall()
        return [dict(row) for row in rows]


def clear_session(session_id: str) -> None:
    with _lock, _connect() as db:
        db.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
