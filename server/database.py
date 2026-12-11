"""SQLite store for multi-turn session history (last 10 messages) and tracked emotional state."""
import json
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any

DB_PATH = Path(os.getenv("SAHAAYA_DB_PATH", str(Path(__file__).resolve().parent / "data" / "sahaaya.sqlite3")))
MAX_SESSION_MESSAGES = 10
_lock = threading.RLock()


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=15)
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
                    "mood TEXT DEFAULT '', "
                    "intensity TEXT DEFAULT '', "
                    "created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')))"
                )
                db.execute("CREATE INDEX IF NOT EXISTS messages_session_id_id ON messages(session_id, id)")
                cols = {row["name"] for row in db.execute("PRAGMA table_info(messages)").fetchall()}
                if "mood" not in cols:
                    db.execute("ALTER TABLE messages ADD COLUMN mood TEXT DEFAULT ''")
                if "intensity" not in cols:
                    db.execute("ALTER TABLE messages ADD COLUMN intensity TEXT DEFAULT ''")
                db.execute(
                    "CREATE TABLE IF NOT EXISTS session_state ("
                    "session_id TEXT PRIMARY KEY, "
                    "last_mood TEXT NOT NULL DEFAULT 'positive_calm', "
                    "last_intensity TEXT NOT NULL DEFAULT 'low', "
                    "mood_history TEXT NOT NULL DEFAULT '[]', "
                    "updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')))"
                )
        finally:
            db.close()


def add_message(
    session_id: str,
    role: str,
    content: str,
    mood: str = "",
    intensity: str = "",
) -> None:
    with _lock:
        db = _connect()
        try:
            with db:
                db.execute(
                    "INSERT INTO messages(session_id, role, content, mood, intensity) VALUES(?,?,?,?,?)",
                    (session_id, role, content, mood, intensity),
                )
                if role == "user" and mood:
                    row = db.execute(
                        "SELECT mood_history FROM session_state WHERE session_id=?",
                        (session_id,),
                    ).fetchone()
                    history: list[str] = []
                    if row and row["mood_history"]:
                        try:
                            history = list(json.loads(row["mood_history"]))
                        except Exception:
                            history = []
                    history.append(mood)
                    history = history[-6:]
                    db.execute(
                        "INSERT INTO session_state(session_id, last_mood, last_intensity, mood_history, updated_at) "
                        "VALUES(?,?,?,?,strftime('%Y-%m-%dT%H:%M:%fZ','now')) "
                        "ON CONFLICT(session_id) DO UPDATE SET "
                        "last_mood=excluded.last_mood, "
                        "last_intensity=excluded.last_intensity, "
                        "mood_history=excluded.mood_history, "
                        "updated_at=excluded.updated_at",
                        (session_id, mood, intensity or "medium", json.dumps(history)),
                    )
        finally:
            db.close()


def get_messages(session_id: str, limit: int = MAX_SESSION_MESSAGES) -> list[dict[str, Any]]:
    with _lock:
        db = _connect()
        try:
            rows = db.execute(
                "SELECT role, content, mood, intensity, created_at FROM ("
                "SELECT id, role, content, mood, intensity, created_at FROM messages "
                "WHERE session_id=? ORDER BY id DESC LIMIT ?"
                ") ORDER BY id",
                (session_id, limit),
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            db.close()


def get_session_emotion(session_id: str) -> dict[str, Any]:
    with _lock:
        db = _connect()
        try:
            row = db.execute(
                "SELECT last_mood, last_intensity, mood_history FROM session_state WHERE session_id=?",
                (session_id,),
            ).fetchone()
            if not row:
                return {"last_mood": "unknown", "last_intensity": "low", "recent_moods": []}
            try:
                recent = list(json.loads(row["mood_history"]))
            except Exception:
                recent = []
            return {
                "last_mood": row["last_mood"],
                "last_intensity": row["last_intensity"],
                "recent_moods": recent,
            }
        finally:
            db.close()


def clear_session(session_id: str) -> None:
    with _lock:
        db = _connect()
        try:
            with db:
                db.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
                db.execute("DELETE FROM session_state WHERE session_id=?", (session_id,))
        finally:
            db.close()
