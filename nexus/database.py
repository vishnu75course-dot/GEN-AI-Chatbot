"""SQLite persistence for sessions, messages, usage and errors.

Why SQLite?
-----------
SQLite is a serverless, file-based relational database shipped with Python.
For a single-user academic project it gives us durable, queryable history with
zero infrastructure, while still demonstrating real schema design, foreign
keys and parameterised queries (SQL-injection safe).

The class below is a thin repository: the UI never writes SQL directly.
"""

from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from config import (
    DB_PATH,
    DEFAULT_DIFFICULTY,
    DEFAULT_PERSONALITY,
    DEFAULT_RESPONSE_LANGUAGE,
)

SESSION_PREFERENCE_COLUMNS: dict[str, str] = {
    "personality": f"TEXT NOT NULL DEFAULT '{DEFAULT_PERSONALITY}'",
    "difficulty": f"TEXT NOT NULL DEFAULT '{DEFAULT_DIFFICULTY}'",
    "response_language": f"TEXT NOT NULL DEFAULT '{DEFAULT_RESPONSE_LANGUAGE}'",
}

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS sessions (
    id                TEXT PRIMARY KEY,
    title             TEXT NOT NULL,
    model             TEXT NOT NULL,
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL,
    personality       TEXT NOT NULL DEFAULT '{DEFAULT_PERSONALITY}',
    difficulty        TEXT NOT NULL DEFAULT '{DEFAULT_DIFFICULTY}',
    response_language TEXT NOT NULL DEFAULT '{DEFAULT_RESPONSE_LANGUAGE}'
);

CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    role        TEXT NOT NULL CHECK (role IN ('system', 'user', 'assistant')),
    content     TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS documents (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    filename    TEXT NOT NULL,
    pages       INTEGER NOT NULL DEFAULT 0,
    chunks      INTEGER NOT NULL DEFAULT 0,
    content     TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS usage_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT,
    model         TEXT,
    input_tokens  INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens  INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS error_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT,
    message     TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id);
CREATE INDEX IF NOT EXISTS idx_documents_session ON documents(session_id);
CREATE INDEX IF NOT EXISTS idx_usage_session ON usage_log(session_id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ChatDatabase:
    """Repository around a local SQLite database."""

    def __init__(self, path: str | Path = DB_PATH) -> None:
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    # ------------------------------------------------------------------ infra
    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA)
        self._migrate_schema()

    def _migrate_schema(self) -> None:
        """Add Stage 3 preference columns to databases created by older code."""
        with self._connect() as conn:
            columns = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
            }
            for name, definition in SESSION_PREFERENCE_COLUMNS.items():
                if name not in columns:
                    conn.execute(
                        f"ALTER TABLE sessions ADD COLUMN {name} {definition}"
                    )

    @staticmethod
    def _row(row: sqlite3.Row | None) -> dict[str, Any] | None:
        return dict(row) if row is not None else None

    # --------------------------------------------------------------- sessions
    def create_session(self, title: str = "New chat", model: str = "") -> str:
        session_id = uuid.uuid4().hex
        now = _now()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO sessions (id, title, model, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (session_id, title, model, now, now),
            )
        return session_id

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions ORDER BY updated_at DESC, created_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        return self._row(row)

    def rename_session(self, session_id: str, title: str) -> None:
        clean = " ".join(title.split()).strip() or "Untitled"
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                (clean[:120], _now(), session_id),
            )

    def set_session_model(self, session_id: str, model: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET model = ?, updated_at = ? WHERE id = ?",
                (model, _now(), session_id),
            )

    def get_session_preferences(self, session_id: str) -> dict[str, str]:
        """Return the per-session assistant settings with safe defaults."""
        session = self.get_session(session_id) or {}
        return {
            "personality": session.get("personality") or DEFAULT_PERSONALITY,
            "difficulty": session.get("difficulty") or DEFAULT_DIFFICULTY,
            "response_language": (
                session.get("response_language") or DEFAULT_RESPONSE_LANGUAGE
            ),
        }

    def set_session_preferences(
        self,
        session_id: str,
        *,
        personality: str | None = None,
        difficulty: str | None = None,
        response_language: str | None = None,
    ) -> None:
        """Update only the supplied assistant settings for one session.

        Updating settings deliberately does not insert, delete or rewrite any
        messages, so changing personality mid-conversation preserves memory.
        """
        updates: dict[str, str] = {}
        if personality is not None:
            updates["personality"] = (
                personality.strip() or DEFAULT_PERSONALITY
            )
        if difficulty is not None:
            updates["difficulty"] = difficulty.strip() or DEFAULT_DIFFICULTY
        if response_language is not None:
            updates["response_language"] = (
                response_language.strip() or DEFAULT_RESPONSE_LANGUAGE
            )
        if not updates:
            return
        assignments = ", ".join(f"{column} = ?" for column in updates)
        with self._connect() as conn:
            conn.execute(
                f"UPDATE sessions SET {assignments} WHERE id = ?",
                (*updates.values(), session_id),
            )

    def touch_session(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (_now(), session_id),
            )

    def delete_session(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

    # --------------------------------------------------------------- messages
    def add_message(self, session_id: str, role: str, content: str) -> int:
        now = _now()
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO messages (session_id, role, content, created_at)"
                " VALUES (?, ?, ?, ?)",
                (session_id, role, content, now),
            )
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (now, session_id),
            )
            return int(cursor.lastrowid)

    def get_messages(self, session_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT role, content, created_at FROM messages"
                " WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def count_messages(self, session_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM messages WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return int(row["n"]) if row else 0

    def clear_messages(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM messages WHERE session_id = ?", (session_id,)
            )

    # -------------------------------------------------------------- documents
    def add_document(
        self,
        session_id: str,
        filename: str,
        pages: int,
        chunks: int,
        content: str = "",
    ) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO documents"
                " (session_id, filename, pages, chunks, content, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, filename, pages, chunks, content, _now()),
            )
            return int(cursor.lastrowid)

    def list_documents(self, session_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_documents_text(self, session_id: str) -> str:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT filename, content FROM documents WHERE session_id = ?"
                " ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        parts = [f"### {r['filename']}\n{r['content']}" for r in rows if r["content"]]
        return "\n\n".join(parts)

    def delete_documents(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM documents WHERE session_id = ?", (session_id,)
            )

    def delete_document(
        self, session_id: str, document_id: int
    ) -> str | None:
        """Delete one document, returning its filename when it existed."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT filename FROM documents"
                " WHERE session_id = ? AND id = ?",
                (session_id, document_id),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "DELETE FROM documents WHERE session_id = ? AND id = ?",
                (session_id, document_id),
            )
            return str(row["filename"])

    # ------------------------------------------------------------------ usage
    def log_usage(
        self,
        session_id: str | None,
        model: str | None,
        input_tokens: int,
        output_tokens: int,
        total_tokens: int,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO usage_log"
                " (session_id, model, input_tokens, output_tokens,"
                "  total_tokens, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    model,
                    int(input_tokens or 0),
                    int(output_tokens or 0),
                    int(total_tokens or 0),
                    _now(),
                ),
            )

    def usage_totals(self, session_id: str | None = None) -> dict[str, int]:
        query = (
            "SELECT COALESCE(SUM(input_tokens), 0) AS input_tokens,"
            " COALESCE(SUM(output_tokens), 0) AS output_tokens,"
            " COALESCE(SUM(total_tokens), 0) AS total_tokens"
            " FROM usage_log"
        )
        params: tuple[Any, ...] = ()
        if session_id:
            query += " WHERE session_id = ?"
            params = (session_id,)
        with self._connect() as conn:
            row = conn.execute(query, params).fetchone()
        return dict(row) if row else {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
        }

    def recent_usage(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM usage_log ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    # ----------------------------------------------------------------- errors
    def log_error(self, session_id: str | None, message: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO error_log (session_id, message, created_at)"
                " VALUES (?, ?, ?)",
                (session_id, message[:2000], _now()),
            )

    def list_errors(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM error_log ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def clear_errors(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM error_log")
