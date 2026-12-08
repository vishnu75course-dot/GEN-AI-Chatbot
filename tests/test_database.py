"""Tests for the SQLite repository (no network or API calls required)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nexus.database import ChatDatabase


def test_session_crud(tmp_path):
    db = ChatDatabase(tmp_path / "test.db")

    session_id = db.create_session("Hello", "gemini-3.5-flash-lite")
    assert db.get_session(session_id)["title"] == "Hello"

    db.rename_session(session_id, "Renamed")
    assert db.get_session(session_id)["title"] == "Renamed"

    db.set_session_model(session_id, "test-model-id")
    assert db.get_session(session_id)["model"] == "test-model-id"

    assert len(db.list_sessions()) == 1

    db.delete_session(session_id)
    assert db.get_session(session_id) is None


def test_messages_and_cascade(tmp_path):
    db = ChatDatabase(tmp_path / "test.db")
    session_id = db.create_session()

    db.add_message(session_id, "user", "hi")
    db.add_message(session_id, "assistant", "hello")

    messages = db.get_messages(session_id)
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert db.count_messages(session_id) == 2

    db.clear_messages(session_id)
    assert db.count_messages(session_id) == 0

    db.add_message(session_id, "user", "again")
    db.delete_session(session_id)
    assert db.get_messages(session_id) == []


def test_documents(tmp_path):
    db = ChatDatabase(tmp_path / "test.db")
    session_id = db.create_session()

    db.add_document(session_id, "paper.pdf", pages=2, chunks=5, content="Some text")
    documents = db.list_documents(session_id)
    assert documents[0]["filename"] == "paper.pdf"
    assert "Some text" in db.get_documents_text(session_id)

    db.delete_documents(session_id)
    assert db.list_documents(session_id) == []


def test_delete_single_document_is_scoped_to_session(tmp_path):
    db = ChatDatabase(tmp_path / "test.db")
    alpha = db.create_session()
    beta = db.create_session()
    alpha_paper = db.add_document(
        alpha, "paper.pdf", pages=2, chunks=5, content="Alpha paper"
    )
    alpha_notes = db.add_document(
        alpha, "notes.pdf", pages=1, chunks=2, content="Alpha notes"
    )
    beta_paper = db.add_document(
        beta, "paper.pdf", pages=3, chunks=8, content="Beta paper"
    )

    assert db.delete_document(alpha, alpha_paper) == "paper.pdf"
    assert [document["filename"] for document in db.list_documents(alpha)] == [
        "notes.pdf"
    ]
    assert db.delete_document(alpha, alpha_paper) is None
    assert db.delete_document(alpha, beta_paper) is None
    assert len(db.list_documents(beta)) == 1
    assert alpha_notes != alpha_paper


def test_legacy_model_is_normalized_on_first_use(tmp_path):
    from config import DEFAULT_CHAT_MODEL, Settings
    from ui.chat import _session_model

    db = ChatDatabase(tmp_path / "test.db")
    session_id = db.create_session("Legacy", "gemini-2.5-flash")
    settings = Settings(
        google_api_key="", default_model=DEFAULT_CHAT_MODEL
    )

    model = _session_model(db, settings, session_id)

    assert model == DEFAULT_CHAT_MODEL
    assert db.get_session(session_id)["model"] == DEFAULT_CHAT_MODEL


def test_usage_and_errors(tmp_path):
    db = ChatDatabase(tmp_path / "test.db")
    session_id = db.create_session()

    db.log_usage(session_id, "gemini-3.5-flash-lite", 10, 20, 30)
    assert db.usage_totals()["total_tokens"] == 30
    assert db.usage_totals(session_id)["input_tokens"] == 10

    db.log_error(session_id, "boom")
    assert db.list_errors()[0]["message"] == "boom"

    db.clear_errors()
    assert db.list_errors() == []


def test_session_preferences_round_trip_and_preserve_messages(tmp_path):
    from config import (
        DEFAULT_DIFFICULTY,
        DEFAULT_PERSONALITY,
        DEFAULT_RESPONSE_LANGUAGE,
    )

    db = ChatDatabase(tmp_path / "test.db")
    session_id = db.create_session()
    db.add_message(session_id, "user", "hello")
    db.add_message(session_id, "assistant", "hi")

    assert db.get_session_preferences(session_id) == {
        "personality": DEFAULT_PERSONALITY,
        "difficulty": DEFAULT_DIFFICULTY,
        "response_language": DEFAULT_RESPONSE_LANGUAGE,
    }

    db.set_session_preferences(
        session_id,
        personality="python_tutor",
        difficulty="advanced",
        response_language="tanglish",
    )

    assert db.get_session_preferences(session_id) == {
        "personality": "python_tutor",
        "difficulty": "advanced",
        "response_language": "tanglish",
    }
    assert db.count_messages(session_id) == 2
    assert [m["content"] for m in db.get_messages(session_id)] == ["hello", "hi"]

    db.set_session_preferences(session_id, difficulty="beginner")
    preferences = db.get_session_preferences(session_id)
    assert preferences["personality"] == "python_tutor"
    assert preferences["difficulty"] == "beginner"
    assert preferences["response_language"] == "tanglish"


def test_legacy_database_is_migrated_with_default_preferences(tmp_path):
    import sqlite3

    legacy_path = tmp_path / "legacy.db"
    connection = sqlite3.connect(legacy_path)
    connection.execute(
        """
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            model TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        "INSERT INTO sessions VALUES (?, ?, ?, ?, ?)",
        (
            "legacy-session",
            "Legacy",
            "gemini-3.5-flash-lite",
            "2026-01-01T00:00:00+00:00",
            "2026-01-01T00:00:00+00:00",
        ),
    )
    connection.commit()
    connection.close()

    db = ChatDatabase(legacy_path)

    assert db.get_session_preferences("legacy-session") == {
        "personality": "general",
        "difficulty": "intermediate",
        "response_language": "english",
    }

    db.set_session_preferences("legacy-session", personality="ml_tutor")
    assert db.get_session("legacy-session")["personality"] == "ml_tutor"
