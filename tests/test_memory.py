"""Tests for conversation-memory isolation, persistence and UI wiring.

The database and prompt tests use a temporary SQLite file. The Streamlit tests
render the real app headlessly against a temporary database; they never call
Gemini.
"""

from __future__ import annotations

import sys
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "app.py"

sys.path.insert(0, str(ROOT))

from nexus.database import ChatDatabase
from nexus.prompts import chat_prompt
from ui.chat import _to_lc_messages

MODEL = "gemini-3.5-flash-lite"


def _db(tmp_path: Path) -> ChatDatabase:
    return ChatDatabase(tmp_path / "memory.db")


def _seed(db: ChatDatabase, title: str) -> str:
    session_id = db.create_session(title, MODEL)
    db.add_message(session_id, "user", f"{title} question")
    db.add_message(session_id, "assistant", f"{title} answer")
    return session_id


def test_sessions_get_unique_ids(tmp_path):
    db = _db(tmp_path)

    session_ids = [
        db.create_session(f"Chat {index}", MODEL) for index in range(5)
    ]

    assert len(set(session_ids)) == 5
    assert all(len(session_id) == 32 for session_id in session_ids)


def test_messages_are_isolated_per_session(tmp_path):
    db = _db(tmp_path)
    alpha = db.create_session("Alpha", MODEL)
    beta = db.create_session("Beta", MODEL)

    db.add_message(alpha, "user", "alpha question")
    db.add_message(alpha, "assistant", "alpha answer")
    db.add_message(beta, "user", "beta question")

    assert [message["content"] for message in db.get_messages(alpha)] == [
        "alpha question",
        "alpha answer",
    ]
    assert [message["content"] for message in db.get_messages(beta)] == [
        "beta question"
    ]
    assert db.count_messages(alpha) == 2
    assert db.count_messages(beta) == 1


def test_clear_conversation_only_clears_active_session(tmp_path):
    db = _db(tmp_path)
    active = _seed(db, "Active")
    other = _seed(db, "Other")

    db.clear_messages(active)

    assert db.get_messages(active) == []
    assert db.count_messages(active) == 0
    assert db.count_messages(other) == 2


def test_new_chat_starts_with_empty_independent_history(tmp_path):
    db = _db(tmp_path)
    existing = _seed(db, "Existing")

    new_session = db.create_session("New chat", MODEL)

    assert new_session != existing
    assert db.get_messages(new_session) == []
    assert db.count_messages(new_session) == 0
    assert db.count_messages(existing) == 2


def test_delete_session_removes_only_its_messages(tmp_path):
    db = _db(tmp_path)
    doomed = _seed(db, "Doomed")
    survivor = _seed(db, "Survivor")

    db.delete_session(doomed)

    assert db.get_session(doomed) is None
    assert db.get_messages(doomed) == []
    assert db.count_messages(survivor) == 2


def test_history_conversion_preserves_order_and_roles(tmp_path):
    db = _db(tmp_path)
    session_id = db.create_session("Order", MODEL)
    db.add_message(session_id, "user", "first question")
    db.add_message(session_id, "assistant", "first answer")
    db.add_message(session_id, "user", "second question")

    history = _to_lc_messages(db.get_messages(session_id))

    assert [type(message) for message in history] == [
        HumanMessage,
        AIMessage,
        HumanMessage,
    ]
    assert [message.content for message in history] == [
        "first question",
        "first answer",
        "second question",
    ]


def test_prompt_receives_only_the_active_sessions_history(tmp_path):
    db = _db(tmp_path)
    alpha = _seed(db, "Alpha")
    beta = _seed(db, "Beta")

    history = _to_lc_messages(db.get_messages(alpha))
    messages = chat_prompt().format_messages(
        history=history,
        question="alpha follow-up",
    )
    contents = [message.content for message in messages]

    assert "Alpha question" in contents
    assert "Alpha answer" in contents
    assert not any("Beta question" in content for content in contents)
    assert not any("Beta answer" in content for content in contents)
    assert messages[-1].type == "human"
    assert messages[-1].content == "alpha follow-up"


def _temp_database(monkeypatch, tmp_path: Path):
    import nexus.database as database_module
    import rag.vector_store as vector_store_module

    class TempChatDatabase(database_module.ChatDatabase):
        def __init__(self, path=None, *args, **kwargs):
            super().__init__(tmp_path / "app.db", *args, **kwargs)

    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setattr(database_module, "ChatDatabase", TempChatDatabase)
    monkeypatch.setattr(
        vector_store_module, "CHROMA_DIR", tmp_path / "chroma"
    )
    return TempChatDatabase()


def _run_app(session_id: str) -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state["active_session_id"] = session_id
    app.run()
    return app


def test_clear_conversation_button_clears_only_active_session(monkeypatch, tmp_path):
    db = _temp_database(monkeypatch, tmp_path)
    active = _seed(db, "Active")
    other = _seed(db, "Other")
    app = _run_app(active)

    clear_button = next(
        button for button in app.button if button.label == "Clear conversation"
    )
    clear_button.click()
    app.run()

    assert not app.exception
    assert app.session_state["active_session_id"] == active
    assert db.get_messages(active) == []
    assert db.count_messages(other) == 2


def test_new_chat_button_creates_independent_empty_session(monkeypatch, tmp_path):
    db = _temp_database(monkeypatch, tmp_path)
    existing = _seed(db, "Existing")
    app = _run_app(existing)

    new_chat_button = next(
        button for button in app.button if button.label == "+ New chat"
    )
    new_chat_button.click()
    app.run()

    assert not app.exception
    new_session = app.session_state["active_session_id"]
    assert new_session != existing
    assert len(db.list_sessions()) == 2
    assert db.get_messages(new_session) == []
    assert db.count_messages(existing) == 2


def test_assistant_preferences_persist_without_touching_history(tmp_path):
    db = _db(tmp_path)
    session_id = _seed(db, "Preferences")
    before = db.get_messages(session_id)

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
    assert db.get_messages(session_id) == before
    assert db.count_messages(session_id) == 2


def test_assistant_preferences_are_isolated_per_session(tmp_path):
    db = _db(tmp_path)
    alpha = _seed(db, "Alpha")
    beta = _seed(db, "Beta")

    db.set_session_preferences(
        alpha,
        personality="ml_tutor",
        difficulty="advanced",
        response_language="tanglish",
    )

    alpha_preferences = db.get_session_preferences(alpha)
    beta_preferences = db.get_session_preferences(beta)

    assert alpha_preferences["personality"] == "ml_tutor"
    assert alpha_preferences["difficulty"] == "advanced"
    assert beta_preferences["personality"] == "general"
    assert beta_preferences["difficulty"] == "intermediate"
    assert db.count_messages(alpha) == 2
    assert db.count_messages(beta) == 2


def _selectbox(app, label):
    return next(box for box in app.selectbox if box.label == label)


def test_ui_assistant_settings_update_without_losing_history(
    monkeypatch, tmp_path
):
    db = _temp_database(monkeypatch, tmp_path)
    active = _seed(db, "Settings")
    app = _run_app(active)

    assert not app.exception
    assert any(
        expander.label == "View active assistant instructions"
        for expander in app.expander
    )

    _selectbox(app, "Assistant personality").select("Python Programming Tutor")
    app.run()
    assert not app.exception
    assert db.get_session(active)["personality"] == "python_tutor"
    assert db.count_messages(active) == 2

    _selectbox(app, "Difficulty level").select("Advanced")
    app.run()
    assert db.get_session(active)["difficulty"] == "advanced"
    assert db.count_messages(active) == 2

    _selectbox(app, "Response language").select("Tanglish")
    app.run()
    assert db.get_session(active)["response_language"] == "tanglish"
    assert db.count_messages(active) == 2

    reset_button = next(
        button
        for button in app.button
        if button.label == "Reset to default assistant"
    )
    reset_button.click()
    app.run()

    assert not app.exception
    assert db.get_session_preferences(active) == {
        "personality": "general",
        "difficulty": "intermediate",
        "response_language": "english",
    }
    assert db.count_messages(active) == 2
