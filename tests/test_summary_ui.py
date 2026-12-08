"""Headless UI tests for the document-summary flow."""

from __future__ import annotations

import sys
from pathlib import Path

from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "app.py"
MODEL = "gemini-3.5-flash-lite"

sys.path.insert(0, str(ROOT))

from nexus.database import ChatDatabase


def _temp_database(monkeypatch, tmp_path):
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


def _seed_document(
    db: ChatDatabase,
    session_id: str,
    filename: str,
    content: str,
) -> None:
    db.add_document(
        session_id,
        filename,
        pages=1,
        chunks=1,
        content=content,
    )


def _run_summary_app(session_id: str) -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state["active_session_id"] = session_id
    app.session_state["pending_summary"] = True
    app.run()
    return app


class FakeSummaryChain:
    def __init__(self, payload, captured):
        self.payload = payload
        self.captured = captured

    def invoke(self, inputs):
        self.captured["document"] = inputs["document"]
        return self.payload


def test_summary_ui_summarizes_multiple_documents(monkeypatch, tmp_path):
    db = _temp_database(monkeypatch, tmp_path)
    active = db.create_session("Summary", MODEL)
    _seed_document(db, active, "first.pdf", "First document body.")
    _seed_document(db, active, "second.pdf", "Second document body.")

    import ui.chat as chat_module

    captured: dict[str, str] = {}
    payload = {
        "raw": AIMessage(content=""),
        "parsed": {
            "title": "Combined summary",
            "summary": "Both documents were summarized.",
            "key_points": ["First point"],
            "suggested_questions": ["What is next?"],
        },
        "parsing_error": None,
    }
    monkeypatch.setattr(
        chat_module,
        "build_chat_model",
        lambda *args, **kwargs: object(),
    )
    monkeypatch.setattr(
        chat_module,
        "build_summary_chain",
        lambda llm: FakeSummaryChain(payload, captured),
    )

    app = _run_summary_app(active)

    assert not app.exception
    assert "First document body." in captured["document"]
    assert "Second document body." in captured["document"]
    assert any("### Combined summary" in item.value for item in app.markdown)
    messages = db.get_messages(active)
    assert [message["role"] for message in messages] == ["user", "assistant"]


def test_summary_ui_rejects_missing_document_content(monkeypatch, tmp_path):
    db = _temp_database(monkeypatch, tmp_path)
    active = db.create_session("Empty summary", MODEL)
    _seed_document(db, active, "empty.pdf", "")

    import ui.chat as chat_module

    monkeypatch.setattr(
        chat_module,
        "build_summary_chain",
        lambda llm: (_ for _ in ()).throw(AssertionError("must not be called")),
    )

    app = _run_summary_app(active)

    assert not app.exception
    assert any(
        "No document text available" in warning.value
        for warning in app.warning
    )
    assert db.get_messages(active) == []


def test_summary_ui_reports_gemini_failure(monkeypatch, tmp_path):
    db = _temp_database(monkeypatch, tmp_path)
    active = db.create_session("Failing summary", MODEL)
    _seed_document(db, active, "notes.pdf", "Some document text.")

    import ui.chat as chat_module

    def fail_model(*args, **kwargs):
        raise RuntimeError("quota exceeded")

    monkeypatch.setattr(chat_module, "build_chat_model", fail_model)

    app = _run_summary_app(active)

    assert not app.exception
    assert any(
        "quota exceeded" in error.value and "Could not summarize" in error.value
        for error in app.error
    )
    errors = db.list_errors(5)
    assert any(
        "Summary generation failed" in error["message"]
        and "quota exceeded" in error["message"]
        for error in errors
    )
    assert all(message["role"] != "assistant" for message in db.get_messages(active))


def test_summary_ui_reports_invalid_structured_response(monkeypatch, tmp_path):
    db = _temp_database(monkeypatch, tmp_path)
    active = db.create_session("Invalid summary", MODEL)
    _seed_document(db, active, "notes.pdf", "Some document text.")

    import ui.chat as chat_module

    raw = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "DocumentSummary",
                "args": {"title": "Missing summary"},
                "type": "tool_call",
                "id": "call-1",
            }
        ],
        response_metadata={"finish_reason": "STOP"},
    )
    payload = {"raw": raw, "parsed": None, "parsing_error": None}
    monkeypatch.setattr(
        chat_module,
        "build_chat_model",
        lambda *args, **kwargs: object(),
    )
    monkeypatch.setattr(
        chat_module,
        "build_summary_chain",
        lambda llm: FakeSummaryChain(payload, {}),
    )

    app = _run_summary_app(active)

    assert not app.exception
    assert any(
        "Could not parse the generated summary" in error.value
        for error in app.error
    )
    errors = db.list_errors(5)
    assert any("Summary parsing failed" in error["message"] for error in errors)
    assert all(message["role"] != "assistant" for message in db.get_messages(active))


def test_summary_ui_redacts_api_key_from_errors_and_logs(monkeypatch, tmp_path):
    db = _temp_database(monkeypatch, tmp_path)
    active = db.create_session("Secret summary", MODEL)
    _seed_document(db, active, "notes.pdf", "Some document text.")

    import ui.chat as chat_module

    def fail_model(*args, **kwargs):
        raise RuntimeError("request failed with test-key")

    monkeypatch.setattr(chat_module, "build_chat_model", fail_model)

    app = _run_summary_app(active)

    assert not app.exception
    assert any(
        "test-key" not in error.value and "[REDACTED]" in error.value
        for error in app.error
    )
    errors = db.list_errors(5)
    assert any("[REDACTED]" in error["message"] for error in errors)
    assert all("test-key" not in error["message"] for error in errors)
