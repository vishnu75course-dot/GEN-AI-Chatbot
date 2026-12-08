"""Headless UI tests for the Stage 4 documents panel."""

from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "app.py"

sys.path.insert(0, str(ROOT))

from nexus.database import ChatDatabase

MODEL = "gemini-3.5-flash-lite"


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
    *,
    filename: str = "notes.pdf",
    pages: int = 2,
    chunks: int = 5,
    content: str = "Extracted preview text from the PDF.",
) -> int:
    return db.add_document(
        session_id,
        filename,
        pages=pages,
        chunks=chunks,
        content=content,
    )


def _run_app(session_id: str) -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state["active_session_id"] = session_id
    app.run()
    return app


def test_documents_panel_shows_name_pages_chunks_status_and_preview(
    monkeypatch, tmp_path
):
    db = _temp_database(monkeypatch, tmp_path)
    active = db.create_session("Documents", MODEL)
    _seed_document(db, active)

    app = _run_app(active)

    assert not app.exception
    markdown_values = [element.value for element in app.markdown]
    assert any("notes.pdf" in value for value in markdown_values)

    captions = [element.value for element in app.caption]
    assert any(
        "Pages: 2" in value
        and "Chunks: 5" in value
        and "Extraction: Extracted" in value
        for value in captions
    )
    assert any(
        expander.label == "Preview notes.pdf" for expander in app.expander
    )
    assert any(
        "Extracted preview text" in element.value for element in app.text
    )


def test_remove_document_deletes_row_and_its_vectors(
    monkeypatch, tmp_path
):
    db = _temp_database(monkeypatch, tmp_path)
    active = db.create_session("Documents", MODEL)
    _seed_document(db, active)
    removed_vectors: list[tuple[str, str]] = []

    import ui.sidebar as sidebar_module

    monkeypatch.setattr(
        sidebar_module,
        "delete_document_index",
        lambda session_id, filename, settings: removed_vectors.append(
            (session_id, filename)
        ),
    )

    app = _run_app(active)
    remove_button = next(
        button
        for button in app.button
        if button.label == "Remove this document"
    )
    remove_button.click()
    app.run()

    assert not app.exception
    assert db.list_documents(active) == []
    assert removed_vectors == [(active, "notes.pdf")]


def test_remove_duplicate_filename_keeps_remaining_document_index(
    monkeypatch, tmp_path
):
    db = _temp_database(monkeypatch, tmp_path)
    active = db.create_session("Documents", MODEL)
    _seed_document(db, active, content="First copy")
    _seed_document(db, active, content="Second copy")
    removed_vectors: list[tuple[str, str]] = []

    import ui.sidebar as sidebar_module

    monkeypatch.setattr(
        sidebar_module,
        "delete_document_index",
        lambda session_id, filename, settings: removed_vectors.append(
            (session_id, filename)
        ),
    )

    app = _run_app(active)
    remove_button = next(
        button
        for button in app.button
        if button.label == "Remove this document"
    )
    remove_button.click()
    app.run()

    assert not app.exception
    remaining = db.list_documents(active)
    assert len(remaining) == 1
    assert remaining[0]["content"] == "Second copy"
    assert removed_vectors == []


def test_vector_database_section_shows_stats_and_indexed_names(
    monkeypatch, tmp_path
):
    db = _temp_database(monkeypatch, tmp_path)
    active = db.create_session("Vectors", MODEL)

    import ui.sidebar as sidebar_module

    monkeypatch.setattr(
        sidebar_module,
        "get_index_stats",
        lambda session_id, settings: {
            "chunks": 7,
            "documents": [
                {"filename": "notes.pdf", "chunks": 7, "pages": 2}
            ],
        },
    )

    app = _run_app(active)

    assert not app.exception
    assert any(
        metric.label == "Stored chunks" and metric.value == "7"
        for metric in app.metric
    )
    captions = [element.value for element in app.caption]
    assert any("notes.pdf - 7 chunks / 2 pages" in value for value in captions)
    assert any(
        box.label == "Select indexed document" for box in app.selectbox
    )


def test_vector_database_delete_removes_vectors_and_document_row(
    monkeypatch, tmp_path
):
    db = _temp_database(monkeypatch, tmp_path)
    active = db.create_session("Vectors", MODEL)
    _seed_document(db, active)
    deleted: list[tuple[str, str]] = []

    import ui.sidebar as sidebar_module

    monkeypatch.setattr(
        sidebar_module,
        "get_index_stats",
        lambda session_id, settings: {
            "chunks": 5,
            "documents": [
                {"filename": "notes.pdf", "chunks": 5, "pages": 2}
            ],
        },
    )
    monkeypatch.setattr(
        sidebar_module,
        "delete_indexed_document",
        lambda session_id, filename, settings: deleted.append(
            (session_id, filename)
        ),
    )

    app = _run_app(active)
    delete_button = next(
        button
        for button in app.button
        if button.label == "Delete selected indexed document"
    )
    delete_button.click()
    app.run()

    assert not app.exception
    assert deleted == [(active, "notes.pdf")]
    assert db.list_documents(active) == []
