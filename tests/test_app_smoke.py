"""Headless Streamlit boot tests.

The no-key test verifies the friendly setup screen. The fake-key test renders
the full sidebar against a temporary SQLite database; it never calls Gemini.
"""

from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "app.py"

sys.path.insert(0, str(ROOT))


def test_app_boots_without_api_key(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.run()

    assert not app.exception
    assert any("API key" in warning.value for warning in app.warning)


def test_app_renders_sidebar_with_fake_key(monkeypatch, tmp_path):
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

    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.run()

    assert not app.exception
    labels = [button.label for button in app.button]
    assert "+ New chat" in labels
    assert any("New chat" in label for label in labels)
    selectbox_labels = [box.label for box in app.selectbox]
    assert "Assistant personality" in selectbox_labels
    assert "Difficulty level" in selectbox_labels
    assert "Response language" in selectbox_labels
    assert any(
        expander.label == "View active assistant instructions"
        for expander in app.expander
    )
    assert (tmp_path / "app.db").exists()
