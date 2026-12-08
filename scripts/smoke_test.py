"""Smoke test: verify imports, configuration and the local database.

This script never calls the Gemini API, so it is safe to run in CI or before
adding an API key. Use it to confirm your environment is wired correctly:

    python scripts/smoke_test.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import (  # noqa: E402
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    Settings,
    ensure_directories,
    model_options,
    normalize_model_id,
)
from nexus.database import ChatDatabase  # noqa: E402

import nexus.chains  # noqa: E402,F401
import nexus.evaluation  # noqa: E402,F401
import nexus.prompts  # noqa: E402,F401
import nexus.rag  # noqa: E402,F401
import nexus.utils  # noqa: E402,F401
import rag.document_loader as pdf_loader  # noqa: E402,F401
import rag.embeddings as pdf_embeddings  # noqa: E402,F401
import rag.text_splitter as pdf_splitter  # noqa: E402,F401
import rag.vector_store as pdf_store  # noqa: E402,F401
import ui.chat  # noqa: E402,F401
import ui.components  # noqa: E402,F401
import ui.sidebar  # noqa: E402,F401
import ui.styles  # noqa: E402,F401


def main() -> None:
    ensure_directories()

    with tempfile.TemporaryDirectory() as tmp:
        db = ChatDatabase(Path(tmp) / "smoke.db")
        session_id = db.create_session("Smoke", DEFAULT_CHAT_MODEL)
        db.add_message(session_id, "user", "hello")
        assert db.get_messages(session_id)[0]["content"] == "hello"

    settings = Settings()
    assert model_options(settings), "Model registry must not be empty"
    assert normalize_model_id("gemini-2.5-flash") == DEFAULT_CHAT_MODEL
    assert settings.embedding_model != settings.default_model
    assert "embedding" in settings.embedding_model
    assert DEFAULT_EMBEDDING_MODEL

    # Prompt and RAG wiring (pure construction, no model calls).
    assert set(nexus.prompts.chat_prompt().input_variables) == {
        "history",
        "question",
    }
    dynamic_variables = set(
        nexus.prompts.chat_prompt(with_defaults=False).input_variables
    )
    assert {
        "personality",
        "difficulty",
        "response_language",
        "history",
        "question",
    } <= dynamic_variables
    assert "context" in nexus.prompts.chat_prompt(with_context=True).input_variables
    assert len(nexus.prompts.PERSONALITIES) == 5
    assert len(nexus.evaluation.EVALUATION_PROMPTS) == 5
    assert nexus.rag.collection_name("abc-123_XYZ") == "nexus_abc123XYZ"
    assert pdf_loader.sanitize_filename("../../notes.pdf") == "notes.pdf"
    assert issubclass(pdf_loader.ScannedPDFError, pdf_loader.EmptyPDFError)
    assert nexus.chains.parse_document_summary(
        {
            "title": "Smoke",
            "summary": ["One sentence.", "Two sentences."],
            "key_points": [],
            "suggested_questions": [],
        }
    ).summary == "One sentence. Two sentences."
    assert pdf_store.collection_name("abc-123_XYZ") == "nexus_abc123XYZ"
    assert pdf_store.chunk_id("s", "notes.pdf", 0) == pdf_store.chunk_id(
        "s", "notes.pdf", 0
    )
    assert issubclass(pdf_embeddings.EmbeddingConfigurationError, ValueError)
    assert pdf_splitter.build_text_splitter(
        chunk_size=100, chunk_overlap=10
    ).split_text("hello world")
    assert nexus.chains.message_text("ok") == "ok"
    assert nexus.chains.extract_usage(None)["total_tokens"] == 0

    print(
        "Smoke test passed: imports, configuration, prompts, PDF processing, "
        "embeddings, vector storage, RAG helpers and SQLite are working."
    )
    if not settings.has_api_key:
        print("Note: GOOGLE_API_KEY is not set; chat calls will be disabled.")


if __name__ == "__main__":
    main()
