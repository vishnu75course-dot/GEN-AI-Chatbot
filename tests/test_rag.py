"""Tests for RAG helpers and PDF ingestion (embeddings are mocked).

No Gemini API key or network access is required: the embedding vector store is
replaced with an in-memory fake, so only the load -> split -> metadata pipeline
is exercised.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from langchain_core.documents import Document

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import nexus.rag as rag
import rag.document_loader as document_loader
from config import Settings
from nexus.rag import collection_name, format_context, numeric_sources
from rag.document_loader import EmptyPDFError
from rag.vector_store import DuplicateDocumentError


def test_collection_name_keeps_only_alphanumerics():
    assert collection_name("abc-123_XYZ!@#") == "nexus_abc123XYZ"
    assert collection_name("") == "nexus_"


def test_numeric_sources_dedupes_and_preserves_order():
    documents = [
        Document(page_content="a", metadata={"source": "a.pdf"}),
        Document(page_content="b", metadata={}),
        Document(page_content="c", metadata={"source": "a.pdf"}),
        Document(page_content="d", metadata={"source": "b.pdf"}),
    ]

    assert numeric_sources(documents) == ["a.pdf", "unknown", "b.pdf"]


def test_format_context_adds_numbered_source_markers():
    documents = [
        Document(page_content="alpha", metadata={"source": "a.pdf"}),
        Document(page_content="beta", metadata={}),
    ]

    text = format_context(documents)

    assert "[1] Source: a.pdf" in text
    assert "[2] Source: unknown" in text
    assert "alpha" in text
    assert "beta" in text


def test_ingest_pdf_rejects_non_pdf_bytes():
    settings = Settings(google_api_key="test-key")

    with pytest.raises(ValueError, match="not a valid PDF"):
        rag.ingest_pdf(b"not a pdf", "notes.pdf", "session-1", settings)


def test_ingest_pdf_splits_stores_and_cleans_up(
    monkeypatch, tmp_path, text_pdf_bytes
):
    added: dict[str, object] = {}

    class FakeVectorStore:
        def get(self, **kwargs):
            return {"ids": [], "metadatas": []}

        def add_documents(self, documents, ids=None):
            added["documents"] = documents
            added["ids"] = ids

    monkeypatch.setattr(document_loader, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(
        rag,
        "get_vectorstore",
        lambda session_id, settings: FakeVectorStore(),
    )

    settings = Settings(google_api_key="test-key", chunk_size=200, chunk_overlap=20)
    result = rag.ingest_pdf(
        text_pdf_bytes(["Hello world. " * 100]),
        "paper.pdf",
        "session-123",
        settings,
    )

    documents = added["documents"]
    ids = added["ids"]

    assert result["filename"] == "paper.pdf"
    assert result["pages"] == 1
    assert result["chunks"] == len(documents) > 0
    assert len(ids) == len(documents)
    assert all(doc.metadata["source"] == "paper.pdf" for doc in documents)
    assert all(doc.metadata["session_id"] == "session-123" for doc in documents)
    assert [doc.metadata["chunk"] for doc in documents] == list(
        range(len(documents))
    )
    assert not any(tmp_path.iterdir()), "temporary upload file should be removed"


def test_ingest_pdf_rejects_duplicate_document(
    monkeypatch, tmp_path, text_pdf_bytes
):
    class AlreadyIndexedVectorStore:
        def get(self, **kwargs):
            return {"ids": ["existing-chunk"], "metadatas": [{}]}

        def add_documents(self, documents, ids=None):
            raise AssertionError("duplicate document should not be added")

    monkeypatch.setattr(document_loader, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(
        rag,
        "get_vectorstore",
        lambda session_id, settings: AlreadyIndexedVectorStore(),
    )

    with pytest.raises(DuplicateDocumentError, match="already indexed"):
        rag.ingest_pdf(
            text_pdf_bytes(["Hello world. " * 50]),
            "paper.pdf",
            "session-1",
            Settings(google_api_key="x"),
        )


def test_ingest_pdf_rejects_empty_upload():
    with pytest.raises(EmptyPDFError, match="empty"):
        rag.ingest_pdf(
            b"", "empty.pdf", "session-1", Settings(google_api_key="x")
        )


def test_ingest_pdf_rejects_pdf_without_extractable_text(
    monkeypatch, tmp_path, blank_pdf_bytes
):
    monkeypatch.setattr(document_loader, "UPLOAD_DIR", tmp_path)

    with pytest.raises(EmptyPDFError, match="no extractable text"):
        rag.ingest_pdf(
            blank_pdf_bytes,
            "blank.pdf",
            "session-1",
            Settings(google_api_key="x"),
        )

    assert not any(tmp_path.iterdir())


def test_delete_document_index_filters_by_source(monkeypatch):
    captured: dict[str, object] = {}

    class FakeVectorStore:
        def delete(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(
        rag,
        "get_vectorstore",
        lambda session_id, settings: FakeVectorStore(),
    )

    rag.delete_document_index(
        "session-1", "paper.pdf", Settings(google_api_key="x")
    )

    assert captured == {"where": {"source": "paper.pdf"}}


def test_delete_document_index_swallows_vector_store_errors(monkeypatch):
    class BrokenVectorStore:
        def delete(self, **kwargs):
            raise RuntimeError("collection is gone")

    monkeypatch.setattr(
        rag,
        "get_vectorstore",
        lambda session_id, settings: BrokenVectorStore(),
    )

    rag.delete_document_index(
        "session-1", "paper.pdf", Settings(google_api_key="x")
    )
