"""Tests for persistent ChromaDB storage using fake embeddings.

No Gemini API calls are made: a deterministic fake embedding function returns
three-dimensional vectors, while the real ChromaDB persistence layer is used.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from langchain_core.documents import Document

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import rag.vector_store as vector_store_module
from config import Settings
from rag.vector_store import (
    DuplicateDocumentError,
    EmptyChunksError,
    VectorStoreError,
    chunk_id,
    collection_name,
    delete_document_chunks,
    document_is_indexed,
    get_index_stats,
    get_indexed_documents,
    get_vector_store,
    index_document_chunks,
)


class FakeEmbeddings:
    """Deterministic embedding function that never calls an API."""

    def embed_documents(self, texts):
        return [
            [float(len(text)), float(index + 1), 0.5]
            for index, text in enumerate(texts)
        ]

    def embed_query(self, text):
        return [float(len(text)), 1.0, 0.5]


def _settings() -> Settings:
    return Settings(google_api_key="test-key")


def _store(tmp_path: Path, session_id: str = "session-1"):
    return get_vector_store(
        session_id,
        _settings(),
        persist_directory=tmp_path / "chroma",
        embedding_function=FakeEmbeddings(),
    )


def _chunks(
    filename: str = "paper.pdf",
    *,
    session_id: str = "session-1",
    page_count: int = 2,
) -> list[Document]:
    return [
        Document(
            page_content=f"{filename} page {page + 1} text",
            metadata={
                "source": filename,
                "session_id": session_id,
                "chunk": page,
                "page": page,
                "page_number": page + 1,
                "total_pages": page_count,
            },
        )
        for page in range(page_count)
    ]


def test_collection_name_keeps_only_alphanumerics():
    assert collection_name("abc-123_XYZ!@#") == "nexus_abc123XYZ"
    assert collection_name("") == "nexus_"


def test_chunk_ids_are_stable_and_unique_per_chunk():
    first = chunk_id("session-1", "paper.pdf", 0)
    same = chunk_id("session-1", "paper.pdf", 0)
    second = chunk_id("session-1", "paper.pdf", 1)

    assert first == same
    assert first != second
    assert first.startswith("chunk_")


def test_vector_store_initializes_empty_persistent_collection(tmp_path):
    store = _store(tmp_path)

    assert get_index_stats(
        "session-1", _settings(), vector_store=store
    ) == {"chunks": 0, "documents": []}
    assert (tmp_path / "chroma").exists()


def test_indexing_preserves_metadata_and_persists_across_instances(tmp_path):
    store = _store(tmp_path)
    chunks = _chunks()

    result = index_document_chunks(
        "session-1", chunks, _settings(), vector_store=store
    )

    assert result["filename"] == "paper.pdf"
    assert result["chunks"] == 2
    assert len(result["ids"]) == 2

    stored = store.get(include=["metadatas", "documents"])
    by_id = dict(zip(stored["ids"], stored["metadatas"]))
    assert set(by_id) == set(result["ids"])
    for metadata in by_id.values():
        assert metadata["source"] == "paper.pdf"
        assert metadata["session_id"] == "session-1"
        assert metadata["page_number"] in {1, 2}
        assert metadata["total_pages"] == 2

    reopened = _store(tmp_path)
    stats = get_index_stats(
        "session-1", _settings(), vector_store=reopened
    )
    assert stats["chunks"] == 2
    assert stats["documents"] == [
        {"filename": "paper.pdf", "chunks": 2, "pages": 2}
    ]


def test_duplicate_document_is_rejected(tmp_path):
    store = _store(tmp_path)
    chunks = _chunks()

    index_document_chunks(
        "session-1", chunks, _settings(), vector_store=store
    )

    with pytest.raises(DuplicateDocumentError, match="already indexed"):
        index_document_chunks(
            "session-1", chunks, _settings(), vector_store=store
        )

    assert get_index_stats(
        "session-1", _settings(), vector_store=store
    )["chunks"] == 2
    assert document_is_indexed(store, "paper.pdf") is True


def test_multiple_documents_are_supported_and_one_can_be_deleted(tmp_path):
    store = _store(tmp_path)

    index_document_chunks(
        "session-1",
        _chunks("paper.pdf"),
        _settings(),
        vector_store=store,
    )
    index_document_chunks(
        "session-1",
        _chunks("notes.pdf", page_count=1),
        _settings(),
        vector_store=store,
    )

    stats = get_index_stats("session-1", _settings(), vector_store=store)
    assert stats["chunks"] == 3
    assert [document["filename"] for document in stats["documents"]] == [
        "notes.pdf",
        "paper.pdf",
    ]

    delete_document_chunks(
        "session-1", "paper.pdf", _settings(), vector_store=store
    )

    stats = get_index_stats("session-1", _settings(), vector_store=store)
    assert stats == {
        "chunks": 1,
        "documents": [{"filename": "notes.pdf", "chunks": 1, "pages": 1}],
    }
    assert get_indexed_documents(
        "session-1", _settings(), vector_store=store
    ) == [{"filename": "notes.pdf", "chunks": 1, "pages": 1}]


def test_deleting_unknown_document_is_safe(tmp_path):
    store = _store(tmp_path)
    index_document_chunks(
        "session-1", _chunks(), _settings(), vector_store=store
    )

    delete_document_chunks(
        "session-1", "missing.pdf", _settings(), vector_store=store
    )

    assert get_index_stats(
        "session-1", _settings(), vector_store=store
    )["chunks"] == 2


def test_indexing_empty_chunks_raises():
    with pytest.raises(EmptyChunksError, match="No chunks"):
        index_document_chunks("session-1", [], _settings())


def test_indexing_mixed_sources_is_rejected(tmp_path):
    store = _store(tmp_path)
    chunks = _chunks("paper.pdf") + _chunks("notes.pdf", page_count=1)

    with pytest.raises(VectorStoreError, match="share a source"):
        index_document_chunks(
            "session-1", chunks, _settings(), vector_store=store
        )


def test_indexing_wraps_embedding_errors():
    class BrokenStore:
        def get(self, **kwargs):
            return {"ids": []}

        def add_documents(self, documents, ids=None):
            raise RuntimeError("embedding API unavailable")

    with pytest.raises(VectorStoreError, match="Could not generate embeddings"):
        index_document_chunks(
            "session-1", _chunks(), _settings(), vector_store=BrokenStore()
        )


def test_reading_stats_wraps_chroma_errors():
    class BrokenStore:
        def get(self, **kwargs):
            raise RuntimeError("database is locked")

    with pytest.raises(VectorStoreError, match="Could not read"):
        get_index_stats("session-1", _settings(), vector_store=BrokenStore())


def test_deleting_chunks_wraps_chroma_errors():
    class BrokenStore:
        def delete(self, **kwargs):
            raise RuntimeError("database is locked")

    with pytest.raises(VectorStoreError, match="Could not delete"):
        delete_document_chunks(
            "session-1", "paper.pdf", _settings(), vector_store=BrokenStore()
        )


def test_get_vector_store_wraps_initialization_errors(monkeypatch, tmp_path):
    def broken_embeddings(settings):
        raise RuntimeError("bad embedding configuration")

    monkeypatch.setattr(
        vector_store_module, "build_embeddings", broken_embeddings
    )

    with pytest.raises(VectorStoreError, match="Could not open"):
        get_vector_store(
            "session-1",
            _settings(),
            persist_directory=tmp_path / "chroma",
        )
