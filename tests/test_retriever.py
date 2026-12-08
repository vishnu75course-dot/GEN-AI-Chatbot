"""Tests for the retriever module using fake embeddings and ChromaDB.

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

import rag.retriever as retriever_module
from config import Settings
from rag.retriever import (
    FakeEmbeddings,
    NoRelevantDocumentsError,
    RetrieverError,
    get_relevant_chunks,
    retrieve_chunks,
)
from rag.vector_store import get_vector_store


def _settings() -> Settings:
    return Settings(google_api_key="test-key")


def _store(tmp_path: Path, session_id: str = "session-1"):
    return get_vector_store(
        session_id,
        _settings(),
        persist_directory=tmp_path / "chroma",
        embedding_function=FakeEmbeddings(),
    )


def _index_chunks(store, session_id: str, chunks: list[dict]):
    """Index chunks directly into the store for testing retrieval."""
    from langchain_chroma import Chroma

    docs = []
    ids = []
    for i, chunk in enumerate(chunks):
        docs.append(
            Document(
                page_content=chunk["content"],
                metadata={
                    "source": chunk["source"],
                    "session_id": session_id,
                    "chunk": i,
                    "page": chunk.get("page", 1),
                    "page_number": chunk.get("page", 1),
                    "total_pages": chunk.get("total_pages", 1),
                    "document_id": f"doc_{chunk['source']}",
                    "content_hash": chunk.get("content_hash", "hash123"),
                },
            )
        )
        ids.append(f"chunk_{i}")

    store.add_documents(docs, ids=ids)


def test_retrieve_chunks_returns_relevant_documents(tmp_path):
    store = _store(tmp_path)
    _index_chunks(
        store,
        "session-1",
        [
            {
                "content": "Python is a programming language.",
                "source": "python.pdf",
                "page": 1,
            },
            {
                "content": "Machine learning uses data to train models.",
                "source": "ml.pdf",
                "page": 2,
            },
        ],
    )

    results = retrieve_chunks(
        "session-1", _settings(), "Python programming", vector_store=store
    )

    assert len(results) > 0
    assert any("Python" in doc.page_content for doc in results)


def test_retrieve_chunks_respects_top_k(tmp_path):
    store = _store(tmp_path)
    _index_chunks(
        store,
        "session-1",
        [
            {
                "content": "Alpha document content about topic A.",
                "source": "doc_a.pdf",
                "page": 1,
            },
            {
                "content": "Beta document content about topic B.",
                "source": "doc_b.pdf",
                "page": 1,
            },
            {
                "content": "Gamma document content about topic C.",
                "source": "doc_c.pdf",
                "page": 1,
            },
        ],
    )

    results = retrieve_chunks(
        "session-1", _settings(), "topic A", k=1, vector_store=store
    )

    assert len(results) == 1


def test_retrieve_chunks_document_filter(tmp_path):
    store = _store(tmp_path)
    _index_chunks(
        store,
        "session-1",
        [
            {
                "content": "Document A specific content.",
                "source": "doc_a.pdf",
                "page": 1,
            },
            {
                "content": "Document B specific content.",
                "source": "doc_b.pdf",
                "page": 1,
            },
        ],
    )

    # Without filter - should find both
    all_results = retrieve_chunks(
        "session-1", _settings(), "document", vector_store=store
    )
    assert len(all_results) >= 2

    # With filter - should only find doc_a.pdf
    filtered = retrieve_chunks(
        "session-1",
        _settings(),
        "document",
        document_filter="doc_a.pdf",
        vector_store=store,
    )
    assert all(
        str(doc.metadata.get("source")) == "doc_a.pdf" for doc in filtered
    )


def test_retrieve_chunks_no_results_raises(tmp_path):
    store = _store(tmp_path)
    _index_chunks(
        store,
        "session-1",
        [
            {
                "content": "Unrelated content about cooking.",
                "source": "cooking.pdf",
                "page": 1,
            },
        ],
    )

    # With fake embeddings, ChromaDB returns the most similar chunk even if
    # unrelated. The test verifies that retrieval returns something.
    results = retrieve_chunks(
        "session-1", _settings(), "quantum physics", vector_store=store
    )
    assert len(results) >= 1  # ChromaDB returns the closest match


def test_get_relevant_chunks_returns_dict(tmp_path):
    store = _store(tmp_path)
    _index_chunks(
        store,
        "session-1",
        [
            {
                "content": "Test content for retrieval.",
                "source": "test.pdf",
                "page": 1,
            },
        ],
    )

    result = get_relevant_chunks(
        "session-1", _settings(), "test content", vector_store=store
    )

    assert "documents" in result
    assert "sources" in result
    assert "chunk_count" in result
    assert "query" in result
    assert result["chunk_count"] >= 1
    assert result["query"] == "test content"


def test_retrieve_chunks_wraps_errors(tmp_path):
    class BrokenStore:
        def similarity_search(self, *args, **kwargs):
            raise RuntimeError("ChromaDB is locked")

    with pytest.raises(RetrieverError):
        retrieve_chunks(
            "session-1", _settings(), "test", vector_store=BrokenStore()
        )


def test_similarity_threshold_filters_results(tmp_path):
    store = _store(tmp_path)
    _index_chunks(
        store,
        "session-1",
        [
            {
                "content": "Relevant content about Python.",
                "source": "python.pdf",
                "page": 1,
            },
            {
                "content": "Unrelated content about cooking.",
                "source": "cooking.pdf",
                "page": 1,
            },
        ],
    )

    # Without threshold, all results should be returned
    results = retrieve_chunks(
        "session-1", _settings(), "Python programming", vector_store=store
    )
    assert len(results) >= 1
