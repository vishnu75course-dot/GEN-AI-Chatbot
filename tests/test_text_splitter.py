"""Tests for validated chunking and chunk metadata."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from langchain_core.documents import Document

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag.text_splitter import (
    ChunkingError,
    build_text_splitter,
    split_documents,
)


def test_split_documents_attaches_source_session_and_chunk_metadata():
    pages = [
        Document(
            page_content="Alpha beta gamma. " * 80,
            metadata={"source": "original.pdf", "page": 0, "page_number": 1},
        )
    ]

    chunks = split_documents(
        pages,
        filename="paper.pdf",
        session_id="session-1",
        chunk_size=150,
        chunk_overlap=20,
    )

    assert len(chunks) > 1
    assert all(chunk.metadata["source"] == "paper.pdf" for chunk in chunks)
    assert all(
        chunk.metadata["session_id"] == "session-1" for chunk in chunks
    )
    assert [chunk.metadata["chunk"] for chunk in chunks] == list(
        range(len(chunks))
    )
    assert all(chunk.metadata["page"] == 0 for chunk in chunks)
    assert all(chunk.metadata["page_number"] == 1 for chunk in chunks)


def test_split_documents_derives_page_number_when_missing():
    pages = [
        Document(
            page_content="A sentence with enough words to split. " * 40,
            metadata={"page": 2},
        )
    ]

    chunks = split_documents(
        pages,
        filename="paper.pdf",
        session_id="session-1",
        chunk_size=120,
        chunk_overlap=10,
    )

    assert chunks
    assert all(chunk.metadata["page"] == 2 for chunk in chunks)
    assert all(chunk.metadata["page_number"] == 3 for chunk in chunks)


def test_split_documents_applies_overlap_between_adjacent_chunks():
    text = "abcdefghijklmnopqrstuvwxyz" * 10

    chunks = split_documents(
        [Document(page_content=text, metadata={"page": 0, "page_number": 1})],
        filename="paper.pdf",
        session_id="session-1",
        chunk_size=50,
        chunk_overlap=10,
    )

    assert len(chunks) >= 2
    assert chunks[0].page_content[-10:] == chunks[1].page_content[:10]


def test_split_documents_requires_pages():
    with pytest.raises(ChunkingError, match="No pages"):
        split_documents(
            [],
            filename="paper.pdf",
            session_id="session-1",
            chunk_size=100,
            chunk_overlap=10,
        )


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap", "message"),
    [
        (0, 10, "greater than zero"),
        (100, -1, "cannot be negative"),
        (100, 100, "smaller than chunk_size"),
        ("bad", 10, "whole numbers"),
    ],
)
def test_build_text_splitter_rejects_invalid_settings(
    chunk_size, chunk_overlap, message
):
    with pytest.raises(ChunkingError, match=message):
        build_text_splitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
