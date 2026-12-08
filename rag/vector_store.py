"""Persistent ChromaDB vector storage for PDF chunks.

This module only stores and inspects vectors. Retrieval and question answering
are deliberately not implemented here.

Key ideas for beginners:
- An embedding is a list of numbers representing text meaning.
- ChromaDB stores those vectors plus the original text and metadata on disk.
- Each chat session gets its own collection, so documents never leak between
  conversations.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document

from config import CHROMA_DIR, Settings
from rag.embeddings import EmbeddingConfigurationError, build_embeddings


class VectorStoreError(ValueError):
    """A friendly error raised when vector storage cannot be read or written."""


class DuplicateDocumentError(VectorStoreError):
    """The same document filename is already indexed in this session."""


class EmptyChunksError(VectorStoreError):
    """No chunks were supplied for indexing."""


def collection_name(session_id: str) -> str:
    """Chroma collection names allow only alphanumerics, dashes and underscores."""
    safe = "".join(char for char in session_id if char.isalnum())
    return f"nexus_{safe}"


def chunk_id(session_id: str, filename: str, chunk_index: int) -> str:
    """Return a stable ID for one chunk.

    Stable IDs make Chroma's upsert behaviour idempotent: re-indexing the same
    session/document/chunk updates the existing vector instead of adding a
    random duplicate.
    """
    raw = f"{session_id}|{filename}|{chunk_index}".encode("utf-8")
    return f"chunk_{hashlib.sha256(raw).hexdigest()}"


def get_vector_store(
    session_id: str,
    settings: Settings,
    *,
    persist_directory: str | Path | None = None,
    embedding_function: Any | None = None,
) -> Chroma:
    """Open a persistent, per-session Chroma collection."""
    directory = Path(persist_directory or CHROMA_DIR)
    directory.mkdir(parents=True, exist_ok=True)

    try:
        embeddings = (
            embedding_function
            if embedding_function is not None
            else build_embeddings(settings)
        )
        return Chroma(
            collection_name=collection_name(session_id),
            embedding_function=embeddings,
            persist_directory=str(directory),
        )
    except (VectorStoreError, EmbeddingConfigurationError):
        raise
    except Exception as exc:  # noqa: BLE001
        raise VectorStoreError(
            "Could not open the local ChromaDB vector store."
        ) from exc


def document_is_indexed(vector_store: Any, filename: str) -> bool:
    """Return True when at least one chunk with this source exists."""
    result = vector_store.get(
        where={"source": filename},
        limit=1,
        include=["metadatas"],
    )
    return bool(result.get("ids"))


def _source_from_chunks(chunks: list[Document]) -> str:
    if not chunks:
        raise EmptyChunksError("No chunks were supplied for embedding.")

    source = chunks[0].metadata.get("source")
    if not source:
        raise VectorStoreError("Every chunk must include a source filename.")

    source = str(source)
    for chunk in chunks:
        if str(chunk.metadata.get("source", "")) != source:
            raise VectorStoreError(
                "All chunks in one indexing request must share a source filename."
            )
    return source


def index_document_chunks(
    session_id: str,
    chunks: list[Document],
    settings: Settings,
    *,
    vector_store: Any | None = None,
    allow_duplicate: bool = False,
) -> dict[str, Any]:
    """Embed and upsert one document's chunks into ChromaDB.

    The source filename is checked first so accidentally uploading the same PDF
    twice does not create a second copy. Stable chunk IDs are still used as a
    second line of defence.
    """
    source = _source_from_chunks(chunks)
    store = vector_store or get_vector_store(session_id, settings)

    if not allow_duplicate:
        try:
            already_indexed = document_is_indexed(store, source)
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(
                "Could not check whether the document is already indexed."
            ) from exc
        if already_indexed:
            raise DuplicateDocumentError(
                f"{source} is already indexed in this conversation. "
                "Delete its indexed document first, then add it again."
            )

    ids = []
    for index, chunk in enumerate(chunks):
        try:
            chunk_index = int(chunk.metadata.get("chunk", index))
        except (TypeError, ValueError):
            chunk_index = index
        ids.append(chunk_id(session_id, source, chunk_index))
    try:
        store.add_documents(chunks, ids=ids)
    except Exception as exc:  # noqa: BLE001
        raise VectorStoreError(
            "Could not generate embeddings or store the document chunks."
        ) from exc

    return {"filename": source, "chunks": len(chunks), "ids": ids}


def delete_document_chunks(
    session_id: str,
    filename: str,
    settings: Settings,
    *,
    vector_store: Any | None = None,
) -> None:
    """Delete every vector whose source metadata matches ``filename``."""
    if not filename:
        raise VectorStoreError("A document filename is required for deletion.")
    store = vector_store or get_vector_store(session_id, settings)
    try:
        store.delete(where={"source": filename})
    except Exception as exc:  # noqa: BLE001
        raise VectorStoreError(
            f"Could not delete the indexed vectors for {filename}."
        ) from exc


def _documents_from_metadatas(metadatas: list[Any]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for metadata in metadatas:
        if not isinstance(metadata, dict):
            continue
        source = str(metadata.get("source") or "unknown")
        entry = grouped.setdefault(
            source,
            {"filename": source, "chunks": 0, "page_numbers": set()},
        )
        entry["chunks"] += 1

        page_number = metadata.get("page_number")
        if isinstance(page_number, int):
            entry["page_numbers"].add(page_number)
        else:
            page_value = metadata.get("page")
            if isinstance(page_value, int):
                entry["page_numbers"].add(page_value + 1)

    documents = [
        {
            "filename": entry["filename"],
            "chunks": entry["chunks"],
            "pages": len(entry["page_numbers"]),
        }
        for entry in grouped.values()
    ]
    return sorted(documents, key=lambda item: item["filename"].casefold())


def get_indexed_documents(
    session_id: str,
    settings: Settings,
    *,
    vector_store: Any | None = None,
) -> list[dict[str, Any]]:
    """Return indexed document names and chunk/page counts from ChromaDB."""
    store = vector_store or get_vector_store(session_id, settings)
    try:
        result = store.get(include=["metadatas"])
    except Exception as exc:  # noqa: BLE001
        raise VectorStoreError(
            "Could not read indexed documents from ChromaDB."
        ) from exc
    return _documents_from_metadatas(result.get("metadatas") or [])


def get_index_stats(
    session_id: str,
    settings: Settings,
    *,
    vector_store: Any | None = None,
) -> dict[str, Any]:
    """Return stored chunk count plus per-document index information."""
    store = vector_store or get_vector_store(session_id, settings)
    try:
        result = store.get(include=["metadatas"])
    except Exception as exc:  # noqa: BLE001
        raise VectorStoreError("Could not read the ChromaDB index.") from exc

    ids = result.get("ids") or []
    documents = _documents_from_metadatas(result.get("metadatas") or [])
    return {"chunks": len(ids), "documents": documents}
