"""Retrieval-Augmented Generation (RAG) pipeline.

Pipeline overview
-----------------
1. Validate and load a PDF with the UI-independent ``rag`` package
   (``PyPDFLoader`` returns one ``Document`` per page).
2. Split pages into overlapping chunks with ``RecursiveCharacterTextSplitter``.
3. Embed each chunk with Gemini embeddings.
4. Persist vectors in a per-session ChromaDB collection.
5. At query time, embed the question, retrieve the top-k chunks, and feed them
   to the chat prompt as grounded context.

Stage 5 moved embedding creation and ChromaDB storage into
``rag/embeddings.py`` and ``rag/vector_store.py``. The functions below are thin
application-facing wrappers so the existing chat UI keeps working unchanged.
"""

from __future__ import annotations

from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document

from config import Settings
from rag.document_loader import load_pdf
from rag.embeddings import build_embeddings
from rag.text_splitter import split_documents
from rag.vector_store import (
    DuplicateDocumentError,
    VectorStoreError,
    collection_name,
    delete_document_chunks,
    get_index_stats as _get_index_stats,
    get_indexed_documents as _get_indexed_documents,
    get_vector_store,
    index_document_chunks,
)


def get_vectorstore(session_id: str, settings: Settings) -> Chroma:
    """Open the persistent Chroma collection for one session."""
    return get_vector_store(session_id, settings)


def get_retriever(session_id: str, settings: Settings, k: int | None = None):
    vectorstore = get_vectorstore(session_id, settings)
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k or settings.retriever_k},
    )


def session_has_documents(session_id: str, settings: Settings) -> bool:
    """True when the session's Chroma collection contains at least one chunk."""
    try:
        return get_index_stats(session_id, settings)["chunks"] > 0
    except Exception:
        return False


def ingest_pdf(
    file_bytes: bytes,
    filename: str,
    session_id: str,
    settings: Settings,
) -> dict[str, Any]:
    """Load, split, embed and store a PDF for the given session.

    PDF loading and chunking are delegated to the UI-independent ``rag``
    package. Embedding and ChromaDB storage are delegated to
    ``rag/vector_store.py``. Duplicate source filenames are rejected before any
    vectors are added.
    """
    loaded = load_pdf(
        file_bytes,
        filename,
        max_bytes=settings.max_upload_bytes,
    )
    chunks = split_documents(
        loaded.documents,
        filename=loaded.filename,
        session_id=session_id,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    vectorstore = get_vectorstore(session_id, settings)
    index_result = index_document_chunks(
        session_id,
        chunks,
        settings,
        vector_store=vectorstore,
    )

    return {
        "filename": loaded.filename,
        "pages": loaded.page_count,
        "chunks": len(chunks),
        "content": loaded.text,
        "indexed": True,
        "chunk_ids": index_result["ids"],
    }


def delete_session_index(session_id: str, settings: Settings) -> None:
    """Remove the session's vector collection (used on clear/delete)."""
    try:
        get_vectorstore(session_id, settings).delete_collection()
    except Exception:
        # Nothing to delete or the collection never existed.
        pass


def delete_indexed_document(
    session_id: str, filename: str, settings: Settings
) -> None:
    """Delete one document's vectors, raising a friendly error on failure."""
    delete_document_chunks(
        session_id,
        filename,
        settings,
        vector_store=get_vectorstore(session_id, settings),
    )


def delete_document_index(
    session_id: str, filename: str, settings: Settings
) -> None:
    """Backward-compatible deletion used by the Stage 4 document panel."""
    try:
        delete_indexed_document(session_id, filename, settings)
    except VectorStoreError:
        # The document may not have been indexed, or the collection is absent.
        pass


def get_indexed_documents(
    session_id: str, settings: Settings
) -> list[dict[str, Any]]:
    """Return indexed document names and chunk/page counts."""
    return _get_indexed_documents(
        session_id,
        settings,
        vector_store=get_vectorstore(session_id, settings),
    )


def get_index_stats(
    session_id: str, settings: Settings
) -> dict[str, Any]:
    """Return the stored chunk count and indexed document details."""
    return _get_index_stats(
        session_id,
        settings,
        vector_store=get_vectorstore(session_id, settings),
    )


def numeric_sources(documents: list[Document]) -> list[str]:
    """Return a de-duplicated, ordered list of source document names."""
    seen: set[str] = set()
    ordered: list[str] = []
    for doc in documents:
        source = str(doc.metadata.get("source", "unknown"))
        if source not in seen:
            seen.add(source)
            ordered.append(source)
    return ordered


def format_context(documents: list[Document]) -> str:
    """Concatenate retrieved chunks with lightweight source markers."""
    blocks: list[str] = []
    for index, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "unknown")
        blocks.append(f"[{index}] Source: {source}\n{doc.page_content}")
    return "\n\n".join(blocks)
