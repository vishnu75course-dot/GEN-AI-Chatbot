"""Semantic retrieval from ChromaDB vector storage.

This module provides retrieval functions for RAG question answering:
- Semantic similarity search using ChromaDB
- Configurable Top-K retrieval
- Optional similarity threshold filtering
- Filter retrieval by selected document filename
- Support multiple indexed PDFs

Key ideas for beginners:
- Retrieval converts the user's question into an embedding vector.
- ChromaDB finds the stored chunks whose vectors are closest to the question.
- The retrieved chunks become the "context" that the LLM uses to answer.
- Each session has its own Chroma collection, so documents never leak
  between conversations.
"""

from __future__ import annotations

from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document

from config import CHROMA_DIR, Settings
from rag.embeddings import EmbeddingConfigurationError, build_embeddings
from rag.vector_store import (
    VectorStoreError,
    collection_name,
    get_vector_store,
)


class RetrieverError(ValueError):
    """A friendly error raised when retrieval cannot be performed."""


class NoRelevantDocumentsError(RetrieverError):
    """The query returned no relevant document chunks."""


class FakeEmbeddings:
    """Deterministic embedding function that never calls an API.

    Used in tests to avoid real Gemini embedding calls.
    """

    def embed_documents(self, texts):
        return [
            [float(len(text)), float(index + 1), 0.5]
            for index, text in enumerate(texts)
        ]

    def embed_query(self, text):
        return [float(len(text)), 1.0, 0.5]


def retrieve_chunks(
    session_id: str,
    settings: Settings,
    question: str,
    *,
    k: int | None = None,
    similarity_threshold: float | None = None,
    document_filter: str | None = None,
    vector_store: Any | None = None,
) -> list[Document]:
    """Retrieve the most relevant chunks for a question.

    Args:
        session_id: The chat session ID (used to select the Chroma collection).
        settings: Application settings (holds embedding model and defaults).
        question: The user's question to embed and search for.
        k: Maximum number of chunks to return. Defaults to
            ``settings.retriever_k``.
        similarity_threshold: Optional minimum similarity score. ChromaDB
            returns distance scores; lower is better. This parameter filters
            out chunks whose distance exceeds the threshold.
        document_filter: Optional filename to restrict retrieval to a single
            document. When None, all indexed documents are searched.
        vector_store: Optional pre-opened Chroma store. When None, a new store
            is opened from ``settings``.

    Returns:
        A list of LangChain ``Document`` objects, each containing the chunk
        text and metadata (source, page, page_number, document_id, chunk_id,
        session_id).

    Raises:
        RetrieverError: If the vector store cannot be opened or queried.
        NoRelevantDocumentsError: If no chunks match the query (or threshold).
    """
    store = vector_store or get_vector_store(session_id, settings)

    top_k = k or settings.retriever_k
    if top_k <= 0:
        top_k = 1

    search_kwargs: dict[str, Any] = {"k": top_k}

    if document_filter:
        search_kwargs["where"] = {"source": document_filter}

    try:
        if similarity_threshold is not None:
            # ChromaDB returns distance scores; lower distance = more similar.
            # We filter results client-side after retrieval since Chroma's
            # score_threshold support varies by version.
            results = store.similarity_search_with_score(
                query=question,
                k=top_k,
                filter=search_kwargs.get("where"),
            )
            filtered: list[Document] = []
            for doc, score in results:
                if score <= similarity_threshold:
                    filtered.append(doc)
            if not filtered:
                raise NoRelevantDocumentsError(
                    "No document chunks matched the similarity threshold. "
                    "Try rephrasing your question or lowering the threshold."
                )
            return filtered[:top_k]

        results = store.similarity_search(
            query=question,
            k=top_k,
            filter=search_kwargs.get("where"),
        )
        if not results:
            raise NoRelevantDocumentsError(
                "No relevant document chunks found. "
                "Try uploading a PDF or rephrasing your question."
            )
        return results

    except NoRelevantDocumentsError:
        raise
    except EmbeddingConfigurationError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise RetrieverError(
            "Could not retrieve document chunks from ChromaDB."
        ) from exc


def get_relevant_chunks(
    session_id: str,
    settings: Settings,
    question: str,
    *,
    k: int | None = None,
    similarity_threshold: float | None = None,
    document_filter: str | None = None,
    vector_store: Any | None = None,
) -> dict[str, Any]:
    """Retrieve chunks and return them with metadata for UI display.

    Returns a dict with:
        - ``documents``: list of ``Document`` objects
        - ``sources``: de-duplicated list of source filenames
        - ``chunk_count``: number of chunks returned
        - ``query``: the original question
    """
    documents = retrieve_chunks(
        session_id,
        settings,
        question,
        k=k,
        similarity_threshold=similarity_threshold,
        document_filter=document_filter,
        vector_store=vector_store,
    )

    # De-duplicate sources while preserving order
    seen: set[str] = set()
    sources: list[str] = []
    for doc in documents:
        source = str(doc.metadata.get("source", "unknown"))
        if source not in seen:
            seen.add(source)
            sources.append(source)

    return {
        "documents": documents,
        "sources": sources,
        "chunk_count": len(documents),
        "query": question,
    }
