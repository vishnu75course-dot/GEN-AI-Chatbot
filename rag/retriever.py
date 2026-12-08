"""Semantic and hybrid retrieval from ChromaDB vector storage.

This module provides retrieval functions for RAG question answering:
- Metadata-aware retrieval (single or multiple documents, optional page filter)
- ChromaDB distance-score similarity threshold filtering
- Exact duplicate chunk removal (preserving best score & richest metadata)
- Relevance ranking using actual retrieval scores
- Optional lightweight hybrid search (semantic + keyword RRF)

Key ideas for beginners:
- Retrieval converts the user's question into an embedding vector.
- ChromaDB finds the stored chunks whose vectors are closest to the question.
- ChromaDB returns **distance** scores (lower = closer semantic match; 0.0 is
  an exact vector match). Distance is NOT a confidence percentage.
- Each session has its own Chroma collection, so documents never leak
  between conversations.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from langchain_chroma import Chroma
from langchain_core.documents import Document

from config import CHROMA_DIR, Settings
from rag.embeddings import EmbeddingConfigurationError, build_embeddings
from rag.vector_store import (
    VectorStoreError,
    collection_name,
    get_vector_store,
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_RRF_K = 60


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


def build_chroma_where(
    document_filter: str | Sequence[str] | None = None,
    page_number: int | None = None,
) -> dict[str, Any] | None:
    """Build a ChromaDB-compatible ``where`` metadata filter.

    Supports filtering by one filename, a list of filenames (``$in``), and/or
    a specific ``page_number``. Empty filters are ignored safely.
    """
    clauses: list[dict[str, Any]] = []

    if isinstance(document_filter, str):
        cleaned = document_filter.strip()
        if cleaned:
            clauses.append({"source": cleaned})
    elif document_filter is not None:
        names = [str(name).strip() for name in document_filter if str(name).strip()]
        if len(names) == 1:
            clauses.append({"source": names[0]})
        elif len(names) > 1:
            clauses.append({"source": {"$in": names}})

    if page_number is not None:
        clauses.append({"page_number": int(page_number)})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _normalize_text(text: str | None) -> str:
    return " ".join((text or "").split())


def _metadata_richness(doc: Document) -> tuple[int, int, int]:
    """Score how complete a chunk's metadata is (higher is better)."""
    meta = doc.metadata or {}
    has_source = 1 if meta.get("source") and meta.get("source") != "unknown" else 0
    has_page = (
        1
        if meta.get("page_number") is not None or meta.get("page") is not None
        else 0
    )
    has_doc_id = 1 if meta.get("document_id") else 0
    return (has_source, has_page, has_doc_id)


def deduplicate_scored_documents(
    scored_docs: list[tuple[Document, float | None]],
) -> list[tuple[Document, float | None]]:
    """Remove exact duplicate passages while keeping the best score & metadata.

    Only exact text matches (after whitespace normalization) are removed so
    genuinely different passages that share common words are preserved.
    """
    best_by_text: dict[str, tuple[int, Document, float | None]] = {}
    order: list[str] = []

    for idx, (doc, score) in enumerate(scored_docs):
        key = _normalize_text(doc.page_content)
        if not key:
            continue
        if key not in best_by_text:
            best_by_text[key] = (idx, doc, score)
            order.append(key)
            continue

        prev_idx, prev_doc, prev_score = best_by_text[key]
        # Prefer lower distance score; if tied or missing, prefer richer metadata.
        replace = False
        if score is not None and prev_score is None:
            replace = True
        elif score is not None and prev_score is not None and score < prev_score:
            replace = True
        elif score == prev_score and _metadata_richness(doc) > _metadata_richness(
            prev_doc
        ):
            replace = True

        if replace:
            best_by_text[key] = (prev_idx, doc, score)

    return [
        (best_by_text[key][1], best_by_text[key][2])
        for key in order
    ]


def rank_scored_documents(
    scored_docs: list[tuple[Document, float | None]],
) -> list[tuple[Document, float | None]]:
    """Order chunks by actual ChromaDB distance score ascending (lower = better)."""
    indexed = list(enumerate(scored_docs))
    indexed.sort(
        key=lambda item: (
            1 if item[1][1] is None else 0,
            item[1][1] if item[1][1] is not None else 0.0,
            item[0],
        )
    )
    return [pair for _, pair in indexed]


def _keyword_score(query: str, text: str) -> float:
    """Compute a lightweight lexical overlap score for optional hybrid search."""
    q_tokens = set(_TOKEN_RE.findall((query or "").lower()))
    if not q_tokens:
        return 0.0
    t_lower = (text or "").lower()
    t_tokens = _TOKEN_RE.findall(t_lower)
    if not t_tokens:
        return 0.0

    t_set = set(t_tokens)
    overlap = len(q_tokens & t_set)
    if overlap == 0:
        return 0.0

    coverage = overlap / len(q_tokens)
    phrase_bonus = 0.5 if (query or "").strip().lower() in t_lower else 0.0
    return coverage + phrase_bonus


def _keyword_candidates(
    store: Any,
    query: str,
    *,
    where: dict[str, Any] | None,
    limit: int,
) -> list[Document]:
    """Fetch stored chunks from ChromaDB and rank them by keyword overlap."""
    if not hasattr(store, "get"):
        return []
    try:
        raw = store.get(where=where, include=["documents", "metadatas"])
    except Exception:  # noqa: BLE001
        return []

    documents = raw.get("documents") or []
    metadatas = raw.get("metadatas") or []
    scored: list[tuple[float, int, Document]] = []
    for idx, text in enumerate(documents):
        if not text:
            continue
        score = _keyword_score(query, text)
        if score <= 0.0:
            continue
        meta = metadatas[idx] if idx < len(metadatas) and metadatas[idx] else {}
        scored.append((score, idx, Document(page_content=text, metadata=dict(meta))))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [doc for _, _, doc in scored[:limit]]


def _fuse_hybrid_results(
    semantic: list[tuple[Document, float | None]],
    keyword_docs: list[Document],
) -> list[tuple[Document, float | None]]:
    """Combine semantic and keyword rankings via Reciprocal Rank Fusion (RRF).

    Preserves actual ChromaDB distance scores for semantic hits; keyword-only
    hits retain ``score=None`` rather than fabricating a distance score.
    """
    rrf_scores: dict[str, float] = {}
    docs_by_key: dict[str, Document] = {}
    dist_by_key: dict[str, float | None] = {}

    for rank, (doc, dist) in enumerate(semantic, start=1):
        key = _normalize_text(doc.page_content)
        if not key:
            continue
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (_RRF_K + rank)
        docs_by_key.setdefault(key, doc)
        if key not in dist_by_key or (
            dist is not None
            and (dist_by_key[key] is None or dist < dist_by_key[key])  # type: ignore[operator]
        ):
            dist_by_key[key] = dist

    for rank, doc in enumerate(keyword_docs, start=1):
        key = _normalize_text(doc.page_content)
        if not key:
            continue
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (_RRF_K + rank)
        docs_by_key.setdefault(key, doc)
        dist_by_key.setdefault(key, None)

    ordered_keys = sorted(rrf_scores, key=lambda k: rrf_scores[k], reverse=True)
    return [(docs_by_key[k], dist_by_key[k]) for k in ordered_keys]


def retrieve_chunks_with_scores(
    session_id: str,
    settings: Settings,
    question: str,
    *,
    k: int | None = None,
    similarity_threshold: float | None = None,
    document_filter: str | Sequence[str] | None = None,
    page_number: int | None = None,
    deduplicate: bool = True,
    hybrid: bool = False,
    vector_store: Any | None = None,
) -> list[tuple[Document, float | None]]:
    """Retrieve ranked chunks along with their ChromaDB distance scores.

    Args:
        session_id: The chat session ID (used to select the Chroma collection).
        settings: Application settings.
        question: The user's question to embed and search for.
        k: Maximum number of chunks to return. Defaults to ``settings.retriever_k``.
        similarity_threshold: Optional maximum ChromaDB distance score (lower =
            stricter match). Chunks with ``score > similarity_threshold`` are
            excluded.
        document_filter: Optional filename or sequence of filenames to restrict
            retrieval.
        page_number: Optional 1-based page number metadata filter.
        deduplicate: Remove exact duplicate chunks while keeping the best score
            and metadata (default True).
        hybrid: Combine semantic retrieval with lightweight keyword matching
            using Reciprocal Rank Fusion (default False).
        vector_store: Optional pre-opened Chroma store.

    Returns:
        List of ``(Document, distance_score)`` tuples sorted by relevance.
        ``distance_score`` is ``None`` only for keyword-only hybrid hits or if
        the underlying store does not return scores.

    Raises:
        RetrieverError: If the vector store cannot be opened or queried.
        NoRelevantDocumentsError: If no chunks match the query or threshold.
    """
    store = vector_store or get_vector_store(session_id, settings)

    top_k = k if k is not None else settings.retriever_k
    if top_k <= 0:
        top_k = 1

    where = build_chroma_where(document_filter, page_number=page_number)
    # Fetch extra candidates when deduplicating or filtering so we can still
    # satisfy top_k unique results when duplicates/outliers are removed.
    fetch_k = min(max(top_k * 2, top_k), 50) if (deduplicate or similarity_threshold is not None) else top_k

    try:
        if hasattr(store, "similarity_search_with_score"):
            raw_scored = store.similarity_search_with_score(
                query=question,
                k=fetch_k,
                filter=where,
            )
            scored_docs: list[tuple[Document, float | None]] = [
                (doc, float(score)) for doc, score in raw_scored
            ]
        else:
            raw_docs = store.similarity_search(
                query=question,
                k=fetch_k,
                filter=where,
            )
            scored_docs = [(doc, None) for doc in raw_docs]

        if similarity_threshold is not None:
            scored_docs = [
                (doc, score)
                for doc, score in scored_docs
                if score is not None and score <= similarity_threshold
            ]

        if deduplicate:
            scored_docs = deduplicate_scored_documents(scored_docs)

        scored_docs = rank_scored_documents(scored_docs)

        if hybrid:
            kw_docs = _keyword_candidates(
                store, question, where=where, limit=fetch_k
            )
            if similarity_threshold is None:
                scored_docs = _fuse_hybrid_results(scored_docs, kw_docs)
            else:
                # When a distance threshold is active, only boost documents that
                # already passed the semantic distance threshold.
                allowed_keys = {_normalize_text(d.page_content) for d, _ in scored_docs}
                filtered_kw = [
                    d for d in kw_docs if _normalize_text(d.page_content) in allowed_keys
                ]
                scored_docs = _fuse_hybrid_results(scored_docs, filtered_kw)

        if not scored_docs:
            if similarity_threshold is not None:
                raise NoRelevantDocumentsError(
                    "No document chunks matched the similarity threshold. "
                    "Try rephrasing your question or increasing the distance threshold."
                )
            raise NoRelevantDocumentsError(
                "No relevant document chunks found. "
                "Try uploading a PDF or rephrasing your question."
            )

        return scored_docs[:top_k]

    except NoRelevantDocumentsError:
        raise
    except EmbeddingConfigurationError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise RetrieverError(
            "Could not retrieve document chunks from ChromaDB."
        ) from exc


def retrieve_chunks(
    session_id: str,
    settings: Settings,
    question: str,
    *,
    k: int | None = None,
    similarity_threshold: float | None = None,
    document_filter: str | Sequence[str] | None = None,
    page_number: int | None = None,
    deduplicate: bool = True,
    hybrid: bool = False,
    vector_store: Any | None = None,
) -> list[Document]:
    """Retrieve the most relevant chunks for a question."""
    scored = retrieve_chunks_with_scores(
        session_id,
        settings,
        question,
        k=k,
        similarity_threshold=similarity_threshold,
        document_filter=document_filter,
        page_number=page_number,
        deduplicate=deduplicate,
        hybrid=hybrid,
        vector_store=vector_store,
    )
    return [doc for doc, _ in scored]


def get_relevant_chunks(
    session_id: str,
    settings: Settings,
    question: str,
    *,
    k: int | None = None,
    similarity_threshold: float | None = None,
    document_filter: str | Sequence[str] | None = None,
    page_number: int | None = None,
    deduplicate: bool = True,
    hybrid: bool = False,
    vector_store: Any | None = None,
) -> dict[str, Any]:
    """Retrieve chunks and return them with scores and metadata for UI display.

    Returns a dict with:
        - ``documents``: list of ``Document`` objects
        - ``scores``: list of ChromaDB distance scores (or ``None``)
        - ``sources``: de-duplicated list of source filenames
        - ``chunk_count``: number of chunks returned
        - ``query``: the original question
    """
    scored = retrieve_chunks_with_scores(
        session_id,
        settings,
        question,
        k=k,
        similarity_threshold=similarity_threshold,
        document_filter=document_filter,
        page_number=page_number,
        deduplicate=deduplicate,
        hybrid=hybrid,
        vector_store=vector_store,
    )
    documents = [doc for doc, _ in scored]
    scores = [score for _, score in scored]

    seen: set[str] = set()
    sources: list[str] = []
    for doc in documents:
        source = str((doc.metadata or {}).get("source", "unknown"))
        if source not in seen:
            seen.add(source)
            sources.append(source)

    return {
        "documents": documents,
        "scores": scores,
        "sources": sources,
        "chunk_count": len(documents),
        "query": question,
    }
