"""RAG chain - modular document question-answering pipeline.

This module builds a complete RAG chain:
1. Retrieves relevant chunks from ChromaDB using the question embedding.
2. Formats retrieved chunks as context with source markers.
3. Passes the context + question to Gemini via an LCEL chain.
4. Returns the answer along with source citations (filename, page, excerpt).

Key ideas for beginners:
- RAG = Retrieval-Augmented Generation. The model answers using retrieved
  document chunks rather than relying solely on its training data.
- Each chunk keeps metadata: source filename, page number, document ID,
  chunk ID. This lets us show citations like "VASANTH_V_Resume.pdf, page 1".
- If no chunks are relevant, the chain returns a clear message instead of
  making up an answer.
- Previous AI answers are never treated as verified PDF evidence - only
  retrieved chunks are used as context.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable

from config import Settings
from nexus.chains import extract_usage, message_text
from nexus.llm import build_chat_model
from nexus.prompts import ADVANCED_RAG_SYSTEM_TEMPLATE
from rag.retriever import (
    NoRelevantDocumentsError,
    RetrieverError,
    retrieve_chunks,
    retrieve_chunks_with_scores,
)

logger = logging.getLogger(__name__)

MAX_CONTEXT_CHARS = 12_000


class RAGChainError(ValueError):
    """A friendly error raised when RAG question answering fails."""


class NoContextError(RAGChainError):
    """No relevant document context was found for the question."""


def prepare_context_and_docs(
    documents: list[Document], max_chars: int = MAX_CONTEXT_CHARS
) -> tuple[str, list[Document]]:
    """Format ranked chunks as context within ``max_chars``, returning included docs."""
    blocks: list[str] = []
    included: list[Document] = []
    total = 0
    for index, doc in enumerate(documents, start=1):
        meta = doc.metadata or {}
        source = str(meta.get("source") or "unknown")
        page = meta.get("page_number", meta.get("page", "unknown"))
        content = doc.page_content or ""
        header = f"[{index}] Source: {source} (page {page})\n"
        available = max_chars - total - len(header)
        if available <= 0:
            break
        truncated_content = content[:available]
        block = f"{header}{truncated_content}"
        blocks.append(block)
        included.append(doc)
        total += len(block)
    return "\n\n".join(blocks), included


def _truncate_context(documents: list[Document], max_chars: int = MAX_CONTEXT_CHARS) -> str:
    """Format retrieved chunks as context, truncating if too long."""
    context, _ = prepare_context_and_docs(documents, max_chars=max_chars)
    return context


def _build_citations(documents: list[Document]) -> list[dict[str, str]]:
    """Build citation entries from retrieved documents.

    Each citation includes:
        - source: filename
        - page: page number (or "unknown")
        - excerpt: first 200 characters of the chunk text
    """
    citations: list[dict[str, str]] = []
    seen: set[str] = set()
    for doc in documents:
        meta = doc.metadata or {}
        source = str(meta.get("source") or "unknown")
        page = meta.get("page_number", meta.get("page", "unknown"))
        key = f"{source}:{page}"
        if key in seen:
            continue
        seen.add(key)
        content = doc.page_content or ""
        excerpt = content[:200].replace("\n", " ").strip()
        if len(content) > 200:
            excerpt += "..."
        citations.append(
            {
                "source": source,
                "page": str(page),
                "excerpt": excerpt,
            }
        )
    return citations


def build_rag_chain(
    llm: Any,
    *,
    personality: str | None = None,
    difficulty: str | None = None,
    response_language: str | None = None,
) -> Runnable:
    """Build a RAG chain that answers questions using retrieved document context.

    The chain uses the advanced RAG system prompt which instructs Gemini to:
    - Answer using ONLY the retrieved context.
    - Say "I could not find that in the uploaded documents" if the answer is
      not present.
    - Never use outside knowledge to fill gaps.
    - Quote or reference the relevant document when it helps.

    Args:
        llm: The Gemini chat model (or any LangChain Runnable).
        personality: Optional assistant personality.
        difficulty: Optional difficulty level.
        response_language: Optional response language.

    Returns:
        A Runnable that accepts ``{"question": str, "history": list, "context": str}``
        and returns an AIMessage.
    """
    from nexus.prompts import (
        ChatPromptTemplate,
        HumanMessagePromptTemplate,
        MessagesPlaceholder,
        SystemMessagePromptTemplate,
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessagePromptTemplate.from_template(ADVANCED_RAG_SYSTEM_TEMPLATE),
            MessagesPlaceholder("history"),
            HumanMessagePromptTemplate.from_template(
                "Retrieved context:\n{context}\n\nQuestion: {question}"
            ),
        ]
    ).partial(
        **{
            "personality": "",
            "difficulty": "",
            "difficulty_guidance": "",
            "response_language": "",
            "response_language_guidance": "",
        }
    )
    return prompt | llm


def invoke_rag_chain(
    session_id: str,
    settings: Settings,
    question: str,
    *,
    k: int | None = None,
    similarity_threshold: float | None = None,
    document_filter: Any | None = None,
    page_number: int | None = None,
    deduplicate: bool = True,
    hybrid: bool = False,
    max_context_chars: int = MAX_CONTEXT_CHARS,
    personality: str | None = None,
    difficulty: str | None = None,
    response_language: str | None = None,
    history: list[Any] | None = None,
    vector_store: Any | None = None,
    llm: Any | None = None,
) -> dict[str, Any]:
    """Run the full RAG pipeline: retrieve -> build context -> generate answer.

    Args:
        session_id: The chat session ID (used for Chroma collection scoping).
        settings: Application settings.
        question: The user's question.
        k: Maximum number of chunks to retrieve.
        similarity_threshold: Optional minimum similarity score filter.
        document_filter: Optional filename to restrict retrieval to one doc.
        personality: Optional assistant personality.
        difficulty: Optional difficulty level.
        response_language: Optional response language.
        history: Optional conversation history as list of dicts with
            ``role`` and ``content`` keys.
        vector_store: Optional pre-opened Chroma store.

    Returns:
        A dict with:
            - ``answer``: The generated answer text.
            - ``sources``: De-duplicated list of source filenames.
            - ``citations``: List of citation dicts (source, page, excerpt).
            - ``chunk_count``: Number of chunks retrieved.
            - ``context``: The formatted context string sent to the LLM.
            - ``query``: The original question.
            - ``usage``: Token usage dict (input, output, total).

    Raises:
        NoContextError: When no relevant chunks are found.
        RAGChainError: When retrieval or generation fails.
    """
    from nexus.database import ChatDatabase

    # Step 1: Retrieve relevant chunks with distance scores
    effective_k = k if k is not None else settings.retriever_k
    try:
        scored_documents = retrieve_chunks_with_scores(
            session_id,
            settings,
            question,
            k=effective_k,
            similarity_threshold=similarity_threshold,
            document_filter=document_filter,
            page_number=page_number,
            deduplicate=deduplicate,
            hybrid=hybrid,
            vector_store=vector_store,
        )
    except NoRelevantDocumentsError as exc:
        raise NoContextError(
            "I could not find that in the uploaded documents. "
            "Please try rephrasing your question or upload more documents."
        ) from exc

    documents: list[Document] = [doc for doc, _ in scored_documents]

    # Step 2: Build context string (respecting size limit) and aligned citations
    context, included_docs = prepare_context_and_docs(
        documents, max_chars=max_context_chars
    )
    if not included_docs:
        included_docs = documents

    # Step 3: Build citations and debug metadata for included chunks
    citations = _build_citations(included_docs)
    sources: list[str] = []
    seen_sources: set[str] = set()
    for doc in included_docs:
        src = str((doc.metadata or {}).get("source") or "unknown")
        if src not in seen_sources:
            seen_sources.add(src)
            sources.append(src)

    included_set = {id(d) for d in included_docs}
    retrieved_chunks: list[dict[str, Any]] = []
    for doc, score in scored_documents:
        if id(doc) not in included_set:
            continue
        meta = doc.metadata or {}
        content = doc.page_content or ""
        excerpt = content[:300].replace("\n", " ").strip()
        if len(content) > 300:
            excerpt += "..."
        retrieved_chunks.append(
            {
                "source": str(meta.get("source") or "unknown"),
                "page": str(meta.get("page_number", meta.get("page", "unknown"))),
                "document_id": str(meta.get("document_id") or ""),
                "score": score,
                "score_type": "distance",
                "excerpt": excerpt,
                "content": content,
            }
        )

    # Step 4: Build LLM and chain
    if llm is None:
        model = settings.default_model
        llm = build_chat_model(
            settings,
            model=model,
            temperature=0.3,
            streaming=False,
        )
    chain = build_rag_chain(
        llm,
        personality=personality,
        difficulty=difficulty,
        response_language=response_language,
    )

    # Step 5: Prepare history
    lc_history: list[Any] = []
    if history:
        from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

        role_to_cls: dict[str, type[BaseMessage]] = {
            "user": HumanMessage,
            "assistant": AIMessage,
            "system": SystemMessage,
        }
        for msg in history:
            if isinstance(msg, BaseMessage):
                lc_history.append(msg)
            elif isinstance(msg, dict):
                msg_cls = role_to_cls.get(msg.get("role", ""))
                if msg_cls is not None:
                    lc_history.append(msg_cls(content=msg.get("content", "")))

    # Step 6: Invoke chain
    inputs: dict[str, Any] = {
        "question": question,
        "history": lc_history,
        "context": context,
    }

    try:
        result = chain.invoke(inputs)
    except Exception as exc:  # noqa: BLE001
        logger.exception("RAG chain invocation failed")
        raise RAGChainError(
            f"Could not generate an answer: {type(exc).__name__}: {exc}"
        ) from exc

    answer_text = message_text(result)

    # Step 7: Extract usage if available
    usage = extract_usage(result)

    return {
        "answer": answer_text,
        "sources": sources,
        "citations": citations,
        "chunk_count": len(included_docs),
        "context": context,
        "query": question,
        "usage": usage,
        "retrieved_chunks": retrieved_chunks,
        "debug_info": {
            "query": question,
            "document_filter": document_filter,
            "top_k": effective_k,
            "similarity_threshold": similarity_threshold,
            "deduplicate": deduplicate,
            "hybrid": hybrid,
            "chunk_count": len(included_docs),
            "score_type": "distance",
        },
    }


def format_rag_answer(
    answer: str,
    citations: list[dict[str, str]],
    sources: list[str],
    chunk_count: int,
) -> str:
    """Format a RAG answer with source citations as Markdown.

    Args:
        answer: The generated answer text.
        citations: List of citation dicts (source, page, excerpt).
        sources: De-duplicated list of source filenames.
        chunk_count: Number of chunks retrieved.

    Returns:
        Markdown-formatted answer with expandable source citations.
    """
    lines: list[str] = []
    lines.append(answer)
    lines.append("")

    if citations:
        lines.append("---")
        lines.append("")
        lines.append("**Sources:**")
        for citation in citations:
            source = citation["source"]
            page = citation["page"]
            excerpt = citation["excerpt"]
            lines.append(
                f"- **{source}** (page {page}): {excerpt}"
            )
        lines.append("")
        lines.append(
            f"*Retrieved {chunk_count} chunk(s) from "
            f"{len(sources)} document(s).***"
        )

    return "\n".join(lines).strip()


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
