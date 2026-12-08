"""Chat rendering and message handling (the main conversation area).

Supports both general chat mode and document-based QA mode (RAG).
When RAG mode is active, questions are answered using retrieved document
chunks with source citations.
"""

from __future__ import annotations

import logging

import streamlit as st
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from config import (
    DEFAULT_DIFFICULTY,
    DEFAULT_PERSONALITY,
    DEFAULT_RESPONSE_LANGUAGE,
    Settings,
    normalize_model_id,
)
from nexus.chains import (
    SummaryOutputError,
    build_chat_chain,
    build_summary_chain,
    extract_usage,
    format_summary,
    message_text,
    parse_document_summary,
    stream_chain,
)
from nexus.database import ChatDatabase
from nexus.llm import build_chat_model
from nexus.rag import (
    format_context,
    get_retriever,
    numeric_sources,
    session_has_documents,
)
from nexus.rag_chain import (
    NoContextError,
    RAGChainError,
    format_rag_answer,
    invoke_rag_chain,
)
from nexus.utils import make_title
from rag.retriever import NoRelevantDocumentsError, retrieve_chunks
from ui.components import copy_button, empty_state, source_chips

logger = logging.getLogger(__name__)

_ROLE_TO_MESSAGE: dict[str, type[BaseMessage]] = {
    "user": HumanMessage,
    "assistant": AIMessage,
    "system": SystemMessage,
}

_MAX_SUMMARY_CHARS = 30_000


def _redact_api_key(text: str, settings: Settings) -> str:
    """Keep the configured API key out of UI errors, logs and SQLite."""
    key = settings.google_api_key
    if key:
        return text.replace(key, "[REDACTED]")
    return text


def _to_lc_messages(messages: list[dict]) -> list[BaseMessage]:
    """Convert persisted rows into LangChain message objects for the prompt."""
    converted: list[BaseMessage] = []
    for message in messages:
        message_cls = _ROLE_TO_MESSAGE.get(message["role"])
        if message_cls is not None:
            converted.append(message_cls(content=message["content"]))
    return converted


def _session_model(db: ChatDatabase, settings: Settings, session_id: str) -> str:
    session = db.get_session(session_id) or {}
    stored_model = session.get("model")
    model = normalize_model_id(stored_model, settings.default_model)
    if model != stored_model:
        db.set_session_model(session_id, model)
    return model


def render_transcript(db: ChatDatabase, session_id: str) -> None:
    messages = db.get_messages(session_id)
    if not messages:
        empty_state()
        return

    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                copy_button(message["content"])


def handle_chat_input(
    db: ChatDatabase,
    settings: Settings,
    session_id: str,
    use_rag: bool,
    temperature: float,
    personality: str = DEFAULT_PERSONALITY,
    difficulty: str = DEFAULT_DIFFICULTY,
    response_language: str = DEFAULT_RESPONSE_LANGUAGE,
    top_k: int | None = None,
    document_filter: str | None = None,
    similarity_threshold: float | None = None,
    hybrid: bool = False,
) -> None:
    prompt = st.chat_input("Message Nexus AI...")
    if not prompt:
        return

    prior_messages = db.get_messages(session_id)
    history = _to_lc_messages(prior_messages)
    is_first_user_message = not any(
        message["role"] == "user" for message in prior_messages
    )

    db.add_message(session_id, "user", prompt)
    if is_first_user_message:
        db.rename_session(session_id, make_title(prompt))

    model = _session_model(db, settings, session_id)

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            if use_rag and session_has_documents(session_id, settings):
                _handle_rag_query(
                    db,
                    settings,
                    session_id,
                    prompt,
                    model,
                    temperature,
                    personality,
                    difficulty,
                    response_language,
                    history,
                    top_k=top_k,
                    document_filter=document_filter,
                    similarity_threshold=similarity_threshold,
                    hybrid=hybrid,
                )
            else:
                _handle_general_chat(
                    db,
                    settings,
                    session_id,
                    prompt,
                    model,
                    temperature,
                    personality,
                    difficulty,
                    response_language,
                    history,
                )
        except Exception as exc:  # noqa: BLE001
            detail = _redact_api_key(f"{type(exc).__name__}: {exc}", settings)
            db.log_error(session_id, detail)
            st.error(f"Something went wrong while answering: {detail}")


def _handle_general_chat(
    db: ChatDatabase,
    settings: Settings,
    session_id: str,
    prompt: str,
    model: str,
    temperature: float,
    personality: str,
    difficulty: str,
    response_language: str,
    history: list[BaseMessage],
) -> None:
    """Handle a general (non-RAG) chat message."""
    llm = build_chat_model(
        settings, model=model, temperature=temperature, streaming=True
    )

    chain = build_chat_chain(
        llm,
        with_context=False,
        personality=personality,
        difficulty=difficulty,
        response_language=response_language,
    )
    inputs: dict = {"question": prompt, "history": history}

    generator, state = stream_chain(chain, inputs)
    response = st.write_stream(generator) or ""
    final_message = state.get("final")
    usage = extract_usage(final_message)

    if response.strip():
        db.add_message(session_id, "assistant", response)
    if usage["total_tokens"]:
        db.log_usage(
            session_id,
            model,
            usage["input_tokens"],
            usage["output_tokens"],
            usage["total_tokens"],
        )
    copy_button(response)


def build_retrieval_debug_data(
    result: dict | None,
    *,
    query: str,
    document_filter: str | None,
    top_k: int,
    similarity_threshold: float | None,
    hybrid: bool = False,
    settings: Settings | None = None,
) -> dict:
    """Build sanitized retrieval debugging data for the expandable UI panel."""
    def _clean(text: str) -> str:
        return _redact_api_key(text, settings) if settings is not None else text

    chunks = (result or {}).get("retrieved_chunks", [])
    sanitized_chunks = []
    for chunk in chunks:
        sanitized_chunks.append(
            {
                "source": _clean(str(chunk.get("source") or "unknown")),
                "page": str(chunk.get("page") or "unknown"),
                "score": chunk.get("score"),
                "score_type": chunk.get("score_type", "distance"),
                "excerpt": _clean(str(chunk.get("excerpt") or "")),
            }
        )

    return {
        "query": _clean(query),
        "document_filter": document_filter or "All documents",
        "top_k": top_k,
        "similarity_threshold": (
            f"<= {similarity_threshold:.2f} (distance)"
            if similarity_threshold is not None
            else "Disabled"
        ),
        "search_mode": "Hybrid (Semantic + Keyword)" if hybrid else "Semantic",
        "chunk_count": len(sanitized_chunks),
        "score_explanation": (
            "ChromaDB returns L2 distance scores (lower = closer semantic match; "
            "0.0 = exact match). These are distances, not confidence percentages."
        ),
        "chunks": sanitized_chunks,
    }


def _render_retrieval_debug(debug_data: dict) -> None:
    """Render an expandable retrieval debugging section without cluttering chat."""
    with st.expander("Retrieval Debug", expanded=False):
        st.caption(debug_data["score_explanation"])
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"**Query:** {debug_data['query']}")
            st.markdown(f"**Document filter:** {debug_data['document_filter']}")
            st.markdown(f"**Search mode:** {debug_data['search_mode']}")
        with col2:
            st.markdown(f"**Top-K:** {debug_data['top_k']}")
            st.markdown(
                f"**Similarity threshold:** {debug_data['similarity_threshold']}"
            )
            st.markdown(f"**Retrieved chunks:** {debug_data['chunk_count']}")

        if not debug_data["chunks"]:
            st.caption("No chunks matched the active retrieval settings.")
            return

        st.divider()
        for idx, chunk in enumerate(debug_data["chunks"], start=1):
            score = chunk["score"]
            score_label = (
                f"{score:.4f} (distance)"
                if isinstance(score, (int, float))
                else "N/A (keyword match)"
            )
            st.caption(
                f"[{idx}] {chunk['source']} | Page {chunk['page']} | Score: {score_label}"
            )
            st.text(chunk["excerpt"])
            if idx < len(debug_data["chunks"]):
                st.divider()


def _handle_rag_query(
    db: ChatDatabase,
    settings: Settings,
    session_id: str,
    question: str,
    model: str,
    temperature: float,
    personality: str,
    difficulty: str,
    response_language: str,
    history: list[BaseMessage],
    top_k: int | None = None,
    document_filter: str | None = None,
    similarity_threshold: float | None = None,
    hybrid: bool = False,
) -> None:
    """Handle a RAG (document-based) question-answering message."""
    effective_k = top_k or settings.retriever_k

    # Generate answer using the Stage 7 RAG chain
    with st.spinner("Analyzing your documents..."):
        try:
            result = invoke_rag_chain(
                session_id,
                settings,
                question,
                k=effective_k,
                similarity_threshold=similarity_threshold,
                document_filter=document_filter,
                hybrid=hybrid,
                personality=personality,
                difficulty=difficulty,
                response_language=response_language,
                history=[
                    {
                        "role": (
                            m["role"]
                            if isinstance(m, dict)
                            else "user"
                            if isinstance(m, HumanMessage)
                            else "assistant"
                            if isinstance(m, AIMessage)
                            else "system"
                        ),
                        "content": m["content"] if isinstance(m, dict) else m.content,
                    }
                    for m in history
                ],
            )
        except NoContextError as exc:
            st.warning(str(exc))
            debug_data = build_retrieval_debug_data(
                None,
                query=question,
                document_filter=document_filter,
                top_k=effective_k,
                similarity_threshold=similarity_threshold,
                hybrid=hybrid,
                settings=settings,
            )
            _render_retrieval_debug(debug_data)
            return
        except RAGChainError as exc:
            detail = _redact_api_key(str(exc), settings)
            db.log_error(session_id, f"RAG generation failed: {detail}")
            st.error(f"Could not generate an answer: {detail}")
            return

    debug_data = build_retrieval_debug_data(
        result,
        query=question,
        document_filter=document_filter,
        top_k=effective_k,
        similarity_threshold=similarity_threshold,
        hybrid=hybrid,
        settings=settings,
    )
    _render_retrieval_debug(debug_data)

    answer = result["answer"]
    usage = result.get("usage", {})

    # Format answer with source citations
    markdown = format_rag_answer(
        answer=answer,
        citations=result.get("citations", []),
        sources=result.get("sources", []),
        chunk_count=result.get("chunk_count", 0),
    )

    st.markdown(markdown)
    db.add_message(session_id, "assistant", markdown)

    if usage.get("total_tokens"):
        db.log_usage(
            session_id,
            model,
            usage.get("input_tokens", 0),
            usage.get("output_tokens", 0),
            usage.get("total_tokens", 0),
        )
    copy_button(markdown)


def _build_citations(documents: list[Any]) -> list[dict[str, str]]:
    """Build citation entries from retrieved documents."""
    citations: list[dict[str, str]] = []
    seen: set[str] = set()
    for doc in documents:
        source = str(doc.metadata.get("source", "unknown"))
        page = doc.metadata.get("page_number", doc.metadata.get("page", "unknown"))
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


def run_pending_summary(
    db: ChatDatabase, settings: Settings, session_id: str, temperature: float
) -> None:
    if not st.session_state.pop("pending_summary", False):
        return

    document_text = db.get_documents_text(session_id)
    if not document_text.strip():
        st.warning("No document text available to summarize. Upload a PDF first.")
        return

    truncated = len(document_text) > _MAX_SUMMARY_CHARS
    source_text = document_text[:_MAX_SUMMARY_CHARS]

    prior_messages = db.get_messages(session_id)
    is_first_user_message = not any(
        message["role"] == "user" for message in prior_messages
    )

    user_label = "Summarize the uploaded document(s)."
    db.add_message(session_id, "user", user_label)
    if is_first_user_message:
        db.rename_session(session_id, "Document summary")

    model = _session_model(db, settings, session_id)

    with st.chat_message("user"):
        st.markdown(user_label)

    with st.chat_message("assistant"):
        try:
            llm = build_chat_model(
                settings, model=model, temperature=0.2, streaming=False
            )
            chain = build_summary_chain(llm)
            with st.spinner("Analyzing the document..."):
                result = chain.invoke({"document": source_text})

            parsed = parse_document_summary(result)
            raw = result.get("raw") if isinstance(result, dict) else None

            markdown = format_summary(parsed)
            if truncated:
                markdown += (
                    "\n\n_(Summary based on the first "
                    f"{_MAX_SUMMARY_CHARS:,} characters of the uploaded documents.)_"
                )

            st.markdown(markdown)
            db.add_message(session_id, "assistant", markdown)

            usage = extract_usage(raw)
            if usage["total_tokens"]:
                db.log_usage(
                    session_id,
                    model,
                    usage["input_tokens"],
                    usage["output_tokens"],
                    usage["total_tokens"],
                )
            copy_button(markdown)
        except SummaryOutputError as exc:
            detail = _redact_api_key(str(exc), settings)
            db.log_error(session_id, f"Summary parsing failed: {detail}")
            logger.warning(
                "Summary parsing failed for session %s: %s", session_id, detail
            )
            st.error(f"Could not parse the generated summary: {detail}")
        except Exception as exc:  # noqa: BLE001
            detail = _redact_api_key(f"{type(exc).__name__}: {exc}", settings)
            db.log_error(session_id, f"Summary generation failed: {detail}")
            logger.exception("Summary generation failed for session %s", session_id)
            st.error(f"Could not summarize the document: {detail}")
