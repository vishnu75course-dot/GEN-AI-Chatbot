"""Sidebar: conversation management, model selection, documents and diagnostics.

The sidebar is intentionally the single place where the user mutates state.
It returns the values the main chat area needs, so the main area stays focused
on reading the transcript and sending messages.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from config import (
    DEFAULT_DIFFICULTY,
    DEFAULT_PERSONALITY,
    DEFAULT_RESPONSE_LANGUAGE,
    Settings,
    model_options,
    normalize_model_id,
)
from nexus.database import ChatDatabase
from nexus.prompts import (
    DIFFICULTY_LEVELS,
    PERSONALITIES,
    RESPONSE_LANGUAGES,
    normalize_difficulty,
    normalize_personality,
    normalize_response_language,
    system_prompt_for,
)
from nexus.rag import (
    DuplicateDocumentError,
    delete_document_index,
    delete_indexed_document,
    delete_session_index,
    get_index_stats,
    ingest_pdf,
)
from nexus.utils import human_bytes, pretty_time


def _flash() -> None:
    flash = st.session_state.pop("nexus_flash", None)
    if flash:
        level, message = flash
        getattr(st, level)(message)


def _ensure_active_session(db: ChatDatabase, settings: Settings) -> str:
    sessions = db.list_sessions()
    active = st.session_state.get("active_session_id")
    known_ids = {session["id"] for session in sessions}

    if not sessions:
        active = db.create_session("New chat", settings.default_model)
        st.session_state.active_session_id = active
        return active

    if active not in known_ids:
        active = sessions[0]["id"]
        st.session_state.active_session_id = active
    return active


def _new_chat(db: ChatDatabase, settings: Settings) -> None:
    st.session_state.active_session_id = db.create_session(
        "New chat", settings.default_model
    )


def _render_conversation_manager(
    db: ChatDatabase, settings: Settings, active: str
) -> None:
    sessions = db.list_sessions()
    st.markdown("#### Conversations")

    with st.container(height=230, border=False):
        for session in sessions:
            is_active = session["id"] == active
            prefix = "> " if is_active else ""
            if st.button(
                f"{prefix}{session['title']}",
                key=f"sess_{session['id']}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                st.session_state.active_session_id = session["id"]
                st.rerun()

    session = db.get_session(active) or {}
    current_title = session.get("title", "")

    with st.form(f"rename_form_{active}"):
        new_title = st.text_input(
            "Rename conversation", value=current_title, key=f"rename_{active}"
        )
        if st.form_submit_button("Save title", use_container_width=True):
            if new_title.strip():
                db.rename_session(active, new_title)
                st.session_state.nexus_flash = ("success", "Conversation renamed.")
                st.rerun()

    with st.popover("Delete conversation", use_container_width=True):
        st.write(
            "This permanently deletes this conversation's messages, documents "
            "and vector index."
        )
        confirmed = st.checkbox("I understand", key=f"confirm_delete_{active}")
        if st.button(
            "Delete permanently",
            type="primary",
            disabled=not confirmed,
            use_container_width=True,
        ):
            delete_session_index(active, settings)
            db.delete_session(active)
            st.session_state.pop("active_session_id", None)
            st.session_state.nexus_flash = ("success", "Conversation deleted.")
            st.rerun()


def _render_model_selector(db: ChatDatabase, settings: Settings, active: str) -> str:
    st.markdown("#### Model")
    session = db.get_session(active) or {}
    stored_model = session.get("model") or settings.default_model
    current = normalize_model_id(stored_model, settings.default_model)
    if current != stored_model:
        db.set_session_model(active, current)

    options = model_options(settings, current)
    labels = list(options.keys())
    values = list(options.values())
    index = values.index(current) if current in values else 0

    choice = st.selectbox(
        "Gemini model", labels, index=index, key=f"model_select_{active}"
    )
    chosen = options[choice]
    if chosen != current:
        db.set_session_model(active, chosen)
    return chosen


def _render_assistant_settings(db: ChatDatabase, active: str) -> dict[str, str]:
    """Render personality, difficulty and language controls for one session."""
    st.markdown("#### Assistant")
    preferences = db.get_session_preferences(active)
    current_personality = normalize_personality(preferences["personality"])
    current_difficulty = normalize_difficulty(preferences["difficulty"])
    current_language = normalize_response_language(
        preferences["response_language"]
    )

    personality_keys = list(PERSONALITIES)
    personality_labels = [
        PERSONALITIES[key].label for key in personality_keys
    ]
    selected_personality_label = st.selectbox(
        "Assistant personality",
        personality_labels,
        index=personality_keys.index(current_personality),
        key=f"personality_{active}",
        help="Each personality has different role instructions, style and behaviour.",
    )
    selected_personality = personality_keys[
        personality_labels.index(selected_personality_label)
    ]

    difficulty_keys = list(DIFFICULTY_LEVELS)
    difficulty_labels = list(DIFFICULTY_LEVELS.values())
    selected_difficulty_label = st.selectbox(
        "Difficulty level",
        difficulty_labels,
        index=difficulty_keys.index(current_difficulty),
        key=f"difficulty_{active}",
        help="Controls depth, vocabulary and how much prior knowledge is assumed.",
    )
    selected_difficulty = difficulty_keys[
        difficulty_labels.index(selected_difficulty_label)
    ]

    language_keys = list(RESPONSE_LANGUAGES)
    language_labels = list(RESPONSE_LANGUAGES.values())
    selected_language_label = st.selectbox(
        "Response language",
        language_labels,
        index=language_keys.index(current_language),
        key=f"language_{active}",
        help="Choose simple English or Tamil-English (Tanglish) explanations.",
    )
    selected_language = language_keys[
        language_labels.index(selected_language_label)
    ]

    selection = (
        selected_personality,
        selected_difficulty,
        selected_language,
    )
    previous = (current_personality, current_difficulty, current_language)
    if selection != previous:
        db.set_session_preferences(
            active,
            personality=selected_personality,
            difficulty=selected_difficulty,
            response_language=selected_language,
        )

    if st.button(
        "Reset to default assistant",
        key=f"reset_assistant_{active}",
        use_container_width=True,
    ):
        for key in (
            f"personality_{active}",
            f"difficulty_{active}",
            f"language_{active}",
        ):
            st.session_state.pop(key, None)
        db.set_session_preferences(
            active,
            personality=DEFAULT_PERSONALITY,
            difficulty=DEFAULT_DIFFICULTY,
            response_language=DEFAULT_RESPONSE_LANGUAGE,
        )
        st.session_state.nexus_flash = (
            "success",
            "Assistant reset to the default settings.",
        )
        st.rerun()

    with st.expander("View active assistant instructions"):
        st.caption(
            f"{PERSONALITIES[selected_personality].label} | "
            f"{DIFFICULTY_LEVELS[selected_difficulty]} | "
            f"{RESPONSE_LANGUAGES[selected_language]}"
        )
        st.code(
            system_prompt_for(
                selected_personality,
                selected_difficulty,
                selected_language,
            ),
            language="text",
        )

    return {
        "personality": selected_personality,
        "difficulty": selected_difficulty,
        "response_language": selected_language,
    }


def _render_documents(
    db: ChatDatabase, settings: Settings, active: str
) -> tuple[bool, bool, dict[str, Any]]:
    st.markdown("#### Documents (RAG)")
    uploaded = st.file_uploader(
        "Upload a PDF", type=["pdf"], key=f"upload_{active}"
    )
    st.caption(
        "Adding a PDF generates embeddings for its chunks and stores them in "
        "the local ChromaDB vector database."
    )
    if uploaded is not None:
        st.caption(f"{uploaded.name} - {human_bytes(uploaded.size)}")
        if st.button("Add to knowledge base", use_container_width=True):
            if uploaded.size > settings.max_upload_bytes:
                st.error(
                    f"File is too large. The limit is {settings.max_upload_mb} MB."
                )
            else:
                try:
                    with st.status(
                        "Generating embeddings and storing chunks...",
                        expanded=True,
                    ) as status:
                        st.write("Validating and extracting PDF text...")
                        result = ingest_pdf(
                            uploaded.getvalue(), uploaded.name, active, settings
                        )
                        st.write(
                            f"Stored {result['chunks']} chunks from "
                            f"{result['pages']} pages in ChromaDB."
                        )
                        status.update(
                            label="PDF indexed successfully.",
                            state="complete",
                            expanded=False,
                        )
                    db.add_document(
                        active,
                        result["filename"],
                        result["pages"],
                        result["chunks"],
                        result["content"],
                    )
                    st.session_state.nexus_flash = (
                        "success",
                        f"Added {result['filename']} "
                        f"({result['pages']} pages, {result['chunks']} chunks).",
                    )
                    st.rerun()
                except DuplicateDocumentError as exc:
                    db.log_error(active, str(exc))
                    st.warning(str(exc))
                except Exception as exc:  # noqa: BLE001
                    db.log_error(active, str(exc))
                    st.error(f"Could not process the PDF: {exc}")

    documents = db.list_documents(active)
    has_documents = bool(documents)

    if documents:
        for document in documents:
            content = (document.get("content") or "").strip()
            status = "Extracted" if content else "No extractable text"
            st.markdown(f"**{document['filename']}**")
            st.caption(
                f"Pages: {document['pages']} | "
                f"Chunks: {document['chunks']} | "
                f"Extraction: {status}"
            )
            with st.expander(f"Preview {document['filename']}", expanded=False):
                if content:
                    st.text(content[:1500])
                    if len(content) > 1500:
                        st.caption("Preview truncated for display.")
                else:
                    st.caption("No extracted text to preview.")
                if st.button(
                    "Remove this document",
                    key=f"remove_document_{document['id']}",
                    use_container_width=True,
                ):
                    removed = db.delete_document(active, int(document["id"]))
                    if removed:
                        remaining = db.list_documents(active)
                        if not any(
                            item["filename"] == removed for item in remaining
                        ):
                            delete_document_index(active, removed, settings)
                        st.session_state.nexus_flash = (
                            "success",
                            f"Removed {removed}.",
                        )
                    st.rerun()
        if st.button("Clear documents", use_container_width=True):
            delete_session_index(active, settings)
            db.delete_documents(active)
            st.session_state.nexus_flash = (
                "success",
                "Documents cleared.",
            )
            st.rerun()
    else:
        st.caption("No documents in this chat yet.")

    st.divider()
    st.markdown("#### Retrieval settings")

    top_k = st.slider(
        "Top-K chunks to retrieve",
        min_value=1,
        max_value=20,
        value=settings.retriever_k,
        key=f"top_k_{active}",
        help="Number of most relevant chunks to retrieve per question.",
    )

    doc_filter_options = ["All documents"] + [
        d["filename"] for d in documents
    ]
    doc_filter = st.selectbox(
        "Filter by document",
        doc_filter_options,
        key=f"doc_filter_{active}",
        help="Limit retrieval to a specific document, or search across all.",
    )
    document_filter = None if doc_filter == "All documents" else doc_filter

    similarity_threshold = st.slider(
        "Similarity threshold",
        min_value=0.0,
        max_value=2.0,
        value=1.5,
        step=0.1,
        key=f"similarity_threshold_{active}",
        help="Maximum ChromaDB distance score. Lower = stricter match. "
        "Set to 2.0 to disable filtering.",
    )
    similarity_threshold_value = None if similarity_threshold >= 2.0 else similarity_threshold

    hybrid_search = st.toggle(
        "Hybrid search (semantic + keyword)",
        value=False,
        key=f"hybrid_{active}",
        disabled=not has_documents,
        help="Combine vector similarity with keyword matching for exact terms, IDs, or names.",
    )

    rag_key = f"rag_{active}"
    if rag_key not in st.session_state:
        st.session_state[rag_key] = has_documents

    use_rag = st.toggle(
        "Use documents for answers",
        key=rag_key,
        disabled=not has_documents,
        help="When enabled, answers are grounded in the uploaded PDFs (RAG).",
    )

    can_summarize = has_documents
    if can_summarize and st.button("Summarize document(s)", use_container_width=True):
        st.session_state["pending_summary"] = True
        st.rerun()

    retrieval_config = {
        "top_k": top_k,
        "document_filter": document_filter,
        "similarity_threshold": similarity_threshold_value,
        "hybrid": bool(hybrid_search and has_documents),
        "use_rag": use_rag,
    }

    return bool(use_rag and has_documents), has_documents, retrieval_config


def _render_vector_database(
    db: ChatDatabase, settings: Settings, active: str
) -> None:
    """Show ChromaDB contents and allow deleting one indexed document."""
    st.markdown("#### Vector database")
    st.caption(f"Embedding model: {settings.embedding_model}")
    st.caption("New PDFs are embedded from the Documents section above.")

    try:
        stats = get_index_stats(active, settings)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read the vector database: {exc}")
        return

    if not stats["chunks"]:
        st.session_state.pop(f"indexed_document_{active}", None)
        st.caption(
            "No embedded chunks yet. Add a PDF above to generate embeddings."
        )
        return

    st.metric("Stored chunks", stats["chunks"])
    st.caption("Indexed documents:")
    for document in stats["documents"]:
        st.caption(
            f"{document['filename']} - {document['chunks']} chunks / "
            f"{document['pages']} pages"
        )

    names = [document["filename"] for document in stats["documents"]]
    if not names:
        st.caption("No indexed document metadata was found.")
        return
    select_key = f"indexed_document_{active}"
    if st.session_state.get(select_key) not in names:
        st.session_state.pop(select_key, None)
    selected = st.selectbox(
        "Select indexed document",
        names,
        key=select_key,
    )
    if st.button(
        "Delete selected indexed document",
        use_container_width=True,
    ):
        try:
            delete_indexed_document(active, selected, settings)
            for document in db.list_documents(active):
                if document["filename"] == selected:
                    db.delete_document(active, int(document["id"]))
            st.session_state.pop(f"indexed_document_{active}", None)
            st.session_state.nexus_flash = (
                "success",
                f"Deleted indexed vectors for {selected}.",
            )
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            db.log_error(active, str(exc))
            st.error(f"Could not delete the indexed document: {exc}")


def _render_usage(db: ChatDatabase, active: str, model: str) -> None:
    with st.expander("Usage"):
        session_usage = db.usage_totals(active)
        all_usage = db.usage_totals()
        st.caption("This conversation")
        st.write(
            f"Input {session_usage['input_tokens']} | "
            f"Output {session_usage['output_tokens']} | "
            f"Total {session_usage['total_tokens']} tokens"
        )
        st.caption("All conversations")
        st.write(f"Total {all_usage['total_tokens']} tokens")
        st.caption(f"Active model: {model}")


def _render_errors(db: ChatDatabase) -> None:
    with st.expander("Errors"):
        errors = db.list_errors(5)
        if not errors:
            st.caption("No errors logged.")
            return
        for error in errors:
            st.caption(
                f"{pretty_time(error['created_at'])} - {error['message'][:160]}"
            )
        if st.button("Clear error log", use_container_width=True):
            db.clear_errors()
            st.rerun()


def _render_about() -> None:
    with st.expander("About"):
        st.caption(
            "Nexus AI is a final-year AI and Data Science project built with "
            "Streamlit, LangChain (LCEL), Google Gemini, ChromaDB and SQLite. "
            "Documents stay local; only prompts and text are sent to Gemini."
        )


def render_sidebar(db: ChatDatabase, settings: Settings) -> dict[str, Any]:
    """Render the sidebar and return state needed by the main chat area."""
    with st.sidebar:
        _flash()
        if st.button("+ New chat", use_container_width=True, type="primary"):
            _new_chat(db, settings)
            st.rerun()

        active = _ensure_active_session(db, settings)
        _render_conversation_manager(db, settings, active)

        st.divider()
        model = _render_model_selector(db, settings, active)

        st.divider()
        assistant = _render_assistant_settings(db, active)

        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=float(settings.temperature),
            step=0.05,
            help="Lower is more focused and factual; higher is more creative.",
        )

        st.divider()
        use_rag, has_documents, retrieval_config = _render_documents(
            db, settings, active
        )

        st.divider()
        _render_vector_database(db, settings, active)

        st.divider()
        if st.button("Clear conversation", use_container_width=True):
            db.clear_messages(active)
            st.session_state.nexus_flash = ("success", "Conversation cleared.")
            st.rerun()

        st.divider()
        _render_usage(db, active, model)
        _render_errors(db)
        _render_about()

    return {
        "session_id": active,
        "use_rag": use_rag,
        "has_documents": has_documents,
        "temperature": temperature,
        "model": model,
        "retrieval_config": retrieval_config,
        **assistant,
    }
