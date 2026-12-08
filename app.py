"""Nexus AI - Streamlit entry point.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from config import ensure_directories, get_settings
from nexus.database import ChatDatabase
from ui.chat import handle_chat_input, render_transcript, run_pending_summary
from ui.components import brand_header
from ui.sidebar import render_sidebar
from ui.styles import CUSTOM_CSS

st.set_page_config(
    page_title="Nexus AI",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(f"<style>{CUSTOM_CSS}</style>", unsafe_allow_html=True)

settings = get_settings()
ensure_directories()

brand_header()

if not settings.has_api_key:
    st.warning("Nexus AI needs a Google Gemini API key to run.")
    st.markdown(
        """
        1. Create a free key at **Google AI Studio** (aistudio.google.com/app/apikey).
        2. Copy `.env.example` to `.env` in the project root.
        3. Set `GOOGLE_API_KEY=your_key_here`.
        4. Reload this page.
        """
    )
    st.code("GOOGLE_API_KEY=your_key_here", language="bash")
    st.caption(
        "Locally, your key is read from `.env` (excluded from git). "
        "On Streamlit Community Cloud, add `GOOGLE_API_KEY` in App Settings -> Secrets."
    )
    if st.button("Reload after saving .env"):
        st.rerun()
    st.stop()

database = ChatDatabase()

ui_state = render_sidebar(database, settings)
session_id = ui_state["session_id"]

render_transcript(database, session_id)
run_pending_summary(
    database, settings, session_id, ui_state["temperature"]
)
handle_chat_input(
    database,
    settings,
    session_id,
    ui_state["use_rag"],
    ui_state["temperature"],
    personality=ui_state["personality"],
    difficulty=ui_state["difficulty"],
    response_language=ui_state["response_language"],
    top_k=ui_state.get("retrieval_config", {}).get("top_k", settings.retriever_k),
    document_filter=ui_state.get("retrieval_config", {}).get("document_filter"),
    similarity_threshold=ui_state.get("retrieval_config", {}).get(
        "similarity_threshold"
    ),
    hybrid=ui_state.get("retrieval_config", {}).get("hybrid", False),
)
