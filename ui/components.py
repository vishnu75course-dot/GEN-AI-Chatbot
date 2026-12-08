"""Reusable UI components (header, empty state, clipboard button)."""

from __future__ import annotations

import html

import streamlit as st
import streamlit.components.v1 as components

_COPY_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
<style>
    html, body {
        margin: 0;
        padding: 0;
        background: transparent;
        font-family: -apple-system, "Segoe UI", sans-serif;
    }
    button {
        cursor: pointer;
        border: 1px solid rgba(255, 255, 255, 0.12);
        background: rgba(255, 255, 255, 0.04);
        color: #C9C9D8;
        border-radius: 8px;
        padding: 4px 12px;
        font-size: 12px;
        transition: all 0.15s ease;
    }
    button:hover {
        border-color: #6C5CE7;
        color: #ffffff;
        background: rgba(108, 92, 231, 0.18);
    }
</style>
</head>
<body>
    <button id="nexusCopyBtn" type="button">__LABEL__</button>
    <div id="nexusCopySrc" style="display:none">__TEXT__</div>
    <script>
        const btn = document.getElementById("nexusCopyBtn");
        const src = document.getElementById("nexusCopySrc");
        btn.addEventListener("click", async function () {
            const text = src.textContent;
            try {
                await navigator.clipboard.writeText(text);
            } catch (err) {
                const range = document.createRange();
                range.selectNode(src);
                const selection = window.getSelection();
                selection.removeAllRanges();
                selection.addRange(range);
                document.execCommand("copy");
                selection.removeAllRanges();
            }
            const original = "__LABEL__";
            btn.textContent = "Copied";
            setTimeout(function () { btn.textContent = original; }, 1200);
        });
    </script>
</body>
</html>
"""


def copy_button(text: str, label: str = "Copy") -> None:
    """Render a small clipboard button that copies ``text`` to the clipboard."""
    if not text:
        return
    markup = (
        _COPY_TEMPLATE.replace("__LABEL__", html.escape(label))
        .replace("__TEXT__", html.escape(text))
    )
    components.html(markup, height=38)


def brand_header(subtitle: str = "Intelligent AI chatbot powered by Gemini and LangChain") -> None:
    st.markdown(
        f"""
        <div class="nexus-brand">
            <div class="nexus-logo">N</div>
            <div>
                <div class="nexus-title">Nexus AI</div>
                <div class="nexus-subtitle">{html.escape(subtitle)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def empty_state() -> None:
    """Onboarding card shown when the conversation has no messages yet."""
    st.markdown(
        """
        <div class="nexus-empty">
            <h2>How can I help you today?</h2>
            <p>
                Ask a general question, or upload a PDF from the sidebar and switch
                on document mode to get grounded, cited answers.
            </p>
            <div class="nexus-chips">
                <span class="nexus-chip">Explain LangChain LCEL</span>
                <span class="nexus-chip">Summarize a PDF</span>
                <span class="nexus-chip">Draft a study plan</span>
                <span class="nexus-chip">Debug Python code</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def source_chips(sources: list[str]) -> None:
    if not sources:
        return
    chips = "".join(
        f'<span class="nexus-source">{html.escape(source)}</span>'
        for source in sources
    )
    st.markdown(chips, unsafe_allow_html=True)


def source_citations(citations: list[dict[str, str]]) -> None:
    """Render expandable source citations with filename, page, and excerpt.

    Args:
        citations: List of dicts with keys 'source', 'page', 'excerpt'.
    """
    if not citations:
        return
    with st.expander("Source citations", expanded=False):
        for i, citation in enumerate(citations, start=1):
            source = citation.get("source", "unknown")
            page = citation.get("page", "unknown")
            excerpt = citation.get("excerpt", "")
            st.markdown(
                f"**{i}. {source}** (page {page})\n"
                f"> {excerpt}"
            )
            st.divider()
