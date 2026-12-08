"""Tests for pure helpers and chain utilities (no API calls)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nexus.chains import DocumentSummary, format_summary, message_text
from nexus.utils import human_bytes, make_title


def test_make_title_collapses_whitespace():
    assert make_title("  hello   world  ") == "hello world"


def test_make_title_truncates():
    title = make_title("a" * 80, max_len=20)
    assert len(title) <= 20
    assert title.endswith("...")


def test_make_title_empty():
    assert make_title("   ") == "New chat"


def test_human_bytes():
    assert human_bytes(512) == "512 B"
    assert human_bytes(1024) == "1.0 KB"
    assert human_bytes(1024 * 1024) == "1.0 MB"


def test_message_text_handles_strings_and_parts():
    assert message_text("plain") == "plain"
    assert message_text(SimpleNamespace(content="attr")) == "attr"
    assert message_text([{"type": "text", "text": "a"}, "b"]) == "ab"


def test_format_summary_includes_sections():
    summary = DocumentSummary(
        title="Test Doc",
        summary="A short summary.",
        key_points=["one", "two"],
        suggested_questions=["why?"],
    )
    rendered = format_summary(summary)
    assert "### Test Doc" in rendered
    assert "- one" in rendered
    assert "- why?" in rendered
