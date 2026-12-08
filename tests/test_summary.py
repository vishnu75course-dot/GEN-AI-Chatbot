"""Tests for structured document-summary parsing and prompt wiring."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import rag.document_loader as document_loader
from nexus.chains import (
    DocumentSummary,
    SummaryOutputError,
    build_summary_chain,
    format_summary,
    parse_document_summary,
)
from rag.document_loader import load_pdf


def test_document_summary_coerces_sentence_list_and_text_lists():
    summary = DocumentSummary.model_validate(
        {
            "title": ["Resume", "summary"],
            "summary": ["Sentence one.", "Sentence two."],
            "key_points": "One point",
            "suggested_questions": None,
        }
    )

    assert summary.title == "Resume summary"
    assert summary.summary == "Sentence one. Sentence two."
    assert summary.key_points == ["One point"]
    assert summary.suggested_questions == []


def test_summary_chain_receives_extracted_pdf_text(
    monkeypatch, tmp_path, text_pdf_bytes
):
    monkeypatch.setattr(document_loader, "UPLOAD_DIR", tmp_path)
    loaded = load_pdf(
        text_pdf_bytes(["First page about Vasanth.", "Second page about projects."]),
        "vasanth.pdf",
        max_bytes=10_000_000,
    )
    captured: dict[str, list] = {}

    class FakeSummaryLLM:
        def with_structured_output(self, schema, include_raw=False):
            assert schema is DocumentSummary
            assert include_raw is True

            def invoke(prompt_value):
                captured["messages"] = prompt_value.to_messages()
                return {
                    "raw": AIMessage(
                        content="",
                        usage_metadata={
                            "input_tokens": 3,
                            "output_tokens": 2,
                            "total_tokens": 5,
                        },
                    ),
                    "parsed": {
                        "title": "Test document",
                        "summary": "A faithful summary.",
                        "key_points": ["A key point"],
                        "suggested_questions": ["What comes next?"],
                    },
                    "parsing_error": None,
                }

            return RunnableLambda(invoke)

    result = build_summary_chain(FakeSummaryLLM()).invoke(
        {"document": loaded.text}
    )
    summary = parse_document_summary(result)
    markdown = format_summary(summary)

    assert "First page about Vasanth." in captured["messages"][-1].content
    assert "Second page about projects." in captured["messages"][-1].content
    assert "one string containing 5 to 8 sentences" in captured["messages"][0].content
    assert "### Test document" in markdown
    assert "A faithful summary." in markdown
    assert "**Key points**" in markdown
    assert "**Suggested questions**" in markdown


def test_summary_recovers_from_raw_tool_call_when_parsed_is_none():
    raw = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "DocumentSummary",
                "args": {
                    "title": "Recovered summary",
                    "summary": ["Sentence one.", "Sentence two."],
                    "key_points": ["Point A"],
                    "suggested_questions": ["Question A?"],
                },
                "type": "tool_call",
                "id": "call-1",
            }
        ],
        response_metadata={"finish_reason": "STOP"},
    )
    payload = {
        "raw": raw,
        "parsed": None,
        "parsing_error": ValueError("summary must be a string"),
    }

    summary = parse_document_summary(payload)

    assert summary.title == "Recovered summary"
    assert summary.summary == "Sentence one. Sentence two."
    assert summary.key_points == ["Point A"]


def test_invalid_structured_model_response_has_diagnostic_error():
    raw = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "DocumentSummary",
                "args": {"title": "Missing summary"},
                "type": "tool_call",
                "id": "call-2",
            }
        ],
    )
    payload = {"raw": raw, "parsed": None, "parsing_error": None}

    with pytest.raises(SummaryOutputError, match="summary.*Field required"):
        parse_document_summary(payload)


def test_malformed_json_summary_is_reported():
    with pytest.raises(SummaryOutputError, match="malformed JSON"):
        parse_document_summary('{"title": "Incomplete"')


def test_empty_summary_text_is_rejected():
    with pytest.raises(SummaryOutputError, match="must not be empty"):
        parse_document_summary({"title": "Title", "summary": []})


def test_summary_chain_propagates_model_failure():
    class FailingLLM:
        def with_structured_output(self, schema, include_raw=False):
            def fail(_prompt_value):
                raise RuntimeError("quota exceeded")

            return RunnableLambda(fail)

    with pytest.raises(RuntimeError, match="quota exceeded"):
        build_summary_chain(FailingLLM()).invoke({"document": "Text"})
