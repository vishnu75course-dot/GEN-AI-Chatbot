"""Tests for structured-output validation and malformed-response handling."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nexus.chains import (
    StructuredAnswer,
    StructuredOutputError,
    format_structured_answer,
    parse_structured_answer,
)

VALID = {
    "answer": "A function groups reusable code.",
    "topic": "Python functions",
    "difficulty": "beginner",
    "examples": ["def add(a, b): return a + b"],
    "key_points": ["reuse code", "accept parameters"],
}


def test_valid_dictionary_is_validated():
    answer = parse_structured_answer(VALID)

    assert isinstance(answer, StructuredAnswer)
    assert answer.answer == VALID["answer"]
    assert answer.topic == "Python functions"
    assert answer.difficulty == "beginner"
    assert answer.examples == VALID["examples"]
    assert answer.key_points == VALID["key_points"]


def test_json_string_and_fenced_json_are_accepted():
    json_text = (
        '{"answer": "An explanation.", "topic": "LCEL", '
        '"difficulty": "Intermediate", "examples": [], "key_points": ["pipe"]}'
    )
    fenced = f"```json\n{json_text}\n```"

    assert parse_structured_answer(json_text).difficulty == "intermediate"
    assert parse_structured_answer(fenced).topic == "LCEL"


def test_include_raw_shape_is_accepted():
    payload = {
        "raw": AIMessage(content="raw model text"),
        "parsed": StructuredAnswer.model_validate(VALID),
        "parsing_error": None,
    }

    assert parse_structured_answer(payload).answer == VALID["answer"]


def test_include_raw_falls_back_to_raw_json_when_parsed_is_none():
    payload = {
        "raw": AIMessage(content='{"answer": "x", "topic": "y", "difficulty": "advanced"}'),
        "parsed": None,
        "parsing_error": None,
    }

    answer = parse_structured_answer(payload)

    assert answer.answer == "x"
    assert answer.difficulty == "advanced"
    assert answer.examples == []


def test_string_lists_are_coerced_to_lists():
    payload = {**VALID, "examples": "one example", "key_points": "one point"}

    answer = parse_structured_answer(payload)

    assert answer.examples == ["one example"]
    assert answer.key_points == ["one point"]


def test_missing_required_field_is_rejected():
    payload = {"topic": "Python", "difficulty": "beginner"}

    with pytest.raises(StructuredOutputError, match="required schema"):
        parse_structured_answer(payload)


def test_invalid_difficulty_is_rejected():
    payload = {**VALID, "difficulty": "expert"}

    with pytest.raises(StructuredOutputError, match="required schema"):
        parse_structured_answer(payload)


def test_malformed_json_is_rejected():
    with pytest.raises(StructuredOutputError, match="malformed JSON"):
        parse_structured_answer('{"answer": "x",')


def test_parsing_error_is_surfaced():
    payload = {
        "raw": AIMessage(content=""),
        "parsed": None,
        "parsing_error": ValueError("bad model output"),
    }

    with pytest.raises(StructuredOutputError, match="bad model output"):
        parse_structured_answer(payload)


def test_non_string_list_items_are_rejected():
    payload = {**VALID, "key_points": [{"text": "nested"}]}

    with pytest.raises(StructuredOutputError, match="required schema"):
        parse_structured_answer(payload)


def test_empty_or_unsupported_payload_is_rejected():
    with pytest.raises(StructuredOutputError):
        parse_structured_answer(None)
    with pytest.raises(StructuredOutputError):
        parse_structured_answer("   ")


def test_format_structured_answer_renders_required_fields():
    answer = parse_structured_answer(VALID)

    markdown = format_structured_answer(answer)

    assert "### Python functions" in markdown
    assert "A function groups reusable code." in markdown
    assert "**Difficulty:** Beginner" in markdown
    assert "**Examples**" in markdown
    assert "**Key points**" in markdown
