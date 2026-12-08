"""Tests for prompt construction and RAG grounding instructions."""

from __future__ import annotations

import sys
from pathlib import Path

from langchain_core.messages import HumanMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nexus.prompts import chat_prompt, summary_prompt


def test_chat_prompt_exposes_history_and_question():
    prompt = chat_prompt()

    assert set(prompt.input_variables) == {"history", "question"}
    assert "Nexus AI" in prompt.format_messages(history=[], question="Hi")[0].content


def test_rag_prompt_exposes_context_and_injects_it():
    prompt = chat_prompt(with_context=True)

    assert set(prompt.input_variables) == {"history", "question", "context"}

    messages = prompt.format_messages(
        history=[], question="What is the policy?", context="Policy text here."
    )

    assert messages[0].type == "system"
    assert "ONLY the retrieved context" in messages[0].content
    assert isinstance(messages[-1], HumanMessage)
    assert "Policy text here." in messages[-1].content
    assert "What is the policy?" in messages[-1].content


def test_summary_prompt_requires_document_variable():
    prompt = summary_prompt()

    assert set(prompt.input_variables) == {"document"}
    messages = prompt.format_messages(document="A short document.")
    assert "A short document." in messages[-1].content


def test_dynamic_prompt_exposes_all_stage3_variables():
    from nexus.prompts import build_prompt_inputs

    prompt = chat_prompt(with_defaults=False)
    required = {
        "personality",
        "difficulty",
        "difficulty_guidance",
        "response_language",
        "response_language_guidance",
        "history",
        "question",
    }

    assert required <= set(prompt.input_variables)

    messages = prompt.format_messages(
        **build_prompt_inputs(
            personality="interview_coach",
            difficulty="advanced",
            response_language="english",
            question="Ask me a Python question.",
            history=[],
        )
    )

    assert messages[0].type == "system"
    assert "Technical Interview Assistant" in messages[0].content
    assert "Advanced" in messages[0].content
    assert messages[-1].type == "human"
    assert messages[-1].content == "Ask me a Python question."


def test_dynamic_rag_prompt_keeps_grounding_rules_and_context():
    from nexus.prompts import build_prompt_inputs

    prompt = chat_prompt(with_context=True, with_defaults=False)
    messages = prompt.format_messages(
        **build_prompt_inputs(
            personality="general",
            difficulty="intermediate",
            response_language="english",
            question="What is the policy?",
            history=[],
            context="Policy text here.",
        )
    )

    assert "ONLY the retrieved context" in messages[0].content
    assert "Policy text here." in messages[-1].content
    assert "What is the policy?" in messages[-1].content
