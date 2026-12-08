"""Tests for the five configurable Stage 3 assistant personalities."""

from __future__ import annotations

import sys
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (
    DEFAULT_DIFFICULTY,
    DEFAULT_PERSONALITY,
    DEFAULT_RESPONSE_LANGUAGE,
)
from nexus.prompts import (
    PERSONALITIES,
    build_prompt_inputs,
    chat_prompt,
    normalize_difficulty,
    normalize_personality,
    normalize_response_language,
    system_prompt_for,
)

EXPECTED_KEYS = {
    "general",
    "python_tutor",
    "ml_tutor",
    "career_advisor",
    "interview_coach",
}


def test_all_five_personalities_are_configured():
    assert set(PERSONALITIES) == EXPECTED_KEYS
    assert len({personality.label for personality in PERSONALITIES.values()}) == 5

    for personality in PERSONALITIES.values():
        prompt = personality.system_prompt()
        assert personality.role in prompt
        assert "Instructions:" in prompt
        assert "Response style:" in prompt
        assert "Behaviour:" in prompt


def test_personalities_have_distinct_roles_and_behaviour():
    prompts = {
        key: personality.system_prompt()
        for key, personality in PERSONALITIES.items()
    }

    assert len(set(prompts.values())) == 5
    assert "Nexus AI" in prompts["general"]
    assert "Python" in prompts["python_tutor"]
    assert "Machine Learning" in prompts["ml_tutor"]
    assert "Placement" in prompts["career_advisor"]
    assert "Interview" in prompts["interview_coach"]
    assert "supervised" in prompts["ml_tutor"].lower()
    assert "resume" in prompts["career_advisor"].lower()
    assert "follow-up" in prompts["interview_coach"].lower()


def test_normalisers_accept_labels_and_fall_back_safely():
    assert normalize_personality("Python Programming Tutor") == "python_tutor"
    assert normalize_personality("unknown-role") == DEFAULT_PERSONALITY
    assert normalize_difficulty("Advanced") == "advanced"
    assert normalize_difficulty(None) == DEFAULT_DIFFICULTY
    assert normalize_response_language("Simple English") == "english"
    assert normalize_response_language("Tanglish") == "tanglish"
    assert normalize_response_language(None) == DEFAULT_RESPONSE_LANGUAGE


def test_prompt_inputs_include_every_required_dynamic_variable():
    history = [HumanMessage(content="Earlier message")]

    inputs = build_prompt_inputs(
        personality="ml_tutor",
        difficulty="advanced",
        response_language="tanglish",
        question="What is supervised learning?",
        history=history,
    )

    assert set(inputs) == {
        "personality",
        "difficulty",
        "difficulty_guidance",
        "response_language",
        "response_language_guidance",
        "question",
        "history",
    }
    assert inputs["history"] is history
    assert "supervised" in inputs["personality"].lower()
    assert inputs["difficulty"] == "Advanced"
    assert inputs["response_language"] == "Tanglish"


def test_dynamic_prompt_renders_system_history_and_human_messages():
    prompt = chat_prompt(with_defaults=False)
    inputs = build_prompt_inputs(
        personality="python_tutor",
        difficulty="beginner",
        response_language="tanglish",
        question="Explain Python functions.",
        history=[HumanMessage(content="We discussed variables.")],
    )

    messages = prompt.format_messages(**inputs)

    assert isinstance(messages[0], SystemMessage)
    assert "Python Programming Tutor" in messages[0].content
    assert "Beginner" in messages[0].content
    assert "Tanglish" in messages[0].content
    assert messages[1].content == "We discussed variables."
    assert isinstance(messages[-1], HumanMessage)
    assert messages[-1].content == "Explain Python functions."


def test_system_prompt_for_combines_personality_difficulty_and_language():
    text = system_prompt_for("career_advisor", "beginner", "tanglish")

    assert "Career and Placement Advisor" in text
    assert "Beginner" in text
    assert "Tanglish" in text
