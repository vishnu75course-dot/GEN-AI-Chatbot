"""Offline tests for the prompt evaluation module.

Fake Runnables stand in for Gemini, so no API key or network access is needed.
The tests check structure and behaviour, never exact generated wording.
"""

from __future__ import annotations

import sys
from pathlib import Path

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nexus.evaluation import (
    EVALUATION_PROMPTS,
    compare_personalities,
    evaluate_structured_response,
    evaluate_text_response,
    format_evaluation_summary,
    run_structured_evaluation,
    run_text_evaluation,
)


def _fake_text_llm(prompt_value):
    question = prompt_value.to_messages()[-1].content
    return AIMessage(
        content=(
            f"Explanation for: {question}\n\n"
            "For example, this is a small demonstration.\n\n"
            "```python\nprint('demo')\n```\n\n"
            "Key points:\n- structure\n- clarity"
        )
    )


class FakeStructuredLLM:
    def __init__(self) -> None:
        self.schema = None
        self.include_raw = None

    def with_structured_output(self, schema, include_raw=False):
        self.schema = schema
        self.include_raw = include_raw

        def invoke(prompt_value):
            question = prompt_value.to_messages()[-1].content
            return {
                "raw": AIMessage(content="structured response"),
                "parsed": {
                    "answer": f"Structured explanation for: {question}",
                    "topic": "Prompt evaluation",
                    "difficulty": "intermediate",
                    "examples": ["one example"],
                    "key_points": ["one point", "another point"],
                },
                "parsing_error": None,
            }

        return RunnableLambda(invoke)


def test_text_evaluation_runs_prompts_for_multiple_personalities():
    results = run_text_evaluation(
        RunnableLambda(_fake_text_llm),
        personalities=["general", "python_tutor"],
        prompts=EVALUATION_PROMPTS[:2],
    )

    assert len(results) == 4
    assert {result.personality for result in results} == {
        "general",
        "python_tutor",
    }
    assert all(result.ok for result in results)
    assert all(result.word_count > 0 for result in results)
    assert all(result.has_code_block for result in results)
    assert all(result.has_example_language for result in results)


def test_compare_personalities_reports_structure_not_exact_text():
    results = run_text_evaluation(
        RunnableLambda(_fake_text_llm),
        personalities=["general", "interview_coach"],
        prompts=EVALUATION_PROMPTS[:1],
    )

    summary = compare_personalities(results)

    assert summary["general"]["responses"] == 1
    assert summary["general"]["successful"] == 1
    assert summary["interview_coach"]["code_responses"] == 1
    assert summary["general"]["avg_words"] > 0


def test_structured_evaluation_validates_required_fields():
    fake_llm = FakeStructuredLLM()

    results = run_structured_evaluation(
        fake_llm,
        personalities=["interview_coach"],
        prompts=EVALUATION_PROMPTS[:1],
    )

    assert fake_llm.include_raw is True
    assert fake_llm.schema is not None
    assert len(results) == 1
    result = results[0]
    assert result.ok is True
    assert result.topic == "Prompt evaluation"
    assert result.difficulty == "intermediate"
    assert result.example_count == 1
    assert result.key_point_count == 2


def test_structured_evaluation_reports_malformed_payload():
    result = evaluate_structured_response(
        "general",
        "Explain functions.",
        {"answer": "missing topic", "difficulty": "beginner"},
    )

    assert result.ok is False
    assert "required schema" in result.error


def test_text_evaluation_captures_model_errors():
    def explode(prompt_value):
        raise RuntimeError("fake model failure")

    results = run_text_evaluation(
        RunnableLambda(explode),
        personalities=["general"],
        prompts=EVALUATION_PROMPTS[:1],
    )

    assert len(results) == 1
    assert results[0].ok is False
    assert "fake model failure" in results[0].error


def test_text_response_metrics_are_generic():
    result = evaluate_text_response(
        "python_tutor",
        "Explain Python functions.",
        "Example: use `def`. Key points: reuse and parameters.",
    )

    assert result.ok is True
    assert result.has_example_language is True
    assert result.has_code_block is False


def test_format_evaluation_summary_lists_all_results():
    results = run_text_evaluation(
        RunnableLambda(_fake_text_llm),
        personalities=["general"],
        prompts=EVALUATION_PROMPTS[:1],
    )

    summary = format_evaluation_summary(results)

    assert "personality | ok | words" in summary
    assert "general | yes" in summary


def test_evaluation_prompt_set_covers_five_required_cases():
    assert len(EVALUATION_PROMPTS) == 5
    joined = " ".join(EVALUATION_PROMPTS).lower()
    assert "python functions" in joined
    assert "lcel" in joined
    assert "reverse a string" in joined
    assert "supervised learning" in joined
    assert "placement interview" in joined
