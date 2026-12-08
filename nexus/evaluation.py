"""Prompt evaluation for the Stage 3 assistant personalities.

The evaluator deliberately checks *structure and behaviour* rather than
matching exact model wording. It can be used offline with a fake Runnables in
tests, or against Gemini through ``scripts/evaluate_prompts.py``.

No expected Gemini answer text is stored in this module.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from langchain_core.runnables import Runnable

from config import (
    DEFAULT_DIFFICULTY,
    DEFAULT_RESPONSE_LANGUAGE,
)
from .chains import (
    StructuredOutputError,
    build_structured_answer_chain,
    build_text_chain,
    parse_structured_answer,
)
from .prompts import PERSONALITIES, normalize_personality

EVALUATION_PROMPTS: tuple[str, ...] = (
    "Explain Python functions.",
    "Explain LangChain LCEL.",
    "Write a Python program to reverse a string.",
    "Explain supervised learning.",
    "Prepare an AI/ML placement interview question.",
)


@dataclass(frozen=True)
class EvaluationResult:
    """One prompt/personality observation, with no expected-text comparison."""

    personality: str
    prompt: str
    ok: bool
    response: str = ""
    error: str = ""
    word_count: int = 0
    has_code_block: bool = False
    has_example_language: bool = False
    topic: str = ""
    difficulty: str = ""
    example_count: int = 0
    key_point_count: int = 0


def evaluate_text_response(
    personality: str,
    prompt: str,
    response: str,
) -> EvaluationResult:
    """Check basic behaviour of a free-text answer."""
    text = (response or "").strip()
    lowered = text.lower()
    return EvaluationResult(
        personality=normalize_personality(personality),
        prompt=prompt,
        ok=bool(text),
        response=text,
        word_count=len(text.split()),
        has_code_block="```" in text,
        has_example_language=any(
            marker in lowered
            for marker in ("example", "for instance", "e.g.", "for example")
        ),
    )


def evaluate_structured_response(
    personality: str,
    prompt: str,
    payload: Any,
) -> EvaluationResult:
    """Validate a structured answer and expose its required fields."""
    try:
        answer = parse_structured_answer(payload)
    except StructuredOutputError as exc:
        return EvaluationResult(
            personality=normalize_personality(personality),
            prompt=prompt,
            ok=False,
            error=str(exc),
        )

    return EvaluationResult(
        personality=normalize_personality(personality),
        prompt=prompt,
        ok=bool(answer.answer.strip()),
        response=answer.answer,
        word_count=len(answer.answer.split()),
        has_code_block="```" in answer.answer,
        has_example_language=bool(answer.examples),
        topic=answer.topic,
        difficulty=answer.difficulty,
        example_count=len(answer.examples),
        key_point_count=len(answer.key_points),
    )


def run_text_evaluation(
    llm: Runnable,
    *,
    personalities: Iterable[str] = tuple(PERSONALITIES),
    prompts: Sequence[str] = EVALUATION_PROMPTS,
    difficulty: str = DEFAULT_DIFFICULTY,
    response_language: str = DEFAULT_RESPONSE_LANGUAGE,
) -> list[EvaluationResult]:
    """Run the prompt set for each personality and evaluate plain answers."""
    results: list[EvaluationResult] = []
    for personality in personalities:
        normalized = normalize_personality(personality)
        chain = build_text_chain(
            llm,
            personality=normalized,
            difficulty=difficulty,
            response_language=response_language,
        )
        for prompt in prompts:
            try:
                response = chain.invoke({"question": prompt, "history": []})
                results.append(
                    evaluate_text_response(normalized, prompt, response)
                )
            except Exception as exc:  # noqa: BLE001
                results.append(
                    EvaluationResult(
                        personality=normalized,
                        prompt=prompt,
                        ok=False,
                        error=str(exc),
                    )
                )
    return results


def run_structured_evaluation(
    llm: Runnable,
    *,
    personalities: Iterable[str] = tuple(PERSONALITIES),
    prompts: Sequence[str] = EVALUATION_PROMPTS,
    difficulty: str = DEFAULT_DIFFICULTY,
    response_language: str = DEFAULT_RESPONSE_LANGUAGE,
) -> list[EvaluationResult]:
    """Run the prompt set and validate the required structured fields."""
    results: list[EvaluationResult] = []
    for personality in personalities:
        normalized = normalize_personality(personality)
        chain = build_structured_answer_chain(
            llm,
            personality=normalized,
            difficulty=difficulty,
            response_language=response_language,
        )
        for prompt in prompts:
            try:
                payload = chain.invoke({"question": prompt, "history": []})
                results.append(
                    evaluate_structured_response(normalized, prompt, payload)
                )
            except Exception as exc:  # noqa: BLE001
                results.append(
                    EvaluationResult(
                        personality=normalized,
                        prompt=prompt,
                        ok=False,
                        error=str(exc),
                    )
                )
    return results


def compare_personalities(
    results: Sequence[EvaluationResult],
) -> dict[str, dict[str, float | int]]:
    """Summarise behaviour differences without comparing answer wording."""
    grouped: dict[str, list[EvaluationResult]] = defaultdict(list)
    for result in results:
        grouped[result.personality].append(result)

    summary: dict[str, dict[str, float | int]] = {}
    for personality, items in grouped.items():
        total = len(items)
        summary[personality] = {
            "responses": total,
            "successful": sum(1 for item in items if item.ok),
            "avg_words": round(
                sum(item.word_count for item in items) / total, 1
            ) if total else 0.0,
            "code_responses": sum(1 for item in items if item.has_code_block),
            "with_examples": sum(
                1 for item in items if item.example_count or item.has_example_language
            ),
            "structured_fields": sum(
                1 for item in items if item.topic and item.difficulty
            ),
        }
    return summary


def format_evaluation_summary(results: Sequence[EvaluationResult]) -> str:
    """Return a small, readable table for terminal output."""
    lines = [
        "personality | ok | words | code | topic | key_points | prompt",
        "---|---|---|---|---|---|---",
    ]
    for result in results:
        lines.append(
            f"{result.personality} | {'yes' if result.ok else 'no'} | "
            f"{result.word_count} | {'yes' if result.has_code_block else 'no'} | "
            f"{result.topic or '-'} | {result.key_point_count} | "
            f"{result.prompt[:48]}"
        )
    return "\n".join(lines)
