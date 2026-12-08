"""Run the Stage 3 prompt evaluation against Gemini.

Examples:
    python scripts/evaluate_prompts.py
    python scripts/evaluate_prompts.py --structured
    python scripts/evaluate_prompts.py --personality python_tutor --difficulty beginner
    python scripts/evaluate_prompts.py --personality all --language tanglish

The script checks response structure and behaviour only. It never compares
answers with hardcoded model text.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import (  # noqa: E402
    DEFAULT_DIFFICULTY,
    DEFAULT_RESPONSE_LANGUAGE,
    get_settings,
)
from nexus.evaluation import (  # noqa: E402
    EVALUATION_PROMPTS,
    compare_personalities,
    format_evaluation_summary,
    run_structured_evaluation,
    run_text_evaluation,
)
from nexus.llm import build_chat_model  # noqa: E402
from nexus.prompts import (  # noqa: E402
    DIFFICULTY_LEVELS,
    PERSONALITIES,
    RESPONSE_LANGUAGES,
    normalize_difficulty,
    normalize_personality,
    normalize_response_language,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--personality",
        choices=["all", *PERSONALITIES.keys()],
        default="all",
        help="Evaluate one personality or all five.",
    )
    parser.add_argument(
        "--difficulty",
        choices=list(DIFFICULTY_LEVELS),
        default=DEFAULT_DIFFICULTY,
    )
    parser.add_argument(
        "--language",
        choices=list(RESPONSE_LANGUAGES),
        default=DEFAULT_RESPONSE_LANGUAGE,
    )
    parser.add_argument(
        "--structured",
        action="store_true",
        help="Validate the StructuredAnswer schema instead of plain text.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = get_settings()
    if not settings.has_api_key:
        print("GOOGLE_API_KEY is not set; add it to .env to run live evaluation.")
        return 1

    personalities = (
        list(PERSONALITIES)
        if args.personality == "all"
        else [normalize_personality(args.personality)]
    )
    difficulty = normalize_difficulty(args.difficulty)
    response_language = normalize_response_language(args.language)

    llm = build_chat_model(settings, streaming=False)
    evaluator = run_structured_evaluation if args.structured else run_text_evaluation
    results = evaluator(
        llm,
        personalities=personalities,
        prompts=EVALUATION_PROMPTS,
        difficulty=difficulty,
        response_language=response_language,
    )

    print(
        f"Evaluated {len(results)} responses "
        f"({len(personalities)} personality/personalities x "
        f"{len(EVALUATION_PROMPTS)} prompts)."
    )
    print(format_evaluation_summary(results))
    print("\nPersonality comparison:")
    for personality, summary in compare_personalities(results).items():
        print(
            f"- {PERSONALITIES[personality].label}: "
            f"{summary['successful']}/{summary['responses']} ok, "
            f"avg words {summary['avg_words']}, "
            f"code responses {summary['code_responses']}, "
            f"structured fields {summary['structured_fields']}"
        )

    failures = [result for result in results if not result.ok]
    if failures:
        print("\nFailures:")
        for result in failures:
            print(f"- {result.personality} | {result.prompt}: {result.error}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
