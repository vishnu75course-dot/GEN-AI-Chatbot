"""Tests for LCEL wiring, streaming helpers and usage extraction.

These tests use fake Runnables, so they never call Gemini.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.runnables import RunnableLambda

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nexus.chains import (
    build_chat_chain,
    build_structured_answer_chain,
    build_text_chain,
    extract_usage,
    message_text,
    parse_structured_answer,
    stream_chain,
)


class FakeStreamingChain:
    def __init__(self, chunks: list[AIMessageChunk]) -> None:
        self.chunks = chunks
        self.inputs: dict | None = None

    def stream(self, inputs):
        self.inputs = inputs
        yield from self.chunks


def test_stream_chain_yields_text_and_captures_final_message():
    chain = FakeStreamingChain(
        [AIMessageChunk(content="Hel"), AIMessageChunk(content="lo")]
    )

    generator, state = stream_chain(chain, {"question": "hi"})
    output = "".join(generator)

    assert output == "Hello"
    assert message_text(state["final"]) == "Hello"
    assert chain.inputs == {"question": "hi"}


def test_stream_chain_exposes_accumulated_usage_metadata():
    chain = FakeStreamingChain(
        [
            AIMessageChunk(
                content="Hi",
                usage_metadata={
                    "input_tokens": 3,
                    "output_tokens": 2,
                    "total_tokens": 5,
                },
            )
        ]
    )

    generator, state = stream_chain(chain, {"question": "hi"})
    list(generator)

    assert extract_usage(state["final"]) == {
        "input_tokens": 3,
        "output_tokens": 2,
        "total_tokens": 5,
    }


def test_extract_usage_supports_missing_and_partial_metadata():
    partial = SimpleNamespace(
        usage_metadata={"input_tokens": 4, "output_tokens": 6}
    )
    assert extract_usage(partial)["total_tokens"] == 10

    assert extract_usage(None) == {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }


def test_chat_chain_injects_history_and_question():
    captured: dict[str, list] = {}

    def fake_llm(prompt_value):
        captured["messages"] = prompt_value.to_messages()
        return AIMessage(content="answer")

    chain = build_chat_chain(RunnableLambda(fake_llm))
    result = chain.invoke(
        {
            "question": "What is LCEL?",
            "history": [AIMessage(content="Earlier answer")],
        }
    )

    assert result.content == "answer"
    assert captured["messages"][-1].content == "What is LCEL?"
    assert any(
        getattr(message, "content", "") == "Earlier answer"
        for message in captured["messages"]
    )


def test_rag_chain_injects_retrieved_context():
    captured: dict[str, list] = {}

    def fake_llm(prompt_value):
        captured["messages"] = prompt_value.to_messages()
        return AIMessage(content="grounded answer")

    chain = build_chat_chain(RunnableLambda(fake_llm), with_context=True)
    chain.invoke(
        {
            "question": "What colour is the sky?",
            "history": [],
            "context": "The sky is blue.",
        }
    )

    last_message = captured["messages"][-1].content
    assert "The sky is blue." in last_message
    assert "What colour is the sky?" in last_message


def test_message_text_handles_multimodal_content():
    message = SimpleNamespace(
        content=[{"type": "text", "text": "a"}, {"text": "b"}, "c"]
    )

    assert message_text(message) == "abc"


def test_text_chain_returns_plain_string_with_str_output_parser():
    chain = build_text_chain(
        RunnableLambda(lambda prompt_value: AIMessage(content="plain answer"))
    )

    assert chain.invoke({"question": "hi", "history": []}) == "plain answer"


def test_chat_chain_binds_personality_difficulty_and_language():
    captured: dict[str, list] = {}

    def fake_llm(prompt_value):
        captured["messages"] = prompt_value.to_messages()
        return AIMessage(content="answer")

    chain = build_chat_chain(
        RunnableLambda(fake_llm),
        personality="python_tutor",
        difficulty="beginner",
        response_language="tanglish",
    )
    chain.invoke({"question": "Explain Python functions.", "history": []})

    system = captured["messages"][0].content
    assert "Python Programming Tutor" in system
    assert "Beginner" in system
    assert "Tanglish" in system
    assert captured["messages"][-1].content == "Explain Python functions."


class FakeStructuredLLM:
    def __init__(self) -> None:
        self.include_raw = None

    def with_structured_output(self, schema, include_raw=False):
        self.include_raw = include_raw

        def invoke(prompt_value):
            question = prompt_value.to_messages()[-1].content
            return {
                "raw": AIMessage(content="raw structured text"),
                "parsed": {
                    "answer": f"Answer to {question}",
                    "topic": "Supervised learning",
                    "difficulty": "advanced",
                    "examples": ["classification example"],
                    "key_points": ["labels", "generalisation"],
                },
                "parsing_error": None,
            }

        return RunnableLambda(invoke)


def test_structured_answer_chain_returns_validated_payload():
    fake_llm = FakeStructuredLLM()
    chain = build_structured_answer_chain(
        fake_llm,
        personality="ml_tutor",
        difficulty="advanced",
        response_language="english",
    )

    payload = chain.invoke(
        {"question": "Explain supervised learning.", "history": []}
    )
    answer = parse_structured_answer(payload)

    assert fake_llm.include_raw is True
    assert answer.topic == "Supervised learning"
    assert answer.difficulty == "advanced"
    assert answer.examples == ["classification example"]
    assert answer.key_points == ["labels", "generalisation"]
