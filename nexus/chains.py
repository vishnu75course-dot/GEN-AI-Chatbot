"""LangChain Expression Language (LCEL) chains and helpers.

LCEL 101
--------
LCEL composes ``Runnable`` objects with the pipe operator ``|``::

    prompt | llm | parser

The result is itself a ``Runnable`` that supports ``invoke``, ``stream``,
``batch`` and ``ainvoke`` for free. This project uses the two-stage form
``prompt | llm`` so we can read Gemini's ``usage_metadata`` from the raw
messages while streaming tokens to the UI.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Iterator, Literal, MutableMapping

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field, ValidationError, field_validator

from config import (
    DEFAULT_DIFFICULTY,
    DEFAULT_PERSONALITY,
    DEFAULT_RESPONSE_LANGUAGE,
)
from .prompts import chat_prompt, summary_prompt, system_prompt_variables

logger = logging.getLogger(__name__)


def message_text(message: Any) -> str:
    """Extract plain text from a message, str, or multimodal content list."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                elif "text" in item:
                    parts.append(str(item["text"]))
        return "".join(parts)
    return str(content or "")


def _advanced_prompt(
    *,
    with_context: bool,
    personality: str | None,
    difficulty: str | None,
    response_language: str | None,
):
    """Return a prompt with the selected assistant settings already bound."""
    prompt = chat_prompt(with_context=with_context, with_defaults=False)
    return prompt.partial(
        **system_prompt_variables(personality, difficulty, response_language)
    )


def build_chat_chain(
    llm: Runnable,
    *,
    with_context: bool = False,
    personality: str | None = DEFAULT_PERSONALITY,
    difficulty: str | None = DEFAULT_DIFFICULTY,
    response_language: str | None = DEFAULT_RESPONSE_LANGUAGE,
) -> Runnable:
    """Compose the advanced prompt and model into a streaming-capable chain."""
    prompt = _advanced_prompt(
        with_context=with_context,
        personality=personality,
        difficulty=difficulty,
        response_language=response_language,
    )
    return prompt | llm


def build_text_chain(
    llm: Runnable,
    *,
    with_context: bool = False,
    personality: str | None = DEFAULT_PERSONALITY,
    difficulty: str | None = DEFAULT_DIFFICULTY,
    response_language: str | None = DEFAULT_RESPONSE_LANGUAGE,
) -> Runnable:
    """Build a non-streaming text chain using ``StrOutputParser``.

    The chat UI keeps ``prompt | llm`` so it can read Gemini usage metadata while
    streaming. This parser-backed chain is used for prompt evaluation and other
    places that only need a plain string.
    """
    prompt = _advanced_prompt(
        with_context=with_context,
        personality=personality,
        difficulty=difficulty,
        response_language=response_language,
    )
    return prompt | llm | StrOutputParser()


def stream_chain(
    chain: Runnable, inputs: dict[str, Any]
) -> tuple[Iterator[str], MutableMapping[str, Any]]:
    """Stream a chain while capturing the aggregated final message.

    Returns ``(generator, state)``. The generator yields text chunks suitable
    for ``st.write_stream``; after it is exhausted, ``state["final"]`` holds the
    accumulated ``AIMessageChunk`` (which carries ``usage_metadata``).
    """
    state: MutableMapping[str, Any] = {"final": None}

    def generator() -> Iterator[str]:
        final: Any = None
        for chunk in chain.stream(inputs):
            final = chunk if final is None else final + chunk
            text = message_text(chunk)
            if text:
                yield text
        state["final"] = final

    return generator(), state


def extract_usage(final_message: Any) -> dict[str, int]:
    """Normalise Gemini usage metadata into integer token counts."""
    usage = getattr(final_message, "usage_metadata", None) or {}
    if isinstance(usage, dict):
        input_tokens = int(usage.get("input_tokens", 0) or 0)
        output_tokens = int(usage.get("output_tokens", 0) or 0)
        total_tokens = int(usage.get("total_tokens", 0) or 0)
        if not total_tokens:
            total_tokens = input_tokens + output_tokens
    else:
        input_tokens = output_tokens = total_tokens = 0
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


# ---------------------------------------------------------------- structured
class StructuredOutputError(ValueError):
    """Raised when a model response cannot be validated as a structured answer."""


class StructuredAnswer(BaseModel):
    """Validated shape for an advanced, structured tutoring answer."""

    answer: str = Field(description="The main answer or explanation")
    topic: str = Field(description="The topic of the question")
    difficulty: Literal["beginner", "intermediate", "advanced"] = Field(
        description="The difficulty level used for the answer"
    )
    examples: list[str] = Field(
        default_factory=list, description="Concrete examples that support the answer"
    )
    key_points: list[str] = Field(
        default_factory=list, description="The most important takeaways"
    )

    @field_validator("answer", "topic", mode="before")
    @classmethod
    def _require_text(cls, value: Any) -> str:
        text = str(value or "").strip()
        if not text:
            raise ValueError("must not be empty")
        return text

    @field_validator("difficulty", mode="before")
    @classmethod
    def _normalise_difficulty(cls, value: Any) -> str:
        candidate = str(value or "").strip().lower()
        if candidate in {"beginner", "intermediate", "advanced"}:
            return candidate
        raise ValueError("difficulty must be beginner, intermediate or advanced")

    @field_validator("examples", "key_points", mode="before")
    @classmethod
    def _normalise_text_list(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            text = value.strip()
            return [text] if text else []
        if isinstance(value, (list, tuple)):
            items: list[str] = []
            for item in value:
                if not isinstance(item, str):
                    raise ValueError("list items must be strings")
                text = item.strip()
                if text:
                    items.append(text)
            return items
        raise ValueError("must be a string or a list of strings")


def _decode_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if not cleaned:
        raise StructuredOutputError("The model returned an empty structured response.")
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise StructuredOutputError(
            f"The model returned malformed JSON: {exc.msg}."
        ) from exc
    if not isinstance(data, dict):
        raise StructuredOutputError("Structured output must be a JSON object.")
    return data


def parse_structured_answer(payload: Any) -> StructuredAnswer:
    """Validate a structured answer, including LangChain's ``include_raw`` dict.

    ``with_structured_output(..., include_raw=True)`` returns a dictionary such
    as ``{"raw": AIMessage, "parsed": StructuredAnswer | None,
    "parsing_error": Exception | None}``. This function accepts that shape, a
    JSON string, a plain dictionary, or an already-validated model.
    """
    if isinstance(payload, StructuredAnswer):
        return payload
    if hasattr(payload, "content") and not isinstance(payload, (dict, str)):
        return parse_structured_answer(message_text(payload))
    if isinstance(payload, BaseModel):
        return parse_structured_answer(payload.model_dump())
    if isinstance(payload, str):
        return parse_structured_answer(_decode_json_object(payload))
    if isinstance(payload, dict):
        if payload.get("parsing_error"):
            raise StructuredOutputError(
                "Structured output could not be parsed: "
                f"{payload['parsing_error']}"
            )
        if "parsed" in payload:
            if payload.get("parsed") is not None:
                return parse_structured_answer(payload["parsed"])
            if "raw" in payload:
                return parse_structured_answer(payload["raw"])
        if "raw" in payload and not {"answer", "topic"} & payload.keys():
            return parse_structured_answer(payload["raw"])
        try:
            return StructuredAnswer.model_validate(payload)
        except ValidationError as exc:
            raise StructuredOutputError(
                "Structured output did not match the required schema: "
                f"{exc.errors()}"
            ) from exc
    raise StructuredOutputError(
        "Structured output must be a JSON object, JSON string or LangChain message."
    )


def build_structured_answer_chain(
    llm: Runnable,
    *,
    personality: str | None = DEFAULT_PERSONALITY,
    difficulty: str | None = DEFAULT_DIFFICULTY,
    response_language: str | None = DEFAULT_RESPONSE_LANGUAGE,
) -> Runnable:
    """Build a chain that returns validated ``StructuredAnswer`` data."""
    prompt = _advanced_prompt(
        with_context=False,
        personality=personality,
        difficulty=difficulty,
        response_language=response_language,
    )
    structured_llm = llm.with_structured_output(StructuredAnswer, include_raw=True)
    return prompt | structured_llm


def format_structured_answer(answer: StructuredAnswer) -> str:
    """Render a validated structured answer as Markdown."""
    lines = [
        f"### {answer.topic}",
        "",
        answer.answer,
        "",
        f"**Difficulty:** {answer.difficulty.title()}",
    ]
    if answer.examples:
        lines.extend(["", "**Examples**"])
        lines.extend(f"- {example}" for example in answer.examples)
    if answer.key_points:
        lines.extend(["", "**Key points**"])
        lines.extend(f"- {point}" for point in answer.key_points)
    return "\n".join(lines).strip()


class DocumentSummary(BaseModel):
    """Typed schema used to demonstrate Gemini structured output."""

    title: str = Field(description="A short descriptive title for the document")
    summary: str = Field(description="A clear summary of 5 to 8 sentences")
    key_points: list[str] = Field(
        default_factory=list, description="The most important takeaways"
    )
    suggested_questions: list[str] = Field(
        default_factory=list,
        description="Useful follow-up questions a reader might ask",
    )

    @field_validator("title", "summary", mode="before")
    @classmethod
    def _coerce_text(cls, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, (list, tuple)):
            parts: list[str] = []
            for item in value:
                if isinstance(item, str):
                    text = item.strip()
                elif isinstance(item, dict):
                    text = ""
                    for key in ("text", "value", "summary", "title"):
                        if key in item:
                            text = cls._coerce_text(item[key])
                            break
                else:
                    text = str(item).strip()
                if text:
                    parts.append(text)
            return " ".join(parts)
        if isinstance(value, dict):
            for key in ("text", "value", "summary", "title"):
                if key in value:
                    return cls._coerce_text(value[key])
            return ""
        return str(value).strip()

    @field_validator("title", "summary")
    @classmethod
    def _require_text(cls, value: str) -> str:
        if not value:
            raise ValueError("must not be empty")
        return value

    @field_validator("key_points", "suggested_questions", mode="before")
    @classmethod
    def _coerce_text_list(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            text = value.strip()
            return [text] if text else []
        if isinstance(value, (list, tuple)):
            items: list[str] = []
            for item in value:
                if isinstance(item, dict):
                    text = ""
                    for key in ("text", "point", "question", "value"):
                        if key in item:
                            text = cls._coerce_text(item[key])
                            break
                else:
                    text = str(item).strip()
                if text:
                    items.append(text)
            return items
        text = str(value).strip()
        return [text] if text else []


class SummaryOutputError(ValueError):
    """Raised when a structured document summary cannot be validated."""


def _validation_detail(exc: ValidationError) -> str:
    """Describe schema failures without logging the model's full input."""
    parts: list[str] = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error.get("loc", ()))
        message = str(error.get("msg", "invalid value"))
        parts.append(f"{location or 'value'}: {message}")
    return "; ".join(parts)


def _exception_detail(exc: Any) -> str:
    if exc is None:
        return "No parsing error was supplied."
    if isinstance(exc, ValidationError):
        return _validation_detail(exc)
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    return f"{type(exc).__name__}: {text[:300]}"


def _finish_reason(raw: Any) -> str:
    metadata = getattr(raw, "response_metadata", None) or {}
    if isinstance(metadata, dict):
        return str(metadata.get("finish_reason") or "")
    return ""


def _validate_document_summary(payload: Any) -> DocumentSummary:
    if isinstance(payload, DocumentSummary):
        return payload
    if isinstance(payload, BaseModel):
        payload = payload.model_dump()
    if not isinstance(payload, dict):
        raise SummaryOutputError(
            "The structured summary must be a JSON object with title and summary."
        )
    try:
        return DocumentSummary.model_validate(payload)
    except ValidationError as exc:
        raise SummaryOutputError(
            "Structured summary did not match the required schema: "
            f"{_validation_detail(exc)}"
        ) from exc


def _summary_from_raw(raw: Any) -> DocumentSummary:
    """Recover structured fields from a message or raw model payload."""
    if raw is None:
        raise SummaryOutputError("The model returned no structured summary.")
    if isinstance(raw, DocumentSummary):
        return raw
    if isinstance(raw, str):
        try:
            return _validate_document_summary(_decode_json_object(raw))
        except StructuredOutputError as exc:
            raise SummaryOutputError(str(exc)) from exc
    if isinstance(raw, dict):
        if {"parsed", "raw", "parsing_error"} & raw.keys():
            return parse_document_summary(raw)
        if isinstance(raw.get("args"), dict):
            return _validate_document_summary(raw["args"])
        return _validate_document_summary(raw)

    last_error = "The model response did not contain JSON summary fields."
    for call in getattr(raw, "tool_calls", None) or []:
        args = call.get("args") if isinstance(call, dict) else getattr(call, "args", None)
        if isinstance(args, str):
            try:
                args = _decode_json_object(args)
            except StructuredOutputError as exc:
                last_error = str(exc)
                args = None
        if isinstance(args, dict):
            try:
                return _validate_document_summary(args)
            except SummaryOutputError as exc:
                last_error = str(exc)

    additional = getattr(raw, "additional_kwargs", None) or {}
    function_call = (
        additional.get("function_call") if isinstance(additional, dict) else None
    )
    if isinstance(function_call, dict) and function_call.get("arguments"):
        try:
            args = _decode_json_object(str(function_call["arguments"]))
            return _validate_document_summary(args)
        except (StructuredOutputError, SummaryOutputError) as exc:
            last_error = str(exc)

    content = getattr(raw, "content", None)
    if isinstance(content, str) and content.strip():
        try:
            return _validate_document_summary(_decode_json_object(content))
        except (StructuredOutputError, SummaryOutputError) as exc:
            last_error = str(exc)

    if isinstance(raw, BaseModel):
        return _validate_document_summary(raw.model_dump())

    raise SummaryOutputError(
        "The model did not return a usable structured summary. "
        f"{last_error}"
    )


def parse_document_summary(payload: Any) -> DocumentSummary:
    """Validate a summary result and recover from raw tool-call arguments.

    Gemini may return the ``summary`` field as a list of sentences even when the
    schema asks for one string. ``DocumentSummary`` coerces that shape. If
    LangChain reports a parsing error, this function also checks the raw
    tool-call arguments so a valid response is not discarded.
    """
    if isinstance(payload, DocumentSummary):
        return payload
    if isinstance(payload, str):
        try:
            return _validate_document_summary(_decode_json_object(payload))
        except StructuredOutputError as exc:
            raise SummaryOutputError(str(exc)) from exc
    if isinstance(payload, dict):
        if {"parsed", "raw", "parsing_error"} & payload.keys():
            parsed = payload.get("parsed")
            parsed_error: SummaryOutputError | None = None
            if parsed is not None:
                try:
                    return _validate_document_summary(parsed)
                except SummaryOutputError as exc:
                    parsed_error = exc

            raw = payload.get("raw")
            parsing_error = payload.get("parsing_error")
            try:
                recovered = _summary_from_raw(raw)
            except SummaryOutputError as exc:
                detail = (
                    _exception_detail(parsing_error)
                    if parsing_error is not None
                    else str(parsed_error or exc)
                )
                finish_reason = _finish_reason(raw)
                if finish_reason:
                    detail += f" Finish reason: {finish_reason}."
                logger.warning(
                    "Structured document summary parsing failed: %s", detail
                )
                raise SummaryOutputError(
                    "The model returned a structured summary that could not be "
                    f"parsed. {detail}"
                ) from exc

            if parsed_error is not None or parsing_error is not None:
                logger.warning(
                    "Recovered structured summary from raw model output after "
                    "validation failed: %s",
                    _exception_detail(parsing_error or parsed_error),
                )
            return recovered
        return _validate_document_summary(payload)

    if isinstance(payload, BaseModel):
        return _validate_document_summary(payload.model_dump())

    return _summary_from_raw(payload)


def build_summary_chain(llm: Runnable) -> Runnable:
    """Prompt that returns ``{"raw", "parsed", "parsing_error"}``.

    ``include_raw=True`` keeps the underlying ``AIMessage`` so we can still read
    ``usage_metadata`` while receiving a validated ``DocumentSummary``.
    """
    structured_llm = llm.with_structured_output(DocumentSummary, include_raw=True)
    return summary_prompt() | structured_llm


def format_summary(summary: DocumentSummary) -> str:
    """Render a ``DocumentSummary`` as Markdown for the chat transcript."""
    lines = [f"### {summary.title}", "", summary.summary, ""]
    if summary.key_points:
        lines.append("**Key points**")
        lines.extend(f"- {point}" for point in summary.key_points)
        lines.append("")
    if summary.suggested_questions:
        lines.append("**Suggested questions**")
        lines.extend(f"- {question}" for question in summary.suggested_questions)
    return "\n".join(lines).strip()
