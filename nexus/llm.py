"""Gemini chat-model factory.

We wrap model construction in a single function so every part of the app uses
the same defaults. This is the seam where you would later swap Gemini for
OpenAI, Anthropic or a local Ollama model.
"""

from __future__ import annotations

from langchain_google_genai import ChatGoogleGenerativeAI

from config import Settings


def build_chat_model(
    settings: Settings,
    *,
    model: str | None = None,
    temperature: float | None = None,
    streaming: bool = True,
) -> ChatGoogleGenerativeAI:
    """Create a Gemini chat model.

    Args:
        settings: resolved application settings (holds the API key).
        model: override the model id (defaults to the session/env model).
        temperature: override sampling temperature.
        streaming: enable token streaming for the UI.
    """
    if not settings.has_api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Add it to your .env file and restart."
        )

    return ChatGoogleGenerativeAI(
        model=model or settings.default_model,
        google_api_key=settings.google_api_key,
        temperature=settings.temperature if temperature is None else temperature,
        max_output_tokens=settings.max_output_tokens,
        streaming=streaming,
    )
