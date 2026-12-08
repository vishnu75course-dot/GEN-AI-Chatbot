"""Configurable Google Gemini embedding models.

Embeddings turn text into numeric vectors so ChromaDB can store and compare
meaning. This module is the single place where the embedding integration is
created; no API key is ever logged or hardcoded.
"""

from __future__ import annotations

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from config import DEFAULT_EMBEDDING_MODEL, Settings


class EmbeddingConfigurationError(ValueError):
    """The embedding model cannot be created with the current configuration."""


def build_embeddings(settings: Settings) -> GoogleGenerativeAIEmbeddings:
    """Create a Gemini embedding client from environment-backed settings.

    ``GEMINI_EMBEDDING_MODEL`` controls the model. The default is a dedicated
    embedding model, not a chat model, because chat and embedding model ids are
    not interchangeable.
    """
    if not settings.has_api_key:
        raise EmbeddingConfigurationError(
            "GOOGLE_API_KEY is required to generate embeddings. Add it to .env."
        )

    model = (settings.embedding_model or "").strip()
    if not model:
        model = DEFAULT_EMBEDDING_MODEL
    if not model:
        raise EmbeddingConfigurationError(
            "No embedding model is configured. Set GEMINI_EMBEDDING_MODEL."
        )

    return GoogleGenerativeAIEmbeddings(
        model=model,
        google_api_key=settings.google_api_key,
    )
