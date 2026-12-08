"""Tests for configurable Gemini embedding creation (no API calls)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import rag.embeddings as embeddings_module
from config import DEFAULT_EMBEDDING_MODEL, Settings
from rag.embeddings import EmbeddingConfigurationError, build_embeddings


def test_build_embeddings_requires_google_api_key():
    with pytest.raises(EmbeddingConfigurationError, match="GOOGLE_API_KEY"):
        build_embeddings(Settings(google_api_key=""))


def test_build_embeddings_uses_configured_model_and_key(monkeypatch):
    captured: dict[str, object] = {}

    class FakeEmbeddings:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(
        embeddings_module,
        "GoogleGenerativeAIEmbeddings",
        FakeEmbeddings,
    )

    result = build_embeddings(
        Settings(
            google_api_key="test-key",
            embedding_model="models/custom-embedding",
        )
    )

    assert isinstance(result, FakeEmbeddings)
    assert captured == {
        "model": "models/custom-embedding",
        "google_api_key": "test-key",
    }


def test_build_embeddings_falls_back_to_default_model(monkeypatch):
    captured: dict[str, object] = {}

    class FakeEmbeddings:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(
        embeddings_module,
        "GoogleGenerativeAIEmbeddings",
        FakeEmbeddings,
    )

    build_embeddings(Settings(google_api_key="test-key", embedding_model=""))

    assert captured["model"] == DEFAULT_EMBEDDING_MODEL
    assert captured["google_api_key"] == "test-key"
