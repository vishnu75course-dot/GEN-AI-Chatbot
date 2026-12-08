"""Tests for configuration resolution and the model registry."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from config import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    Settings,
    model_options,
    normalize_model_id,
)


def test_settings_defaults_are_sane():
    settings = Settings()

    assert settings.default_model
    assert settings.embedding_model
    assert 0.0 <= settings.temperature <= 1.0
    assert settings.max_output_tokens > 0
    assert settings.chunk_size > 0
    assert settings.chunk_overlap >= 0
    assert settings.retriever_k >= 0
    assert settings.max_upload_mb > 0
    assert settings.max_upload_bytes == settings.max_upload_mb * 1024 * 1024


def test_has_api_key_reflects_setting():
    assert Settings(google_api_key="").has_api_key is False
    assert Settings(google_api_key="test-key").has_api_key is True


def test_model_options_include_registry_and_custom_model():
    settings = Settings(google_api_key="", default_model="custom-model-x")
    options = model_options(settings)

    assert settings.default_model in options.values()
    assert DEFAULT_CHAT_MODEL in options.values()


def test_model_options_add_current_and_avoid_duplicates():
    settings = Settings(google_api_key="", default_model=DEFAULT_CHAT_MODEL)
    options = model_options(settings, current="another-model-y")

    values = list(options.values())
    assert "another-model-y" in values
    assert len(values) == len(set(values))


def test_deprecated_chat_model_is_mapped_to_replacement():
    for legacy_model in (
        "gemini-2.5-flash",
        "gemini-2.5-pro",
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
    ):
        assert normalize_model_id(legacy_model) == DEFAULT_CHAT_MODEL
    assert normalize_model_id(None) == DEFAULT_CHAT_MODEL
    assert normalize_model_id(DEFAULT_CHAT_MODEL) == DEFAULT_CHAT_MODEL


def test_deprecated_current_model_is_not_offered_as_custom():
    settings = Settings(google_api_key="", default_model=DEFAULT_CHAT_MODEL)
    options = model_options(settings, current="gemini-2.5-flash")

    values = list(options.values())
    assert "gemini-2.5-flash" not in values
    assert DEFAULT_CHAT_MODEL in values


def test_embedding_model_remains_separate_from_chat_model():
    settings = Settings(
        google_api_key="",
        default_model=DEFAULT_CHAT_MODEL,
        embedding_model=DEFAULT_EMBEDDING_MODEL,
    )

    assert settings.embedding_model == DEFAULT_EMBEDDING_MODEL
    assert settings.embedding_model != settings.default_model
    assert "embedding" in settings.embedding_model


def test_ensure_directories_creates_expected_paths(monkeypatch, tmp_path):
    data_dir = tmp_path / "data"
    upload_dir = data_dir / "uploads"
    chroma_dir = data_dir / "chroma"

    monkeypatch.setattr(config, "DATA_DIR", data_dir)
    monkeypatch.setattr(config, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(config, "CHROMA_DIR", chroma_dir)

    config.ensure_directories()

    assert data_dir.is_dir()
    assert upload_dir.is_dir()
    assert chroma_dir.is_dir()


def test_settings_reads_local_environment_variables(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "env-key-123")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-custom-env")
    monkeypatch.setenv("GEMINI_TEMPERATURE", "0.75")
    monkeypatch.setenv("CHUNK_SIZE", "800")
    monkeypatch.setenv("RETRIEVER_K", "6")

    settings = Settings()

    assert settings.google_api_key == "env-key-123"
    assert settings.default_model == "gemini-custom-env"
    assert settings.temperature == 0.75
    assert settings.chunk_size == 800
    assert settings.retriever_k == 6


def test_settings_falls_back_to_streamlit_secrets(monkeypatch):
    import streamlit as st

    for key in (
        "GOOGLE_API_KEY",
        "GEMINI_MODEL",
        "GEMINI_TEMPERATURE",
        "CHUNK_SIZE",
        "RETRIEVER_K",
        "MAX_UPLOAD_MB",
    ):
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setattr(
        st,
        "secrets",
        {
            "GOOGLE_API_KEY": "cloud-secret-key",
            "GEMINI_MODEL": "gemini-cloud-model",
            "GEMINI_TEMPERATURE": "0.25",
            "CHUNK_SIZE": "1200",
            "RETRIEVER_K": "5",
            "MAX_UPLOAD_MB": "15",
        },
    )

    settings = Settings()

    assert settings.google_api_key == "cloud-secret-key"
    assert settings.has_api_key is True
    assert settings.default_model == "gemini-cloud-model"
    assert settings.temperature == 0.25
    assert settings.chunk_size == 1200
    assert settings.retriever_k == 5
    assert settings.max_upload_mb == 15


def test_env_takes_precedence_over_streamlit_secrets(monkeypatch):
    import streamlit as st

    monkeypatch.setenv("GOOGLE_API_KEY", "local-env-key")
    monkeypatch.setattr(st, "secrets", {"GOOGLE_API_KEY": "cloud-secret-key"})

    settings = Settings()

    assert settings.google_api_key == "local-env-key"


def test_settings_handles_broken_streamlit_secrets_gracefully(monkeypatch):
    import streamlit as st

    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    class BrokenSecrets:
        def __contains__(self, _item):
            raise FileNotFoundError("No secrets.toml")

    monkeypatch.setattr(st, "secrets", BrokenSecrets())

    settings = Settings()
    assert settings.google_api_key == ""
    assert settings.has_api_key is False
