"""Central configuration for Nexus AI.

All tunable values live here and can be overridden through environment
variables (see ``.env.example``). Keeping configuration in one place keeps the
rest of the codebase free of magic numbers and makes the project easy to
deploy and to grade.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Resolve paths relative to this file so the app works no matter where it is
# launched from (VS Code, PowerShell, Streamlit Cloud, ...).
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma"
DB_PATH = DATA_DIR / "nexus.db"

# Defaults for the Stage 3 assistant settings. These are stored per session so
# switching conversations (or changing settings) never discards chat history.
DEFAULT_PERSONALITY = "general"
DEFAULT_DIFFICULTY = "intermediate"
DEFAULT_RESPONSE_LANGUAGE = "english"

# Canonical chat model. Retired ids are mapped to their replacement so existing
# sessions created with an older model keep working.
DEFAULT_CHAT_MODEL = "gemini-3.5-flash-lite"

# Embeddings for ChromaDB vector storage use a dedicated model, never a chat
# model. Override with GEMINI_EMBEDDING_MODEL.
DEFAULT_EMBEDDING_MODEL = "models/gemini-embedding-001"

DEPRECATED_MODEL_ALIASES: dict[str, str] = {
    "gemini-2.5-flash": DEFAULT_CHAT_MODEL,
    "gemini-2.5-pro": DEFAULT_CHAT_MODEL,
    "gemini-2.0-flash": DEFAULT_CHAT_MODEL,
    "gemini-2.0-flash-lite": DEFAULT_CHAT_MODEL,
}

# Human-friendly labels mapped to the real Gemini model identifiers.
# The registry is only a convenience: any model id can be supplied via .env.
MODEL_REGISTRY: dict[str, str] = {
    "Gemini 3.5 Flash Lite - recommended": DEFAULT_CHAT_MODEL,
}


def normalize_model_id(
    model_id: str | None,
    default: str = DEFAULT_CHAT_MODEL,
) -> str:
    """Map retired Gemini model ids to a supported replacement.

    Existing chat sessions may still store an old model id in SQLite. Routing
    every model id through this helper keeps those sessions usable without
    rewriting their conversation history.
    """
    candidate = (model_id or "").strip() or default
    return DEPRECATED_MODEL_ALIASES.get(candidate, candidate)


def _streamlit_secret(name: str) -> str | None:
    """Read an optional setting from Streamlit secrets without failing offline.

    Returns ``None`` if Streamlit is unavailable, no ``secrets.toml`` exists,
    or the key is missing/blank. Never logs or exposes secret values.
    """
    try:
        import streamlit as st

        secrets = getattr(st, "secrets", None)
        if secrets is None:
            return None
        if name in secrets:
            value = secrets[name]
            if value is not None:
                text = str(value).strip()
                if text:
                    return text
    except Exception:  # noqa: BLE001
        return None
    return None


def _resolve_raw_value(name: str) -> str | None:
    """Resolve a raw config value from env vars (.env) first, then st.secrets."""
    env_value = os.getenv(name)
    if env_value is not None and env_value.strip():
        return env_value.strip()
    return _streamlit_secret(name)


def _env_str(name: str, default: str) -> str:
    value = _resolve_raw_value(name)
    return value if value is not None else default


def _env_float(name: str, default: float) -> float:
    value = _resolve_raw_value(name)
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    value = _resolve_raw_value(name)
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings resolved from the environment."""

    google_api_key: str = field(
        default_factory=lambda: _env_str("GOOGLE_API_KEY", "")
    )
    default_model: str = field(
        default_factory=lambda: normalize_model_id(
            _env_str("GEMINI_MODEL", DEFAULT_CHAT_MODEL)
        )
    )
    embedding_model: str = field(
        default_factory=lambda: _env_str(
            "GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL
        )
    )
    temperature: float = field(
        default_factory=lambda: _env_float("GEMINI_TEMPERATURE", 0.4)
    )
    max_output_tokens: int = field(
        default_factory=lambda: _env_int("GEMINI_MAX_OUTPUT_TOKENS", 2048)
    )
    chunk_size: int = field(default_factory=lambda: _env_int("CHUNK_SIZE", 1000))
    chunk_overlap: int = field(
        default_factory=lambda: _env_int("CHUNK_OVERLAP", 150)
    )
    retriever_k: int = field(default_factory=lambda: _env_int("RETRIEVER_K", 4))
    max_upload_mb: int = field(
        default_factory=lambda: _env_int("MAX_UPLOAD_MB", 25)
    )

    @property
    def has_api_key(self) -> bool:
        return bool(self.google_api_key)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


def ensure_directories() -> None:
    """Create the local data directories if they do not exist yet."""
    for path in (DATA_DIR, UPLOAD_DIR, CHROMA_DIR):
        path.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    return Settings()


def model_options(settings: Settings, current: str | None = None) -> dict[str, str]:
    """Return a label -> model-id mapping, including any custom env model."""
    options = dict(MODEL_REGISTRY)
    known_ids = set(options.values())
    normalized_current = (
        normalize_model_id(current, settings.default_model) if current else None
    )
    for model_id in (settings.default_model, normalized_current):
        if model_id and model_id not in known_ids:
            options[f"Custom: {model_id}"] = model_id
            known_ids.add(model_id)
    return options
