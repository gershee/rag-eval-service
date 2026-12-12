"""Unit tests for pydantic-settings configuration."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.config import Settings


def test_settings_defaults_and_empty_corpus_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CORPUS_LIMIT", "")
    settings = Settings(_env_file=None)
    assert settings.generation_provider == "none"
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.embedding_dim == 384
    assert settings.rrf_k == 60
    assert settings.corpus_limit is None
    assert settings.uvicorn_workers == 1
    assert settings.default_collection == "demo"
    assert settings.uploads_enabled is False
    assert settings.max_upload_bytes == 20 * 1024 * 1024
    assert settings.max_collection_files == 200


def test_settings_env_overrides_and_secret_masking(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GENERATION_PROVIDER", "openai-compatible")
    monkeypatch.setenv("GENERATION_API_KEY", "sk-test-secret-value")
    monkeypatch.setenv("CORPUS_LIMIT", "5")
    settings = Settings(_env_file=None)

    assert settings.generation_provider == "openai-compatible"
    assert settings.corpus_limit == 5
    assert "sk-test-secret-value" not in repr(settings)
    assert settings.generation_api_key is not None
    assert settings.generation_api_key.get_secret_value() == "sk-test-secret-value"


def test_settings_invalid_overlap_raises() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, fixed_chunk_tokens=100, fixed_chunk_overlap=100)
