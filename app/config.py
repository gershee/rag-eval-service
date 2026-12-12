"""Environment-backed configuration via pydantic-settings."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded exclusively from environment variables / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = Field(
        default="postgresql://rag:rag@db:5432/rag",
        description="PostgreSQL connection string with pgvector enabled.",
    )
    embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description="HuggingFace model ID or local path for 384-d embeddings.",
    )
    embedding_backend: Literal["sentence-transformers", "fastembed"] = Field(
        default="sentence-transformers",
        description="Embedding runtime: PyTorch sentence-transformers or ONNX fastembed.",
    )
    embedding_dim: int = Field(default=384, ge=1)

    corpus_dir: str = Field(default="corpus")
    corpus_limit: int | None = Field(default=None, ge=1)

    default_strategy: Literal["fixed", "structure"] = Field(default="structure")
    default_search_mode: Literal["vector", "bm25", "hybrid"] = Field(default="hybrid")
    default_top_k: int = Field(default=10, ge=1, le=50)
    max_top_k: int = Field(default=50, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1)
    rrf_candidate_pool: int = Field(default=50, ge=1)

    fixed_chunk_tokens: int = Field(default=256, ge=1)
    fixed_chunk_overlap: int = Field(default=48, ge=0)
    structure_min_chars: int = Field(default=250, ge=1)
    structure_target_chars: int = Field(default=900, ge=1)
    structure_max_chars: int = Field(default=1400, ge=1)

    generation_provider: Literal["none", "openai-compatible"] = Field(default="none")
    generation_base_url: str | None = Field(default=None)
    generation_api_key: SecretStr | None = Field(default=None)
    generation_model: str | None = Field(default=None)
    generation_timeout_seconds: float = Field(default=30.0, gt=0.0)

    default_collection: str = Field(default="demo")
    uploads_enabled: bool = Field(default=False)
    max_upload_bytes: int = Field(default=20 * 1024 * 1024, ge=1)
    max_collection_files: int = Field(default=200, ge=1)
    url_fetch_timeout_seconds: float = Field(default=15.0, gt=0.0)

    uvicorn_workers: int = Field(default=1, ge=1)
    log_level: str = Field(default="INFO")

    @field_validator("corpus_limit", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        if value == "" or value is None:
            return None
        return value

    @model_validator(mode="after")
    def _validate_chunking_bounds(self) -> Settings:
        if self.fixed_chunk_overlap >= self.fixed_chunk_tokens:
            raise ValueError(
                f"fixed_chunk_overlap ({self.fixed_chunk_overlap}) must be < "
                f"fixed_chunk_tokens ({self.fixed_chunk_tokens})"
            )
        if not (
            self.structure_min_chars <= self.structure_target_chars <= self.structure_max_chars
        ):
            raise ValueError(
                "structure_min_chars <= structure_target_chars <= structure_max_chars must hold"
            )
        return self


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
