"""Local CPU embedding wrapper using sentence-transformers (BAAI/bge-small-en-v1.5)."""

from __future__ import annotations

import os
from typing import Protocol

# BGE v1.5 retrieval query instruction recommended by BAAI for asymmetric search.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class EmbeddingModel(Protocol):
    """Protocol for query and document embedding providers (easy to mock in unit tests)."""

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


class Embedder:
    """Loads a SentenceTransformer model once and generates normalized 384-d vectors."""

    def __init__(self, model_name_or_path: str) -> None:
        # Lazy import so lightweight unit tests and scripts need not import torch.
        from sentence_transformers import SentenceTransformer

        local_only = os.environ.get("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes"}
        self.model_name = model_name_or_path
        self._model = SentenceTransformer(
            model_name_or_path,
            device="cpu",
            local_files_only=local_only,
        )

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        prefixed = f"{BGE_QUERY_PREFIX}{query}"
        vector = self._model.encode(
            prefixed,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()
