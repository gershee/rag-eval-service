"""Local CPU embedding wrappers for BAAI/bge-small-en-v1.5 (384-d).

Two interchangeable backends serve the SAME model:
  - sentence-transformers / PyTorch (default; used by the Docker image)
  - fastembed / ONNX Runtime (EMBEDDING_BACKEND=fastembed; ~10x lighter, used on 512 MB hosts)
"""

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


class FastEmbedder:
    """ONNX Runtime backend (fastembed) for low-memory hosts; same model, normalized 384-d."""

    def __init__(self, model_name: str) -> None:
        # Lazy import so unit tests and the torch backend need not import onnxruntime.
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        return [vec.tolist() for vec in self._model.embed(texts, batch_size=batch_size)]

    def embed_query(self, query: str) -> list[float]:
        prefixed = f"{BGE_QUERY_PREFIX}{query}"
        return next(iter(self._model.embed([prefixed]))).tolist()


def build_embedder(
    model_name_or_path: str, backend: str = "sentence-transformers"
) -> EmbeddingModel:
    """Construct the configured embedding backend."""
    if backend == "fastembed":
        return FastEmbedder(model_name_or_path)
    if backend == "sentence-transformers":
        return Embedder(model_name_or_path)
    raise ValueError(f"Unknown embedding backend: {backend!r}")
