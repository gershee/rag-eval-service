"""Download the ONNX embedding model at build time so cold starts need no network fetch."""

from __future__ import annotations

import os

from fastembed import TextEmbedding

MODEL = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

if __name__ == "__main__":
    model = TextEmbedding(model_name=MODEL)
    dim = len(next(iter(model.embed(["warm-up"]))))
    print(f"Prefetched {MODEL} ({dim}-d)")
