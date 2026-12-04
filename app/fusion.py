"""Reciprocal Rank Fusion (RRF) for hybrid vector + BM25 retrieval."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[T]],
    key_fn: Callable[[T], object],
    k: int = 60,
    top_n: int | None = None,
) -> list[tuple[T, float]]:
    """Fuse ranked lists using RRF score sum(1 / (k + rank)) with 1-indexed ranks.

    Tie-breaking is deterministic: descending RRF score, then best (lowest) rank
    observed across input lists, then stringified key.
    """
    if k <= 0:
        raise ValueError("k must be > 0")

    scores: dict[object, float] = {}
    best_ranks: dict[object, int] = {}
    items_by_key: dict[object, T] = {}

    for ranked in ranked_lists:
        for rank_idx, item in enumerate(ranked, start=1):
            key = key_fn(item)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank_idx)
            if key not in best_ranks or rank_idx < best_ranks[key]:
                best_ranks[key] = rank_idx
            if key not in items_by_key:
                items_by_key[key] = item

    ordered_keys = sorted(
        scores.keys(),
        key=lambda key: (-scores[key], best_ranks[key], str(key)),
    )
    if top_n is not None:
        ordered_keys = ordered_keys[:top_n]
    return [(items_by_key[key], scores[key]) for key in ordered_keys]


def fuse_search_hits(
    vector_hits: Sequence[dict],
    bm25_hits: Sequence[dict],
    rrf_k: int = 60,
    top_k: int = 10,
) -> list[dict]:
    """Fuse vector and full-text search hit dicts on chunk_id, preserving leg scores."""
    vector_scores = {
        hit["chunk_id"]: hit.get("vector_score", hit.get("score")) for hit in vector_hits
    }
    bm25_scores = {hit["chunk_id"]: hit.get("bm25_score", hit.get("score")) for hit in bm25_hits}

    fused = reciprocal_rank_fusion(
        [vector_hits, bm25_hits],
        key_fn=lambda hit: hit["chunk_id"],
        k=rrf_k,
        top_n=top_k,
    )

    results: list[dict] = []
    for item, rrf_score in fused:
        cid = item["chunk_id"]
        merged = dict(item)
        merged["score"] = float(rrf_score)
        merged["vector_score"] = (
            float(vector_scores[cid]) if vector_scores.get(cid) is not None else None
        )
        merged["bm25_score"] = float(bm25_scores[cid]) if bm25_scores.get(cid) is not None else None
        results.append(merged)
    return results
