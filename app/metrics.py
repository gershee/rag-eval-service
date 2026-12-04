"""Pure-Python retrieval evaluation metrics and span-overlap relevance matching."""

from __future__ import annotations

import math
from collections.abc import Sequence


def is_chunk_relevant(
    *,
    chunk_doc_id: str,
    chunk_char_start: int,
    chunk_char_end: int,
    chunk_text: str,
    gold_doc_id: str,
    gold_char_start: int,
    gold_char_end: int,
    gold_evidence: str,
    min_overlap_ratio: float = 0.5,
) -> bool:
    """Determine if a retrieved chunk covers a gold evidence passage.

    Because fixed and structure chunkings produce different chunk boundaries, relevance
    is defined at the (doc_id, character-span) level: a chunk is relevant if it comes
    from `gold_doc_id` AND either contains `gold_evidence` verbatim or overlaps the
    gold evidence character range by at least `min_overlap_ratio` of the span length.
    """
    if chunk_doc_id != gold_doc_id:
        return False
    if gold_evidence and gold_evidence in chunk_text:
        return True

    span_len = gold_char_end - gold_char_start
    if span_len <= 0:
        return False

    overlap = min(chunk_char_end, gold_char_end) - max(chunk_char_start, gold_char_start)
    if overlap <= 0:
        return False
    return (overlap / span_len) >= min_overlap_ratio


def recall_at_k(relevances: Sequence[int], total_relevant: int, k: int) -> float:
    """Compute Recall@k given binary relevance flags (0/1) in rank order."""
    if k <= 0:
        raise ValueError("k must be > 0")
    if total_relevant <= 0:
        return 0.0
    hits = sum(1 for rel in relevances[:k] if rel > 0)
    return min(hits, total_relevant) / total_relevant


def mrr_at_k(relevances: Sequence[int], k: int) -> float:
    """Compute Mean Reciprocal Rank@k for a single query's ranked binary relevances."""
    if k <= 0:
        raise ValueError("k must be > 0")
    for rank, rel in enumerate(relevances[:k], start=1):
        if rel > 0:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(relevances: Sequence[int], total_relevant: int, k: int) -> float:
    """Compute binary nDCG@k with log2(rank + 1) discounting."""
    if k <= 0:
        raise ValueError("k must be > 0")
    if total_relevant <= 0:
        return 0.0

    dcg = 0.0
    for rank, rel in enumerate(relevances[:k], start=1):
        if rel > 0:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(total_relevant, k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg
