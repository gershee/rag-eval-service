"""Unit tests for Reciprocal Rank Fusion (RRF) with hand-computed expected values."""

from __future__ import annotations

import pytest

from app.fusion import fuse_search_hits, reciprocal_rank_fusion


def test_rrf_hand_computed_scores() -> None:
    # With k=60:
    # doc "a": rank 1 in list1 -> 1/61, rank 2 in list2 -> 1/62 => 1/61 + 1/62
    # doc "b": rank 2 in list1 -> 1/62, rank 1 in list2 -> 1/61
    #          => 1/62 + 1/61 (tie on score & best_rank=1; "a" < "b")
    # doc "c": rank 3 in list1 -> 1/63, absent in list2       => 1/63
    # doc "d": absent in list1, rank 3 in list2              => 1/63 ("c" < "d" by key)
    list1 = ["a", "b", "c"]
    list2 = ["b", "a", "d"]

    fused = reciprocal_rank_fusion([list1, list2], key_fn=lambda x: x, k=60)
    assert [item for item, _ in fused] == ["a", "b", "c", "d"]

    expected_ab = (1.0 / 61.0) + (1.0 / 62.0)
    expected_cd = 1.0 / 63.0
    assert fused[0][1] == pytest.approx(expected_ab, rel=1e-12)
    assert fused[1][1] == pytest.approx(expected_ab, rel=1e-12)
    assert fused[2][1] == pytest.approx(expected_cd, rel=1e-12)
    assert fused[3][1] == pytest.approx(expected_cd, rel=1e-12)


def test_fuse_search_hits_preserves_leg_scores_and_truncates() -> None:
    vec_hits = [
        {"chunk_id": 10, "doc_id": "d1", "text": "t10", "score": 0.91, "vector_score": 0.91},
        {"chunk_id": 20, "doc_id": "d2", "text": "t20", "score": 0.85, "vector_score": 0.85},
    ]
    bm25_hits = [
        {"chunk_id": 20, "doc_id": "d2", "text": "t20", "score": 0.40, "bm25_score": 0.40},
        {"chunk_id": 30, "doc_id": "d3", "text": "t30", "score": 0.35, "bm25_score": 0.35},
    ]

    fused = fuse_search_hits(vec_hits, bm25_hits, rrf_k=60, top_k=2)
    assert len(fused) == 2
    assert fused[0]["chunk_id"] == 20
    assert fused[0]["score"] == pytest.approx(1.0 / 62.0 + 1.0 / 61.0, rel=1e-12)
    assert fused[0]["vector_score"] == pytest.approx(0.85)
    assert fused[0]["bm25_score"] == pytest.approx(0.40)

    assert fused[1]["chunk_id"] == 10
    assert fused[1]["score"] == pytest.approx(1.0 / 61.0, rel=1e-12)
    assert fused[1]["vector_score"] == pytest.approx(0.91)
    assert fused[1]["bm25_score"] is None
