"""Unit tests for retrieval metrics with hand-computed expected values."""

from __future__ import annotations

import math

import pytest

from app.metrics import is_chunk_relevant, mrr_at_k, ndcg_at_k, recall_at_k


def test_metrics_hand_computed() -> None:
    # Hit at rank 2 only: [0, 1, 0, 0, 0]
    rels = [0, 1, 0, 0, 0]
    assert recall_at_k(rels, total_relevant=1, k=1) == pytest.approx(0.0)
    assert recall_at_k(rels, total_relevant=1, k=5) == pytest.approx(1.0)
    assert mrr_at_k(rels, k=5) == pytest.approx(0.5)
    # Binary nDCG with 1 total relevant item: DCG = 1/log2(2+1) = 1/log2(3), IDCG = 1/log2(2) = 1.0
    assert ndcg_at_k(rels, total_relevant=1, k=5) == pytest.approx(1.0 / math.log2(3.0), rel=1e-12)


def test_ndcg_multiple_relevant_items() -> None:
    # 2 total relevant items, retrieved at ranks 1 and 3
    rels = [1, 0, 1, 0]
    dcg = (1.0 / math.log2(2)) + (1.0 / math.log2(4))
    idcg = (1.0 / math.log2(2)) + (1.0 / math.log2(3))
    assert recall_at_k(rels, total_relevant=2, k=4) == pytest.approx(1.0)
    assert mrr_at_k(rels, k=4) == pytest.approx(1.0)
    assert ndcg_at_k(rels, total_relevant=2, k=4) == pytest.approx(dcg / idcg, rel=1e-12)


def test_metrics_no_relevant_hits() -> None:
    rels = [0, 0, 0]
    assert recall_at_k(rels, total_relevant=1, k=3) == pytest.approx(0.0)
    assert mrr_at_k(rels, k=3) == pytest.approx(0.0)
    assert ndcg_at_k(rels, total_relevant=1, k=3) == pytest.approx(0.0)


def test_is_chunk_relevant_span_overlap_and_doc_mismatch() -> None:
    # Exact substring match inside same doc
    assert is_chunk_relevant(
        chunk_doc_id="doc-a",
        chunk_char_start=0,
        chunk_char_end=100,
        chunk_text="alpha beta gamma delta",
        gold_doc_id="doc-a",
        gold_char_start=6,
        gold_char_end=16,
        gold_evidence="beta gamma",
    )
    # Wrong document must never match even if text happens to match
    assert not is_chunk_relevant(
        chunk_doc_id="doc-b",
        chunk_char_start=0,
        chunk_char_end=100,
        chunk_text="beta gamma",
        gold_doc_id="doc-a",
        gold_char_start=6,
        gold_char_end=16,
        gold_evidence="beta gamma",
    )
    # Partial char-span overlap >= 50% (gold 100..200, chunk 150..300 -> 50/100 = 0.50)
    assert is_chunk_relevant(
        chunk_doc_id="doc-a",
        chunk_char_start=150,
        chunk_char_end=300,
        chunk_text="partial tail",
        gold_doc_id="doc-a",
        gold_char_start=100,
        gold_char_end=200,
        gold_evidence="full gold span text",
    )
    # Below 50% overlap (49/100 = 0.49)
    assert not is_chunk_relevant(
        chunk_doc_id="doc-a",
        chunk_char_start=151,
        chunk_char_end=300,
        chunk_text="too short overlap",
        gold_doc_id="doc-a",
        gold_char_start=100,
        gold_char_end=200,
        gold_evidence="full gold span text",
    )
