"""Unit tests for retrieval metrics with hand-computed expected values."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

from app.metrics import is_chunk_relevant, mrr_at_k, ndcg_at_k, recall_at_k
from evals import run_eval
from evals.grounded_metrics import wilson_ci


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


def test_run_eval_outputs_per_question_and_wilson_cis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    qa_path = tmp_path / "qa.jsonl"
    qa_records = [
        {
            "qid": "q1",
            "question": "first question",
            "doc_id": "doc-a",
            "char_start": 0,
            "char_end": 20,
            "evidence_text": "gold one",
        },
        {
            "qid": "q2",
            "question": "second question",
            "doc_id": "doc-a",
            "char_start": 100,
            "char_end": 120,
            "evidence_text": "gold two",
        },
        {
            "qid": "q3",
            "question": "third question",
            "doc_id": "doc-a",
            "char_start": 200,
            "char_end": 220,
            "evidence_text": "gold three",
        },
    ]
    qa_path.write_text("".join(json.dumps(r) + "\n" for r in qa_records), encoding="utf-8")

    def fake_hit(text: str, start: int = 0, end: int = 10) -> dict:
        return {
            "doc_id": "doc-a",
            "char_start": start,
            "char_end": end,
            "text": text,
        }

    def fake_search(_api_url, *, query, strategy, mode, k, collection):
        if query == "first question":
            return [fake_hit("gold one")], 10.25
        if query == "second question":
            return [fake_hit("miss")] * 5 + [fake_hit("gold two")], 20.5
        return [fake_hit("miss")] * 10, 30.75

    monkeypatch.setattr(run_eval, "fetch_health", lambda _url: {"ingested_doc_ids": ["doc-a"]})
    monkeypatch.setattr(run_eval, "query_search_api", fake_search)

    out_json = tmp_path / "eval_results.json"
    out_md = tmp_path / "eval_results.md"
    out_pq = tmp_path / "eval_per_question.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_eval.py",
            "--api-url",
            "http://example.invalid",
            "--qa-path",
            str(qa_path),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--out-per-question",
            str(out_pq),
        ],
    )
    run_eval.main()

    summary = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(summary["results"]) == 6
    expected_ci5 = list(wilson_ci(1, 3))
    expected_ci10 = list(wilson_ci(2, 3))
    for row in summary["results"]:
        assert row["recall_at_5_ci95"] == expected_ci5
        assert row["recall_at_10_ci95"] == expected_ci10

    pq_rows = [
        json.loads(line) for line in out_pq.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert len(pq_rows) == 6 * 3
    first_three = [r for r in pq_rows if r["strategy"] == "fixed" and r["mode"] == "vector"]
    assert first_three == [
        {
            "qid": "q1",
            "strategy": "fixed",
            "mode": "vector",
            "first_relevant_rank": 1,
            "latency_ms": 10.25,
        },
        {
            "qid": "q2",
            "strategy": "fixed",
            "mode": "vector",
            "first_relevant_rank": 6,
            "latency_ms": 20.5,
        },
        {
            "qid": "q3",
            "strategy": "fixed",
            "mode": "vector",
            "first_relevant_rank": None,
            "latency_ms": 30.75,
        },
    ]

    md_text = out_md.read_text(encoding="utf-8")
    assert (
        "| Strategy | Mode | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Mean Latency (ms) |"
        in md_text
    )
