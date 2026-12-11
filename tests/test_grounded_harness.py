"""Unit tests for the offline grounded-eval harness (no DB, no network, no model)."""

from __future__ import annotations

import json
from pathlib import Path

from app.generation import build_rag_prompt
from evals.build_grounded_set import absent_term_hits
from evals.grounded_metrics import REFUSAL_TEXT, aggregate, is_refusal, score_item
from evals.run_grounded_eval import mock_generate

ROOT = Path(__file__).resolve().parents[1]

CTX = [
    {
        "doc_id": "doc-a",
        "title": "A",
        "char_start": 0,
        "char_end": 120,
        "text": "Cold food must be held at 41 degrees Fahrenheit or below. Keep lids closed.",
    },
    {
        "doc_id": "doc-b",
        "title": "B",
        "char_start": 0,
        "char_end": 80,
        "text": "Inspection grades are posted in the front window of the restaurant.",
    },
]
GOLD = {"doc_id": "doc-a", "char_start": 0, "char_end": 57, "evidence_text": "Cold food must"}


def test_prompt_requires_canonical_refusal_and_numbered_excerpts() -> None:
    messages = build_rag_prompt("q?", CTX)
    assert REFUSAL_TEXT in messages[0]["content"]
    assert "[1] (doc-a | A)" in messages[1]["content"]
    assert "[2] (doc-b | B)" in messages[1]["content"]


def test_mock_generator_cites_supporting_context() -> None:
    answer = mock_generate("At what temperature must cold food be held?", CTX)
    assert answer.endswith("[1]")
    scored = score_item({"qid": "a1", "answerable": True, "answer": answer, "contexts": CTX,
                         "gold": GOLD})  # fmt: skip
    assert scored["cited_gold"] == 1
    assert scored["faithfulness"] == 1.0
    assert scored["unsupported_numbers"] == []


def test_mock_generator_refuses_when_no_overlap() -> None:
    answer = mock_generate("What is the sales tax on restaurant meals in Brooklyn?", CTX)
    assert answer == REFUSAL_TEXT
    assert is_refusal(answer)


def test_end_to_end_aggregate_on_fixture() -> None:
    items = [
        {"qid": "a1", "answerable": True, "contexts": CTX, "gold": GOLD,
         "answer": "Cold food must be held at 41 degrees Fahrenheit or below [1]."},
        {"qid": "a2", "answerable": True, "contexts": CTX, "gold": GOLD,
         "answer": "Cold food must be held at 45 degrees Fahrenheit [2]."},
        {"qid": "u1", "answerable": False, "contexts": CTX, "answer": REFUSAL_TEXT},
        {"qid": "u2", "answerable": False, "contexts": CTX,
         "answer": "Grades are posted in the front window [2]."},
    ]  # fmt: skip
    summary = aggregate([score_item(i) for i in items])
    assert summary["refusal_recall"] == 0.5
    assert summary["false_refusal_rate"] == 0.0
    assert summary["refusal_accuracy"] == 0.75
    assert summary["citation_precision"] == 0.5
    assert summary["citation_recall"] == 0.5
    assert summary["number_support_rate"] == 0.5  # "45" is not in the cited text


def test_absent_term_check_is_whole_word() -> None:
    text = "classification of foods; the minority report"
    assert absent_term_hits(["fica", "minor", "classification"], text) == ["classification"]


def test_grounded_set_shape() -> None:
    rows = [json.loads(x) for x in (ROOT / "evals/grounded_set.jsonl").read_text().splitlines()]
    assert len(rows) == 60
    assert sum(r["answerable"] for r in rows) == 40
    assert len({r["qid"] for r in rows}) == 60
    assert all("gold" in r for r in rows if r["answerable"])
