"""Unit tests for the deterministic GroundedAgent."""

from __future__ import annotations

from app.agent import REFUSAL_TEXT, GroundedAgent


def test_grounded_agent_cites_matching_evidence() -> None:
    hits = [
        {
            "doc_id": "restaurant-grading-faq",
            "text": (
                "Restaurants with a score between 0 and 13 points earn an A. "
                "Those with 14 to 27 points receive a B."
            ),
        },
        {
            "doc_id": "health-code-article81",
            "text": "Cold food must be held at 41 degrees Fahrenheit or below.",
        },
    ]
    agent = GroundedAgent(min_coverage=0.5, min_overlap_tokens=2, max_sentences=2)
    res = agent.answer("What point score earns an A grade in restaurants?", hits)
    assert res.refused is False
    assert res.citations == [1]
    assert "[1]" in res.answer
    assert "0 and 13 points" in res.answer
    steps = [s["step"] for s in res.trace]
    assert steps == ["retrieve", "evidence_check", "compose"]


def test_grounded_agent_refuses_when_evidence_insufficient() -> None:
    hits = [
        {
            "doc_id": "health-code-article81",
            "text": "Cold food must be held at 41 degrees Fahrenheit or below.",
        }
    ]
    agent = GroundedAgent(min_coverage=0.5, min_overlap_tokens=2, max_sentences=2)
    res = agent.answer("What is the federal patent filing fee at the USPTO?", hits)
    assert res.refused is True
    assert res.answer == REFUSAL_TEXT
    assert res.citations == []
    steps = [s["step"] for s in res.trace]
    assert steps == ["retrieve", "evidence_check", "refuse"]


def test_grounded_agent_refuses_on_empty_hits() -> None:
    agent = GroundedAgent()
    res = agent.answer("What temperature for cold food?", [])
    assert res.refused is True
    assert res.answer == REFUSAL_TEXT
    assert res.citations == []
    assert res.trace[-1]["reason"] == "no_hits"
