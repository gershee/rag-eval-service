"""Unit tests for evals.grounded_metrics (offline, no DB, no network)."""

from __future__ import annotations

import pytest

from evals.grounded_metrics import (
    REFUSAL_TEXT,
    STOPWORDS,
    aggregate,
    content_tokens,
    faithfulness,
    is_refusal,
    parse_citations,
    score_item,
    split_sentences,
    wilson_ci,
)


class TestParseCitations:
    def test_single_and_repeated(self) -> None:
        assert parse_citations("Cold food must be at 41F [1]. Repeat [1].", 3) == ([1], [])

    def test_lists_adjacent_and_hyphen_endpoints(self) -> None:
        answer = "See [2, 3] and [1][4], also [1,2] and [3-5]."
        assert parse_citations(answer, 5) == ([1, 2, 3, 4, 5], [])

    def test_hyphen_uses_endpoints_only(self) -> None:
        assert parse_citations("Range [1-4] only gives endpoints.", 5) == ([1, 4], [])

    def test_out_of_range_citations(self) -> None:
        valid, invalid = parse_citations("Valid [1, 3] and bad [0] and [6, 9].", 4)
        assert valid == [1, 3]
        assert invalid == [0, 6, 9]

    def test_ignores_non_integer_brackets(self) -> None:
        answer = "Per [§81.09] and note [a] and [1.5] and [see 2], keep food cold [2]."
        assert parse_citations(answer, 3) == ([2], [])


class TestIsRefusal:
    def test_canonical_refusal(self) -> None:
        assert is_refusal(REFUSAL_TEXT) is True
        assert is_refusal("I CANNOT answer that from the provided documents.") is True

    def test_curly_apostrophe(self) -> None:
        assert is_refusal("I can\u2019t answer that from the provided documents.") is True

    def test_short_excerpts_do_not_contain(self) -> None:
        assert is_refusal("The excerpts do not contain information about liquor licenses.") is True

    def test_other_short_refusal_phrases(self) -> None:
        assert is_refusal("That detail is not mentioned in the provided excerpts.") is True
        assert is_refusal("There is no information on parking permits.") is True
        assert is_refusal("I cannot determine the permit fee.") is True
        assert is_refusal("I don't know.") is True

    def test_long_substantive_answer_with_does_not_include_is_not_refusal(self) -> None:
        long_answer = (
            "Potentially hazardous cold foods must be maintained at forty-one degrees Fahrenheit "
            "or below during storage, preparation, display, and service throughout the retail "
            "food establishment. Staff must verify internal product temperatures using calibrated "
            "probe thermometers and document readings daily across walk-in coolers, reach-in "
            "refrigerators, prep tables, and salad bars. However, the standard cold-holding rule "
            "does not include raw shell eggs kept under special ambient transport exemptions, "
            "uncut produce stored dry, shelf-stable canned condiments, or sealed commercial "
            "beverages awaiting chilled merchandising before opening. Inspectors evaluate "
            "compliance during routine sanitary inspections and issue violations whenever "
            "perishable dairy, poultry, seafood, cooked rice, cut melons, or leafy greens exceed "
            "statutory thermal limits."
        )
        assert len(content_tokens(long_answer)) >= 40
        assert is_refusal(long_answer) is False

    def test_empty_and_whitespace(self) -> None:
        assert is_refusal("") is True
        assert is_refusal("   \n\t  ") is True


class TestContentTokens:
    def test_stopwords_plurals_citations_and_decimals(self) -> None:
        text = "Wash your hands for 20 seconds at 41.5 degrees [1, 2] per section 81.09 [3] a b 5."
        tokens = content_tokens(text)
        assert tokens == ["wash", "hand", "20", "second", "41.5", "degree", "section", "81.09", "5"]

    def test_stopwords_contain_no_digits(self) -> None:
        assert len(STOPWORDS) >= 100
        assert all(not any(ch.isdigit() for ch in w) for w in STOPWORDS)

    def test_short_three_char_word_not_stripped(self) -> None:
        assert content_tokens("Natural gas burner uses water") == [
            "natural",
            "gas",
            "burner",
            "use",
            "water",
        ]


class TestSplitSentences:
    def test_keeps_decimals_sections_and_abbreviations_intact(self) -> None:
        text = (
            "Answer:\n"
            "Cold food (e.g. Milk and eggs) in the U.S. must stay at 41.5 degrees per § 81.09. "
            "Hot food, i.e. Cooked poultry, must stay above 140 degrees."
        )
        sents = split_sentences(text)
        assert len(sents) == 2
        assert "41.5 degrees" in sents[0]
        assert "§ 81.09" in sents[0]
        assert "e.g. Milk" in sents[0]
        assert "U.S." in sents[0]
        assert "i.e. Cooked poultry" in sents[1]

    def test_splits_bullets(self) -> None:
        text = (
            "Requirements:\n"
            "- Keep cold food at 41.5 degrees or below.\n"
            "* Wash hands thoroughly with warm soapy water.\n"
            "1. Sanitize food contact surfaces after every shift."
        )
        sents = split_sentences(text)
        assert len(sents) == 3
        assert "41.5 degrees" in sents[0]
        assert "Wash hands thoroughly" in sents[1]
        assert "Sanitize food contact surfaces" in sents[2]


class TestFaithfulness:
    def test_fully_supported_answer(self) -> None:
        support = [
            "Cold potentially hazardous food must be held at 41.5 degrees Fahrenheit or below. "
            "Workers must wash hands with soap and warm water."
        ]
        answer = (
            "Cold potentially hazardous food must be held at 41.5 degrees Fahrenheit [1]. "
            "Workers must wash hands with soap and warm water [1]."
        )
        result = faithfulness(answer, support)
        assert result["n_sentences"] == 2
        assert result["n_supported"] == 2
        assert result["score"] == 1.0
        assert result["unsupported_numbers"] == []
        assert all(s["supported"] for s in result["sentences"])

    def test_invented_sentence_and_unsupported_number(self) -> None:
        support = ["Cold food must be kept at 41 degrees Fahrenheit or below."]
        answer = (
            "Cold food must be kept at 41 degrees Fahrenheit [1]. "
            "Managers must pay a 500 dollar fine every Tuesday [1]."
        )
        result = faithfulness(answer, support)
        assert result["n_sentences"] == 2
        assert result["n_supported"] == 1
        assert result["score"] == pytest.approx(0.5)
        assert result["unsupported_numbers"] == ["500"]
        assert result["sentences"][0]["supported"] is True
        assert result["sentences"][1]["supported"] is False

    def test_no_sentences_returns_none_score(self) -> None:
        result = faithfulness("Yes [1].", ["Cold food must be held at 41 degrees."])
        assert result["n_sentences"] == 0
        assert result["n_supported"] == 0
        assert result["score"] is None
        assert result["unsupported_numbers"] == []


class TestWilsonCI:
    def test_zero_n(self) -> None:
        assert wilson_ci(0, 0) == (0.0, 0.0)

    def test_bounds_and_rounding(self) -> None:
        low, high = wilson_ci(5, 10)
        assert 0.0 <= low < 0.5 < high <= 1.0
        assert (low, high) == (0.2366, 0.7634)


class TestScoreItemAndAggregate:
    def test_three_item_hand_built_eval(self) -> None:
        gold_chunk_1 = {
            "doc_id": "art81",
            "char_start": 0,
            "char_end": 90,
            "text": (
                "Cold potentially hazardous food must be held at 41 degrees Fahrenheit or below."
            ),
        }
        distractor_chunk_1 = {
            "doc_id": "art81",
            "char_start": 200,
            "char_end": 290,
            "text": "Floors in food preparation rooms must be smooth and easily cleanable.",
        }
        gold_chunk_2 = {
            "doc_id": "art81",
            "char_start": 400,
            "char_end": 490,
            "text": "Hot food must be held at 140 degrees Fahrenheit or above during service.",
        }
        distractor_chunk_2 = {
            "doc_id": "art81",
            "char_start": 600,
            "char_end": 690,
            "text": "Lighting fixtures over food areas must have shatterproof shields installed.",
        }

        items = [
            # 1) Answerable: correct answer, cites gold chunk [1]
            {
                "qid": "q1",
                "answerable": True,
                "answer": (
                    "Cold potentially hazardous food must be held at 41 degrees Fahrenheit "
                    "or below [1]."
                ),
                "contexts": [gold_chunk_1, distractor_chunk_1],
                "gold": {
                    "doc_id": "art81",
                    "char_start": 0,
                    "char_end": 79,
                    "evidence_text": (
                        "Cold potentially hazardous food must be held at 41 degrees Fahrenheit "
                        "or below."
                    ),
                },
            },
            # 2) Answerable: cites wrong chunk [2] instead of gold chunk [1]
            {
                "qid": "q2",
                "answerable": True,
                "answer": "Hot food must be held at 140 degrees Fahrenheit during service [2].",
                "contexts": [gold_chunk_2, distractor_chunk_2],
                "gold": {
                    "doc_id": "art81",
                    "char_start": 400,
                    "char_end": 472,
                    "evidence_text": (
                        "Hot food must be held at 140 degrees Fahrenheit or above during service."
                    ),
                },
            },
            # 3) Unanswerable: properly refused
            {
                "qid": "q3",
                "answerable": False,
                "answer": REFUSAL_TEXT,
                "contexts": [distractor_chunk_1, distractor_chunk_2],
            },
        ]

        scored = [score_item(item) for item in items]

        assert scored[0]["refused"] is False
        assert scored[0]["gold_in_context"] is True
        assert scored[0]["n_citations"] == 1
        assert scored[0]["cited_gold"] == 1
        assert scored[0]["uncited"] is False
        assert scored[0]["faithfulness"] == 1.0
        assert scored[0]["unsupported_numbers"] == []

        assert scored[1]["refused"] is False
        assert scored[1]["gold_in_context"] is True
        assert scored[1]["n_citations"] == 1
        assert scored[1]["cited_gold"] == 0
        assert scored[1]["faithfulness"] == 0.0
        assert scored[1]["unsupported_numbers"] == ["140"]

        assert scored[2]["refused"] is True
        assert scored[2]["gold_in_context"] is False
        assert scored[2]["faithfulness"] is None
        assert scored[2]["n_sentences"] == 0
        assert scored[2]["n_supported"] == 0
        assert scored[2]["unsupported_numbers"] == []

        agg = aggregate(scored)
        assert agg["n_total"] == 3
        assert agg["n_answerable"] == 2
        assert agg["n_unanswerable"] == 1
        assert agg["refusal_recall"] == 1.0
        assert agg["false_refusal_rate"] == 0.0
        assert agg["refusal_accuracy"] == 1.0
        assert agg["gold_in_context_rate"] == 1.0
        assert agg["citation_rate"] == 1.0
        assert agg["citation_precision"] == 0.5
        assert agg["citation_recall"] == 0.5
        assert agg["citation_recall_given_gold"] == 0.5
        assert agg["invalid_citation_count"] == 0
        assert agg["faithfulness_mean"] == 0.5
        assert agg["faithful_answer_rate"] == 0.5
        assert agg["sentence_support_rate"] == 0.5
        assert agg["number_support_rate"] == 0.5

        assert agg["refusal_accuracy_ci"] == wilson_ci(3, 3)
        assert agg["citation_precision_ci"] == wilson_ci(1, 2)
        assert agg["citation_recall_ci"] == wilson_ci(1, 2)
        assert agg["refusal_recall_ci"] == wilson_ci(1, 1)
