"""Pure-Python scoring metrics for offline grounded-generation evaluation."""

from __future__ import annotations

import math
import re
from typing import Any

from app.metrics import is_chunk_relevant

REFUSAL_TEXT = "I can't answer that from the provided documents."

CITATION_RE = re.compile(r"\[\s*\d+(?:\s*[,-]\s*\d+)*\s*\]")
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_BULLET_PREFIX_RE = re.compile(r"^(?:[-*•]\s+|\d+\.\s+)")
_COLON_BULLET_SPLIT_RE = re.compile(r"(?<=:)\s+(?=(?:[-*•]|\d+\.)\s+)")
_SENTENCE_END_RE = re.compile(r"[.!?](?=\s+[A-Z0-9\-*•])")
_LIST_NUMBER_RE = re.compile(r"^\d+\.$")
_ABBREV_RE = re.compile(
    r"(?:\b(?:e\.g|i\.e|u\.s|u\.s\.c|etc|vs|dr|mr|mrs|ms|no|sec|art|par|sub|fig|dept|inc|ltd|"
    r"corp|st|ave|blvd)\.|(?:\b[a-z]\.){2,})$",
    re.IGNORECASE,
)

_REFUSAL_CORE_PHRASES = (
    "can't answer that from the provided documents",
    "cannot answer that from the provided documents",
)

_SHORT_REFUSAL_PATTERNS = (
    re.compile(r"\b(do|does) not (contain|include|provide|mention|specify)"),
    re.compile(
        r"\bnot (mentioned|provided|specified|stated|covered) in the "
        r"(provided )?(excerpts|documents|context)"
    ),
    re.compile(r"\bno (information|mention)\b"),
    re.compile(r"\bcan(no|')t (answer|determine)\b"),
    re.compile(r"\bi (do not|don't) know\b"),
)

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "also",
        "am",
        "among",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "either",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "he",
        "her",
        "here",
        "hers",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "may",
        "me",
        "might",
        "more",
        "most",
        "must",
        "my",
        "neither",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "out",
        "over",
        "own",
        "per",
        "same",
        "shall",
        "she",
        "should",
        "so",
        "some",
        "still",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "upon",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "within",
        "without",
        "would",
        "you",
        "your",
    }
)


def parse_citations(answer: str, n_contexts: int) -> tuple[list[int], list[int]]:
    """Extract sorted unique valid and invalid bracket citations from an answer.

    Recognises integer bracket citations such as ``[1]``, ``[2, 3]``, ``[1][4]``,
    ``[1,2]``, and hyphenated endpoints like ``[3-4]``. Non-numeric bracket contents
    (e.g. ``[a]``, ``[§81.09]``) are ignored.
    """
    valid: set[int] = set()
    invalid: set[int] = set()
    for match in CITATION_RE.finditer(answer):
        for raw_num in re.findall(r"\d+", match.group(0)):
            idx = int(raw_num)
            if 1 <= idx <= n_contexts:
                valid.add(idx)
            else:
                invalid.add(idx)
    return sorted(valid), sorted(invalid)


def content_tokens(text: str) -> list[str]:
    """Return lightly normalised content tokens with citations and stopwords removed."""
    cleaned = CITATION_RE.sub(" ", text).lower()
    raw_tokens = _TOKEN_RE.findall(cleaned)
    result: list[str] = []
    for tok in raw_tokens:
        if tok in STOPWORDS:
            continue
        if len(tok) == 1 and tok.isalpha():
            continue
        if len(tok) > 3 and tok.isalpha() and tok.endswith("s"):
            tok = tok[:-1]
        result.append(tok)
    return result


def is_refusal(answer: str) -> bool:
    """Return True if the answer declines to answer from the provided documents."""
    if not answer or not answer.strip():
        return True

    norm = answer.replace("\u2019", "'").replace("\u2018", "'").lower()
    if any(phrase in norm for phrase in _REFUSAL_CORE_PHRASES):
        return True

    if len(content_tokens(answer)) < 40:
        return any(pattern.search(norm) is not None for pattern in _SHORT_REFUSAL_PATTERNS)

    return False


def _split_segment(segment: str) -> list[str]:
    """Split a single line/segment on sentence boundaries while preserving abbreviations."""
    parts: list[str] = []
    start = 0
    for match in _SENTENCE_END_RE.finditer(segment):
        end = match.end()
        prefix = segment[start:end]
        if match.group(0) == ".":
            if _LIST_NUMBER_RE.match(prefix.strip()):
                continue
            if _ABBREV_RE.search(prefix):
                continue
        parts.append(prefix.strip())
        # Advance start past the whitespace following punctuation.
        ws_pos = end
        while ws_pos < len(segment) and segment[ws_pos].isspace():
            ws_pos += 1
        start = ws_pos

    tail = segment[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def split_sentences(text: str) -> list[str]:
    """Split text into sentences and bullet items with at least 3 content tokens."""
    sentences: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        for sub in _COLON_BULLET_SPLIT_RE.split(line):
            sub = _BULLET_PREFIX_RE.sub("", sub.strip()).strip()
            if not sub:
                continue
            for piece in _split_segment(sub):
                cleaned = _BULLET_PREFIX_RE.sub("", piece).strip()
                if cleaned and len(content_tokens(cleaned)) >= 3:
                    sentences.append(cleaned)
    return sentences


def faithfulness(
    answer: str,
    support_texts: list[str],
    threshold: float = 0.7,
) -> dict[str, Any]:
    """Score lexical and numeric support of an answer against supporting context texts."""
    joined_support = "\n".join(support_texts)
    ctx_tokens = set(content_tokens(joined_support))

    sentence_results: list[dict[str, Any]] = []
    n_supported = 0
    for sent in split_sentences(answer):
        toks = content_tokens(sent)
        coverage = sum(1 for tok in toks if tok in ctx_tokens) / len(toks) if toks else 0.0
        supported = coverage >= threshold
        if supported:
            n_supported += 1
        sentence_results.append(
            {
                "text": sent,
                "coverage": coverage,
                "supported": supported,
            }
        )

    n_sentences = len(sentence_results)
    score = (n_supported / n_sentences) if n_sentences > 0 else None

    answer_no_cites = CITATION_RE.sub(" ", answer)
    answer_numbers = set(NUMBER_RE.findall(answer_no_cites))
    support_numbers = set(NUMBER_RE.findall(joined_support))
    unsupported_numbers = sorted(answer_numbers - support_numbers)

    return {
        "n_sentences": n_sentences,
        "n_supported": n_supported,
        "score": score,
        "unsupported_numbers": unsupported_numbers,
        "sentences": sentence_results,
    }


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Compute a two-sided Wilson score confidence interval rounded to 4 decimal places."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))) / denom
    low = max(0.0, center - half)
    high = min(1.0, center + half)
    return (round(low, 4), round(high, 4))


def score_item(item: dict[str, Any]) -> dict[str, Any]:
    """Score a single grounded-generation evaluation item."""
    answer: str = item["answer"]
    answerable: bool = bool(item["answerable"])
    contexts: list[dict[str, Any]] = item["contexts"]

    refused = is_refusal(answer)
    valid, invalid = parse_citations(answer, len(contexts))

    if answerable and item.get("gold") is not None:
        gold = item["gold"]
        gold_flags = [
            is_chunk_relevant(
                chunk_doc_id=ctx["doc_id"],
                chunk_char_start=ctx["char_start"],
                chunk_char_end=ctx["char_end"],
                chunk_text=ctx["text"],
                gold_doc_id=gold["doc_id"],
                gold_char_start=gold["char_start"],
                gold_char_end=gold["char_end"],
                gold_evidence=gold["evidence_text"],
            )
            for ctx in contexts
        ]
    else:
        gold_flags = [False] * len(contexts)

    gold_in_context = any(gold_flags)
    cited_gold = sum(1 for idx in valid if gold_flags[idx - 1])
    support_texts = (
        [contexts[idx - 1]["text"] for idx in valid] if valid else [c["text"] for c in contexts]
    )
    uncited = not valid

    if refused:
        faith_score: float | None = None
        n_sentences = 0
        n_supported = 0
        unsupported_numbers: list[str] = []
    else:
        faith = faithfulness(answer, support_texts)
        faith_score = faith["score"]
        n_sentences = faith["n_sentences"]
        n_supported = faith["n_supported"]
        unsupported_numbers = faith["unsupported_numbers"]

    return {
        "qid": item["qid"],
        "answerable": answerable,
        "refused": refused,
        "n_citations": len(valid),
        "invalid_citations": invalid,
        "cited_gold": cited_gold,
        "gold_in_context": gold_in_context,
        "uncited": uncited,
        "faithfulness": faith_score,
        "n_sentences": n_sentences,
        "n_supported": n_supported,
        "unsupported_numbers": unsupported_numbers,
    }


def _rate(successes: int, n: int) -> float | None:
    """Return rounded proportion or None when denominator is zero."""
    if n == 0:
        return None
    return round(successes / n, 4)


def aggregate(scored: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-item grounded-generation scores with Wilson confidence intervals."""
    ans = [s for s in scored if s["answerable"]]
    una = [s for s in scored if not s["answerable"]]
    answered = [s for s in ans if not s["refused"]]
    answered_with_gold = [s for s in answered if s["gold_in_context"]]
    faith_scored = [s for s in answered if s["faithfulness"] is not None]

    n_total = len(scored)
    n_answerable = len(ans)
    n_unanswerable = len(una)
    n_answered = len(answered)

    una_refused = sum(1 for s in una if s["refused"])
    ans_refused = sum(1 for s in ans if s["refused"])
    refusal_correct = una_refused + n_answered

    gold_in_ctx_count = sum(1 for s in ans if s["gold_in_context"])
    cited_items = sum(1 for s in answered if s["n_citations"] >= 1)

    total_cited_gold = sum(s["cited_gold"] for s in answered)
    total_citations = sum(s["n_citations"] for s in answered)

    citation_recall_hits = sum(1 for s in answered if s["cited_gold"] >= 1)
    citation_recall_gold_hits = sum(1 for s in answered_with_gold if s["cited_gold"] >= 1)

    invalid_citation_count = sum(len(s["invalid_citations"]) for s in scored)

    faithfulness_mean = (
        round(sum(s["faithfulness"] for s in faith_scored) / len(faith_scored), 4)
        if faith_scored
        else None
    )
    faithful_answers = sum(
        1 for s in faith_scored if s["faithfulness"] == 1.0 and not s["unsupported_numbers"]
    )

    total_supported_sentences = sum(s["n_supported"] for s in answered)
    total_sentences = sum(s["n_sentences"] for s in answered)
    number_supported_items = sum(1 for s in answered if not s["unsupported_numbers"])

    return {
        "n_total": n_total,
        "n_answerable": n_answerable,
        "n_unanswerable": n_unanswerable,
        "refusal_recall": _rate(una_refused, n_unanswerable),
        "refusal_recall_ci": wilson_ci(una_refused, n_unanswerable),
        "false_refusal_rate": _rate(ans_refused, n_answerable),
        "false_refusal_rate_ci": wilson_ci(ans_refused, n_answerable),
        "refusal_accuracy": _rate(refusal_correct, n_total),
        "refusal_accuracy_ci": wilson_ci(refusal_correct, n_total),
        "gold_in_context_rate": _rate(gold_in_ctx_count, n_answerable),
        "gold_in_context_rate_ci": wilson_ci(gold_in_ctx_count, n_answerable),
        "citation_rate": _rate(cited_items, n_answered),
        "citation_rate_ci": wilson_ci(cited_items, n_answered),
        "citation_precision": _rate(total_cited_gold, total_citations),
        "citation_precision_ci": wilson_ci(total_cited_gold, total_citations),
        "citation_recall": _rate(citation_recall_hits, n_answered),
        "citation_recall_ci": wilson_ci(citation_recall_hits, n_answered),
        "citation_recall_given_gold": _rate(citation_recall_gold_hits, len(answered_with_gold)),
        "citation_recall_given_gold_ci": wilson_ci(
            citation_recall_gold_hits, len(answered_with_gold)
        ),
        "invalid_citation_count": invalid_citation_count,
        "faithfulness_mean": faithfulness_mean,
        "faithful_answer_rate": _rate(faithful_answers, len(faith_scored)),
        "faithful_answer_rate_ci": wilson_ci(faithful_answers, len(faith_scored)),
        "sentence_support_rate": _rate(total_supported_sentences, total_sentences),
        "sentence_support_rate_ci": wilson_ci(total_supported_sentences, total_sentences),
        "number_support_rate": _rate(number_supported_items, n_answered),
        "number_support_rate_ci": wilson_ci(number_supported_items, n_answered),
    }
