"""Deterministic grounded extractive agent (retrieve -> verify evidence -> cite or refuse)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

REFUSAL_TEXT = "I can't answer that from the provided documents."

_CITATION_RE = re.compile(r"\[\s*\d+(?:\s*[,-]\s*\d+)*\s*\]")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_BULLET_LINE_RE = re.compile(r"^(?:[-*•§\uf0a7\x81]\s+|\(\d+\)\s+|\d+\.\s+)")
_BULLET_PREFIX_RE = re.compile(r"^(?:[-*•§\uf0a7\x81]\s+|\d+\.\s+)")
_SENTENCE_END_RE = re.compile(r"[.!?](?=\s+[A-Z0-9(\"'“\-*•])")
_LIST_NUMBER_RE = re.compile(r"^\d+\.$")
_ABBREV_RE = re.compile(
    r"(?:\b(?:e\.g|i\.e|u\.s|u\.s\.c|etc|vs|dr|mr|mrs|ms|no|sec|art|par|sub|fig|dept|inc|ltd|"
    r"corp|st|ave|blvd)\.|(?:\b[a-z]\.){2,})$",
    re.IGNORECASE,
)

# Mirrors evals.grounded_metrics.STOPWORDS so app has no dependency on evals.
_STOPWORDS: frozenset[str] = frozenset(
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


def content_tokens(text: str) -> list[str]:
    """Return lightly normalised content tokens with citations and stopwords removed."""
    cleaned = _CITATION_RE.sub(" ", text).lower()
    raw_tokens = _TOKEN_RE.findall(cleaned)
    result: list[str] = []
    for tok in raw_tokens:
        if tok in _STOPWORDS:
            continue
        if len(tok) == 1 and tok.isalpha():
            continue
        if len(tok) > 3 and tok.isalpha() and tok.endswith("s"):
            tok = tok[:-1]
        result.append(tok)
    return result


def _split_segment(segment: str) -> list[str]:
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
        ws_pos = end
        while ws_pos < len(segment) and segment[ws_pos].isspace():
            ws_pos += 1
        start = ws_pos

    tail = segment[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _split_sentences(text: str) -> list[str]:
    """Split extracted chunk text into clean sentences, unwrapping soft PDF line breaks."""
    blocks: list[str] = []
    current: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            if current:
                blocks.append(" ".join(current))
                current = []
            continue
        if _BULLET_LINE_RE.match(line) and current:
            blocks.append(" ".join(current))
            current = [line]
        else:
            current.append(line)
    if current:
        blocks.append(" ".join(current))

    sentences: list[str] = []
    for block in blocks:
        norm = " ".join(block.split())
        for piece in _split_segment(norm):
            cleaned = _BULLET_PREFIX_RE.sub("", piece).strip()
            if cleaned and len(content_tokens(cleaned)) >= 2:
                sentences.append(cleaned)
    return sentences


@dataclass(frozen=True)
class AgentResult:
    """Grounded extractive agent output with refusal flag, citations, and execution trace."""

    answer: str
    refused: bool
    citations: list[int]
    trace: list[dict[str, Any]]


@dataclass(frozen=True)
class _Candidate:
    hit_idx: int
    sent_idx: int
    coverage: float
    overlap: int
    text: str


class GroundedAgent:
    """Deterministic extractive agent that verifies lexical evidence before citing or refusing."""

    def __init__(
        self,
        min_coverage: float = 0.5,
        min_overlap_tokens: int = 2,
        max_sentences: int = 2,
    ) -> None:
        if not (0.0 <= min_coverage <= 1.0):
            raise ValueError("min_coverage must be between 0.0 and 1.0")
        if min_overlap_tokens < 1:
            raise ValueError("min_overlap_tokens must be >= 1")
        if max_sentences < 1:
            raise ValueError("max_sentences must be >= 1")
        self.min_coverage = float(min_coverage)
        self.min_overlap_tokens = int(min_overlap_tokens)
        self.max_sentences = int(max_sentences)

    def answer(self, query: str, hits: Sequence[dict[str, Any]]) -> AgentResult:
        """Verify evidence in retrieved hits and compose a cited answer or refuse."""
        trace: list[dict[str, Any]] = [{"step": "retrieve", "n_hits": len(hits)}]
        query_toks = set(content_tokens(query))

        if not hits or not query_toks:
            trace.append(
                {
                    "step": "evidence_check",
                    "query_tokens": len(query_toks),
                    "n_candidates": 0,
                    "best_coverage": 0.0,
                    "best_overlap": 0,
                    "passed": False,
                }
            )
            reason = "no_hits" if not hits else "no_query_tokens"
            trace.append({"step": "refuse", "reason": reason})
            return AgentResult(answer=REFUSAL_TEXT, refused=True, citations=[], trace=trace)

        candidates: list[_Candidate] = []
        for hit_idx, hit in enumerate(hits, start=1):
            text = str(hit.get("text") or "")
            for sent_idx, sent in enumerate(_split_sentences(text)):
                sent_toks = set(content_tokens(sent))
                overlap = len(query_toks & sent_toks)
                coverage = overlap / len(query_toks)
                candidates.append(
                    _Candidate(
                        hit_idx=hit_idx,
                        sent_idx=sent_idx,
                        coverage=coverage,
                        overlap=overlap,
                        text=sent,
                    )
                )

        best = (
            max(candidates, key=lambda c: (c.coverage, c.overlap, -c.hit_idx))
            if candidates
            else None
        )
        best_cov = best.coverage if best is not None else 0.0
        best_overlap = best.overlap if best is not None else 0
        passed = best_cov >= self.min_coverage and best_overlap >= self.min_overlap_tokens

        trace.append(
            {
                "step": "evidence_check",
                "query_tokens": len(query_toks),
                "n_candidates": len(candidates),
                "best_coverage": round(best_cov, 4),
                "best_overlap": best_overlap,
                "min_coverage": self.min_coverage,
                "min_overlap_tokens": self.min_overlap_tokens,
                "passed": passed,
            }
        )

        if not passed:
            trace.append({"step": "refuse", "reason": "insufficient_evidence"})
            return AgentResult(answer=REFUSAL_TEXT, refused=True, citations=[], trace=trace)

        qualifying = [
            c
            for c in candidates
            if c.coverage >= self.min_coverage and c.overlap >= self.min_overlap_tokens
        ]
        qualifying.sort(key=lambda c: (-c.coverage, -c.overlap, c.hit_idx, c.sent_idx))

        selected: list[_Candidate] = []
        seen_texts: set[str] = set()
        for cand in qualifying:
            key = cand.text.lower()
            if key in seen_texts:
                continue
            seen_texts.add(key)
            selected.append(cand)
            if len(selected) >= self.max_sentences:
                break

        selected.sort(key=lambda c: (c.hit_idx, c.sent_idx))
        composed = " ".join(f"{c.text} [{c.hit_idx}]" for c in selected)
        citations = sorted({c.hit_idx for c in selected})
        trace.append({"step": "compose", "n_sentences": len(selected), "citations": citations})
        return AgentResult(answer=composed, refused=False, citations=citations, trace=trace)
