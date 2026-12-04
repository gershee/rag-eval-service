"""Fixed-size token window and structure-aware document chunkers."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.config import Settings

_TOKEN_RE = re.compile(r"\S+")
_BLOCK_SEP_RE = re.compile(r"\n\n+")
_SENTENCE_SEP_RE = re.compile(r"(?<=[.!?])\s+")

_HEADING_PREFIXES = (
    "## ",
    "§",
    "Section ",
    "SECTION ",
    "Article ",
    "ARTICLE ",
    "PART ",
    "CHAPTER ",
    "Lesson ",
    "LESSON ",
    "Q:",
)


@dataclass(frozen=True)
class Chunk:
    """A single chunk slice with exact character offsets into the normalized document text."""

    ordinal: int
    text: str
    char_start: int
    char_end: int


def chunk_fixed(
    text: str,
    max_tokens: int = 256,
    overlap_tokens: int = 48,
) -> list[Chunk]:
    """Chunk text using a fixed-size whitespace-token sliding window with overlap."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be > 0")
    if overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must satisfy 0 <= overlap_tokens < max_tokens")
    if not text or not text.strip():
        return []

    tokens = list(_TOKEN_RE.finditer(text))
    if not tokens:
        return []

    step = max_tokens - overlap_tokens
    chunks: list[Chunk] = []
    start_idx = 0
    while start_idx < len(tokens):
        end_idx = min(start_idx + max_tokens, len(tokens))
        char_start = tokens[start_idx].start()
        char_end = tokens[end_idx - 1].end()
        chunks.append(
            Chunk(
                ordinal=len(chunks),
                text=text[char_start:char_end],
                char_start=char_start,
                char_end=char_end,
            )
        )
        if end_idx == len(tokens):
            break
        start_idx += step
    return chunks


def _is_heading(block_text: str) -> bool:
    first_line = block_text.split("\n", 1)[0].strip()
    if not first_line:
        return False
    if first_line.startswith(_HEADING_PREFIXES):
        return True
    if len(first_line) <= 90:
        alpha = [c for c in first_line if c.isalpha()]
        if len(alpha) >= 4 and sum(1 for c in alpha if c.isupper()) / len(alpha) >= 0.8:
            return True
    return False


def _split_spans_by_regex(
    text: str,
    start: int,
    end: int,
    sep_re: re.Pattern[str],
) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    cursor = start
    for m in sep_re.finditer(text, start, end):
        seg_start = cursor
        seg_end = m.start()
        while seg_start < seg_end and text[seg_start].isspace():
            seg_start += 1
        while seg_end > seg_start and text[seg_end - 1].isspace():
            seg_end -= 1
        if seg_start < seg_end:
            spans.append((seg_start, seg_end))
        cursor = m.end()
    seg_start = cursor
    seg_end = end
    while seg_start < seg_end and text[seg_start].isspace():
        seg_start += 1
    while seg_end > seg_start and text[seg_end - 1].isspace():
        seg_end -= 1
    if seg_start < seg_end:
        spans.append((seg_start, seg_end))
    return spans


def _split_oversized_block(
    text: str,
    start: int,
    end: int,
    max_chars: int,
) -> list[tuple[int, int]]:
    if end - start <= max_chars:
        return [(start, end)]

    # Try sentence boundaries, then single newlines, then whitespace tokens.
    for sep_re in (_SENTENCE_SEP_RE, re.compile(r"\n+"), re.compile(r"\s+")):
        pieces = _split_spans_by_regex(text, start, end, sep_re)
        if len(pieces) <= 1:
            continue
        merged: list[tuple[int, int]] = []
        cur_s, cur_e = pieces[0]
        for p_s, p_e in pieces[1:]:
            if p_e - cur_s <= max_chars:
                cur_e = p_e
            else:
                if cur_e - cur_s > max_chars:
                    merged.extend(_split_oversized_block(text, cur_s, cur_e, max_chars))
                else:
                    merged.append((cur_s, cur_e))
                cur_s, cur_e = p_s, p_e
        if cur_e - cur_s > max_chars:
            merged.extend(_split_oversized_block(text, cur_s, cur_e, max_chars))
        else:
            merged.append((cur_s, cur_e))
        return merged

    # Hard character slice fallback for unbroken tokens exceeding max_chars.
    out: list[tuple[int, int]] = []
    pos = start
    while pos < end:
        nxt = min(pos + max_chars, end)
        out.append((pos, nxt))
        pos = nxt
    return out


def chunk_structure(
    text: str,
    min_chars: int = 250,
    target_chars: int = 900,
    max_chars: int = 1400,
) -> list[Chunk]:
    """Chunk text along heading and paragraph boundaries, merging small blocks and capping size."""
    if min_chars <= 0 or target_chars <= 0 or max_chars <= 0:
        raise ValueError("min_chars, target_chars, and max_chars must be > 0")
    if not (min_chars <= target_chars <= max_chars):
        raise ValueError("min_chars <= target_chars <= max_chars must hold")
    if not text or not text.strip():
        return []

    raw_blocks = _split_spans_by_regex(text, 0, len(text), _BLOCK_SEP_RE)
    blocks: list[tuple[int, int, bool]] = []
    for b_start, b_end in raw_blocks:
        heading = _is_heading(text[b_start:b_end])
        for s_start, s_end in _split_oversized_block(text, b_start, b_end, max_chars):
            blocks.append((s_start, s_end, heading and s_start == b_start))

    if not blocks:
        return []

    spans: list[tuple[int, int]] = []
    cur_start, cur_end, _ = blocks[0]
    for blk_start, blk_end, blk_is_heading in blocks[1:]:
        cur_len = cur_end - cur_start
        combined_len = blk_end - cur_start

        should_flush = False
        if blk_is_heading and cur_len >= min_chars:
            should_flush = True
        elif combined_len > max_chars:
            should_flush = True
        elif combined_len > target_chars and cur_len >= min_chars:
            should_flush = True

        if should_flush:
            spans.append((cur_start, cur_end))
            cur_start, cur_end = blk_start, blk_end
        else:
            cur_end = blk_end
    spans.append((cur_start, cur_end))

    # Merge a trailing undersized chunk into the preceding chunk when within max_chars.
    if len(spans) >= 2:
        last_start, last_end = spans[-1]
        prev_start, _ = spans[-2]
        if (last_end - last_start) < min_chars and (last_end - prev_start) <= max_chars:
            spans[-2] = (prev_start, last_end)
            spans.pop()

    return [
        Chunk(
            ordinal=idx,
            text=text[s:e],
            char_start=s,
            char_end=e,
        )
        for idx, (s, e) in enumerate(spans)
    ]


def chunk_text(text: str, strategy: str, settings: Settings | None = None) -> list[Chunk]:
    """Dispatch chunking by strategy name ('fixed' or 'structure')."""
    cfg = settings or Settings()
    if strategy == "fixed":
        return chunk_fixed(
            text,
            max_tokens=cfg.fixed_chunk_tokens,
            overlap_tokens=cfg.fixed_chunk_overlap,
        )
    if strategy == "structure":
        return chunk_structure(
            text,
            min_chars=cfg.structure_min_chars,
            target_chars=cfg.structure_target_chars,
            max_chars=cfg.structure_max_chars,
        )
    raise ValueError(f"Unknown chunking strategy: {strategy!r}")
