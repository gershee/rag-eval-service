"""Unit tests for fixed-token and structure-aware chunkers."""

from __future__ import annotations

import pytest

from app.chunking import chunk_fixed, chunk_structure, chunk_text


def test_chunk_fixed_overlap_and_exact_offsets() -> None:
    words = [f"tok{i}" for i in range(12)]
    text = " ".join(words)
    chunks = chunk_fixed(text, max_tokens=5, overlap_tokens=2)

    # Step = 5 - 2 = 3: [0:5], [3:8], [6:11], [9:12]
    assert len(chunks) == 4
    assert [c.ordinal for c in chunks] == [0, 1, 2, 3]
    assert chunks[0].text == "tok0 tok1 tok2 tok3 tok4"
    assert chunks[1].text == "tok3 tok4 tok5 tok6 tok7"
    assert chunks[2].text == "tok6 tok7 tok8 tok9 tok10"
    assert chunks[3].text == "tok9 tok10 tok11"

    for c in chunks:
        assert text[c.char_start : c.char_end] == c.text


def test_chunk_fixed_empty_and_validation() -> None:
    assert chunk_fixed("", max_tokens=10, overlap_tokens=2) == []
    assert chunk_fixed("   \n\t ", max_tokens=10, overlap_tokens=2) == []
    with pytest.raises(ValueError):
        chunk_fixed("hello world", max_tokens=0, overlap_tokens=0)
    with pytest.raises(ValueError):
        chunk_fixed("hello world", max_tokens=5, overlap_tokens=5)


def test_chunk_structure_headings_merge_and_cap() -> None:
    sec1 = "## Section 1\n\n" + ("Food safety requires keeping cold food below 41 F. " * 6).strip()
    sec2 = "## Section 2\n\n" + ("Hot food must stay at or above 140 F at all times. " * 6).strip()
    tiny_tail = "Short note."
    text = f"{sec1}\n\n{sec2}\n\n{tiny_tail}"

    chunks = chunk_structure(text, min_chars=100, target_chars=350, max_chars=500)
    assert len(chunks) >= 2
    for c in chunks:
        assert len(c.text) <= 500
        assert text[c.char_start : c.char_end] == c.text
    # Section 2 should begin a new chunk rather than merging into Section 1
    assert any(c.text.startswith("## Section 2") for c in chunks)


def test_chunk_structure_splits_oversized_paragraph() -> None:
    long_para = " ".join(f"Sentence number {i} ends here." for i in range(40))
    chunks = chunk_structure(long_para, min_chars=50, target_chars=180, max_chars=240)
    assert len(chunks) >= 4
    for c in chunks:
        assert len(c.text) <= 240
        assert long_para[c.char_start : c.char_end] == c.text


def test_chunk_text_unknown_strategy_raises() -> None:
    with pytest.raises(ValueError, match="Unknown chunking strategy"):
        chunk_text("some text", strategy="invalid")
