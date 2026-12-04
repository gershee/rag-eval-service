#!/usr/bin/env python3
"""Build and verify evals/qa.jsonl and evals/spotcheck_sample.md from evals/qa_seed.json.

Every evidence span is verified verbatim against the normalized extracted text of
the referenced document in corpus/MANIFEST.json, and exact (char_start, char_end)
offsets are recorded.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.chunking import chunk_text
from app.extract import extract_document_text

DEFAULT_CORPUS_DIR = Path("corpus")
DEFAULT_SEED_PATH = Path("evals/qa_seed.json")
DEFAULT_QA_PATH = Path("evals/qa.jsonl")
DEFAULT_SPOTCHECK_PATH = Path("evals/spotcheck_sample.md")


def inspect_passages(
    corpus_dir: Path, doc_ids: list[str] | None = None, max_per_doc: int = 3
) -> None:
    """Print representative extracted structure chunks for manual/LLM QA authoring."""
    manifest = json.loads((corpus_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    for entry in manifest:
        doc_id = entry["doc_id"]
        if doc_ids and doc_id not in doc_ids:
            continue
        raw_path = corpus_dir / "raw" / entry["filename"]
        text = extract_document_text(raw_path, entry["format"])
        chunks = chunk_text(text, "structure")
        print(f"=== DOC: {doc_id} ({entry['format']}, {len(chunks)} chunks) ===")
        step = max(1, len(chunks) // max_per_doc)
        picked = chunks[::step][:max_per_doc]
        for ch in picked:
            print(f"--- chunk ordinal={ch.ordinal} [{ch.char_start}:{ch.char_end}] ---")
            print(ch.text)
            print()


def build_qa_dataset(
    *,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    seed_path: Path = DEFAULT_SEED_PATH,
    qa_path: Path = DEFAULT_QA_PATH,
    spotcheck_path: Path = DEFAULT_SPOTCHECK_PATH,
    min_questions: int = 60,
    spotcheck_size: int = 15,
    seed: int = 42,
) -> list[dict]:
    """Verify verbatim evidence spans against corpus docs and emit qa.jsonl + spotcheck."""
    manifest = json.loads((corpus_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    docs_by_id = {entry["doc_id"]: entry for entry in manifest}

    raw_seed = json.loads(seed_path.read_text(encoding="utf-8"))
    if len(raw_seed) < min_questions:
        raise ValueError(f"Expected at least {min_questions} questions, got {len(raw_seed)}")

    extracted_cache: dict[str, str] = {}
    records: list[dict] = []
    seen_ids: set[str] = set()
    seen_questions: set[str] = set()

    for idx, item in enumerate(raw_seed, start=1):
        qid = str(item.get("qid") or f"q{idx:03d}")
        if qid in seen_ids:
            raise ValueError(f"Duplicate qid: {qid}")
        seen_ids.add(qid)

        question = str(item["question"]).strip()
        if question.lower() in seen_questions:
            raise ValueError(f"Duplicate question: {question}")
        seen_questions.add(question.lower())

        doc_id = str(item["doc_id"])
        if doc_id not in docs_by_id:
            raise ValueError(f"{qid}: unknown doc_id {doc_id!r}")

        if doc_id not in extracted_cache:
            entry = docs_by_id[doc_id]
            raw_path = corpus_dir / "raw" / entry["filename"]
            extracted_cache[doc_id] = extract_document_text(raw_path, entry["format"])

        doc_text = extracted_cache[doc_id]
        evidence = str(item["evidence_text"])
        pos = doc_text.find(evidence)
        if pos == -1:
            raise ValueError(
                f"{qid} ({doc_id}): evidence_text was NOT found verbatim in extracted text:\n"
                f"{evidence!r}"
            )

        char_start = pos
        char_end = pos + len(evidence)
        if doc_text[char_start:char_end] != evidence:
            raise AssertionError(f"{qid}: offset slice mismatch")

        records.append(
            {
                "qid": qid,
                "question": question,
                "doc_id": doc_id,
                "evidence_text": evidence,
                "char_start": char_start,
                "char_end": char_end,
                "query_style": item.get("query_style", "paraphrased"),
            }
        )

    qa_path.parent.mkdir(parents=True, exist_ok=True)
    with qa_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    rng = random.Random(seed)
    sample_count = min(spotcheck_size, len(records))
    sample = rng.sample(records, sample_count)

    lines = [
        "# QA Spot-Check Sample (15 Random Question / Verbatim Evidence Pairs)",
        "",
        "Generated automatically by `evals/build_qa.py` (`seed=42`).",
        "**Review status:** LLM-assisted labels; every evidence span is programmatically",
        "verified to exist verbatim in the extracted document text, but **no human has",
        "fully reviewed all pairs yet**.",
        "",
    ]
    for i, rec in enumerate(sample, start=1):
        lines.extend(
            [
                f"## {i}. `{rec['qid']}` ({rec['query_style']})",
                "",
                f"- **Question:** {rec['question']}",
                f"- **Gold Document:** `{rec['doc_id']}` "
                f"(chars `{rec['char_start']}:{rec['char_end']}`)",
                "- **Verbatim Evidence:**",
                f"  > {rec['evidence_text']}",
                "",
            ]
        )

    spotcheck_path.write_text("\n".join(lines), encoding="utf-8")
    print(
        f"Verified {len(records)} QA pairs (100% verbatim match). "
        f"Wrote {qa_path} and {spotcheck_path} ({sample_count} sampled pairs)."
    )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect corpus passages or build verified qa.jsonl."
    )
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--seed-path", type=Path, default=DEFAULT_SEED_PATH)
    parser.add_argument("--qa-path", type=Path, default=DEFAULT_QA_PATH)
    parser.add_argument("--spotcheck-path", type=Path, default=DEFAULT_SPOTCHECK_PATH)
    parser.add_argument("--inspect-passages", action="store_true")
    parser.add_argument("--doc-ids", nargs="*", default=None)
    parser.add_argument("--max-per-doc", type=int, default=3)
    args = parser.parse_args()

    if args.inspect_passages:
        inspect_passages(args.corpus_dir, doc_ids=args.doc_ids, max_per_doc=args.max_per_doc)
    else:
        build_qa_dataset(
            corpus_dir=args.corpus_dir,
            seed_path=args.seed_path,
            qa_path=args.qa_path,
            spotcheck_path=args.spotcheck_path,
        )


if __name__ == "__main__":
    main()
