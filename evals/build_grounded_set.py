"""Build the grounded-generation eval set: evals/grounded_set.jsonl.

- 40 ANSWERABLE questions: deterministic sample (random.Random(7)) of evals/qa.jsonl, keeping
  each question's gold (doc_id, char_start, char_end, evidence_text) span.
- 20 UNANSWERABLE questions (evals/unanswerable.json): hand-written by the coding agent (not a
  domain expert) to sit near the restaurant / food-business domain but outside both corpora
  (NYC DOHMH docs and the 21 CFR scale corpus). Each lists `absent_terms`; the builder extracts
  the full text of both corpora and FAILS if any absent term appears (whole-word,
  case-insensitive), so "unanswerable" is checked mechanically rather than asserted.

Usage: python -m evals.build_grounded_set
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from app.extract import extract_document_text

ROOT = Path(__file__).resolve().parents[1]


def corpus_texts() -> list[str]:
    texts: list[str] = []
    for corpus in ("corpus", "corpus_scale"):
        manifest = json.loads((ROOT / corpus / "MANIFEST.json").read_text(encoding="utf-8"))
        for entry in manifest:
            path = ROOT / corpus / "raw" / entry["filename"]
            texts.append(extract_document_text(path, entry["format"]).lower())
    return texts


def absent_term_hits(terms: list[str], corpus_text: str) -> list[str]:
    """Return the terms that DO occur (whole-word, case-insensitive) in the corpus text."""
    return [t for t in terms if re.search(rf"\b{re.escape(t.lower())}\b", corpus_text)]


def main() -> None:
    qa = [json.loads(x) for x in (ROOT / "evals/qa.jsonl").read_text().splitlines() if x.strip()]
    answerable = sorted(random.Random(7).sample(qa, 40), key=lambda r: r["qid"])
    unanswerable = json.loads((ROOT / "evals/unanswerable.json").read_text(encoding="utf-8"))

    joined = "\n".join(corpus_texts())
    rows: list[dict] = []
    for item in answerable:
        rows.append(
            {
                "qid": item["qid"],
                "question": item["question"],
                "answerable": True,
                "gold": {
                    "doc_id": item["doc_id"],
                    "char_start": item["char_start"],
                    "char_end": item["char_end"],
                    "evidence_text": item["evidence_text"],
                },
            }
        )
    failures = []
    for i, entry in enumerate(unanswerable, start=1):
        hits = absent_term_hits(entry["absent_terms"], joined)
        if hits:
            failures.append((entry["question"], hits))
        rows.append(
            {
                "qid": f"u{i:03d}",
                "question": entry["question"],
                "answerable": False,
                "absent_terms": entry["absent_terms"],
            }
        )
    for q, hits in failures:
        print(f"ABSENT-TERM CHECK FAILED: {q!r} -> {hits}")
    if failures:
        raise SystemExit(1)
    out = ROOT / "evals/grounded_set.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"wrote {len(rows)} rows ({len(answerable)} answerable) to {out}")


if __name__ == "__main__":
    main()
