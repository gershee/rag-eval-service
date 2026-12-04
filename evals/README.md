# Retrieval Evaluation Dataset & Methodology

## Overview

- **Questions:** 66 labeled questions in [qa.jsonl](qa.jsonl), derived from [qa_seed.json](qa_seed.json) by [build_qa.py](build_qa.py).
- **Coverage:** Spans 29 distinct NYC DOHMH PDF and HTML documents in `corpus/MANIFEST.json`, including 29 questions on the first 5 core documents used in the CI `CORPUS_LIMIT=5` smoke evaluation.
- **Query styles:** Mix of paraphrased natural-language operator questions (`paraphrased`) and direct regulatory questions (`direct`) so lexical matching (BM25 / `ts_rank_cd`) is not trivially favored over semantic vector search.

## Provenance & Human Review Status

- **LLM-assisted labeling:** The question/evidence pairs were authored by an LLM reading real extracted passages from `corpus/raw/`.
- **Programmatic verbatim verification:** `evals/build_qa.py` extracts each source document with `app.extract.extract_document_text` and verifies that every `evidence_text` span occurs **verbatim** in the normalized document text, recording exact `(char_start, char_end)` offsets.
- **Human review status:** **No human has fully reviewed all 66 question/evidence pairs yet.** A reproducible 15-pair random sample (`seed=42`) is written to [spotcheck_sample.md](spotcheck_sample.md) for manual inspection.

## Span-Overlap Relevance Across Chunking Strategies

Because `fixed` (256-token sliding window) and `structure` (heading/paragraph-aware blocks) produce different chunk boundaries, ground truth cannot be tied to a specific chunk ID. Instead:

1. Gold truth is defined at the `(doc_id, char_start, char_end, evidence_text)` level.
2. During evaluation (`evals/run_eval.py` via `app.metrics.is_chunk_relevant`), a retrieved chunk is marked relevant if `chunk.doc_id == gold.doc_id` AND either:
   - `gold.evidence_text` appears verbatim inside `chunk.text`, or
   - `[chunk.char_start, chunk.char_end)` overlaps `[gold.char_start, gold.char_end)` by at least **50%** of the gold span length.
3. Because overlapping `fixed` windows could match the same gold span twice in top-10, `run_eval.py` credits at most one matching hit per query so Recall@k and nDCG@k remain bounded in `[0, 1]` and directly comparable across strategies.

## Metrics & Execution

`make eval` runs `evals/run_eval.py` **via the live FastAPI endpoint (`GET /search`)** against the running Docker Compose stack for all 6 `(strategy, mode)` combinations (`{fixed, structure} x {vector, bm25, hybrid}`), computing:

- **Recall@5** and **Recall@10**
- **MRR@10** (Mean Reciprocal Rank)
- **nDCG@10** (binary relevance)
- **Mean query latency (ms)** (as measured by `GET /search`)
