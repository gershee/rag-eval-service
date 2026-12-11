# EVAL.md: scale benchmark and grounded-generation eval

Every number in this file comes from a run recorded in `results/` on the hardware stated
next to it. Nothing here was measured on the live Render/Neon deployment unless the section
says "live".

## 1. Scale corpus

| Corpus | Source | License | Docs | `fixed` chunks | `structure` chunks |
| --- | --- | --- | ---: | ---: | ---: |
| NYC DOHMH (original) | nyc.gov PDFs + HTML (`corpus/`) | NYC.gov Terms of Use, no explicit open license (see `corpus/README.md`) | 33 | 663 | 865 |
| 21 CFR food-safety parts (new) | eCFR versioner API, point-in-time 2025-12-01 (`corpus_scale/`) | US federal government work, public domain in the US (17 U.S.C. 105) | SCALE_DOCS | SCALE_FIXED | SCALE_STRUCT |

Reproduce: `python scripts/fetch_scale_corpus.py` (downloads 25 parts, converts XML to simple
HTML, records SHA-256 of source XML and output HTML in `corpus_scale/MANIFEST.json`), then
`bash scripts/ingest_scale.sh` (local DB only; the script refuses a non-local `DATABASE_URL`).
eCFR is an editorial compilation, not an official legal edition of the CFR.

INGEST_NOTE

## 2. pgvector benchmark (`scripts/bench_pgvector.py`)

Method:

- Sizes are prefixes of the `chunks` table by id (NYC corpus first, then eCFR), mixing both
  chunking strategies, copied into a scratch table per size.
- HNSW build time is the wall time of `CREATE INDEX ... USING hnsw (embedding vector_cosine_ops)`
  with pgvector defaults (m=16, ef_construction=64).
- Ground truth is exact top-10 by cosine computed in NumPy; a Postgres sequential scan is
  cross-checked against it (`pg_exact_vs_numpy_recall` in the JSON).
- Queries: the 66 eval questions + 134 eCFR section headings (seed 13) = 200 queries, each run
  3 times per `ef_search` after 20 warm-up queries. Latency is client wall time for
  execute + fetch over the Colima port-forward and excludes query embedding (reported separately).

BENCH_TABLE

## 3. Grounded-generation eval (`evals/run_grounded_eval.py`)

Set (`evals/grounded_set.jsonl`, built by `python -m evals.build_grounded_set`):

- 40 answerable questions: a seeded sample of `evals/qa.jsonl` with their gold
  `(doc_id, char_start, char_end)` evidence spans (LLM-authored, span-verified, not fully
  human-reviewed; see the README limitations).
- 20 unanswerable questions (`evals/unanswerable.json`): written by the coding agent to sit near
  the domain (tax, zoning, labor law, licensing) but outside both corpora. The builder extracts
  the full text of both corpora and fails if any listed key term appears (whole-word), which
  rejected 14 of the first drafts. Passing that check does not prove that no passage is
  relevant; it is a mechanical guard, not a human review.

Pipeline: the service's own hybrid retrieval (`app.search.search_hybrid`, structure chunks,
k=5) over the full local index (NYC + eCFR), the service's own prompt
(`app.generation.build_rag_prompt`, which now asks for the exact refusal sentence
"I can't answer that from the provided documents."), then generation, then scoring.

Metrics (`evals/grounded_metrics.py`, unit-tested in `tests/test_grounded_metrics.py`):

- **Refusal:** an answer is a refusal if it contains the canonical sentence, or is short and
  matches a small set of "the excerpts do not contain..." patterns. Refusal recall is measured
  on the unanswerable questions; false refusal rate on the answerable ones; refusal accuracy is
  both combined.
- **Citations:** `[n]` markers are parsed; a cited chunk is "gold" if it contains the gold
  evidence text or overlaps at least 50% of the gold span (`app.metrics.is_chunk_relevant`, the
  same rule as the retrieval eval). Citation precision = gold citations / all citations
  (micro, over answered answerable questions). Citation recall = share of answered answerable
  questions that cite at least one gold chunk. Because each question has a single gold span,
  a citation to a different document that states the same rule counts as wrong, so precision
  is a lower bound.
- **Faithfulness (lexical proxy, not NLI):** each answer sentence is supported if at least 70%
  of its content tokens (lowercased, stopwords removed, light plural stripping) occur in the
  chunks it cites (or in all k chunks when it cites none). Every number in the answer must also
  appear in that text. This catches invented numbers and off-context sentences; it cannot catch
  a sentence that reuses the context's words to say something false.
- 95% Wilson intervals are reported for every proportion; with 40/20 questions they are wide.

GROUNDED_TABLE

## 4. Live GET latency (Render Free + Neon Free)

LIVE_TABLE
