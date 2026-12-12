# EVAL.md: scale benchmark and grounded-generation eval

Every number in this file comes from a run recorded in `results/` on the hardware stated
next to it. Nothing here was measured on the live Render/Neon deployment unless the section
says "live".

Hardware for all local runs: Intel Core i5-7360U @ 2.30 GHz (2 physical / 4 logical cores),
8 GiB RAM, macOS 13.7.8 (x86_64). Postgres 16.16 + pgvector 1.0.0 in Docker
(`pgvector/pgvector:pg16`) inside a Colima VM with 2 vCPUs / 2 GiB. Embeddings:
`BAAI/bge-small-en-v1.5` (384-d) through fastembed/ONNX on the host, the same backend the live
instance uses. This machine also serves other workloads, so treat latencies as indicative.

## 1. Scale corpus

| Corpus | Source | License | Docs | `fixed` chunks | `structure` chunks |
| --- | --- | --- | ---: | ---: | ---: |
| NYC DOHMH (original) | nyc.gov PDFs + HTML (`corpus/`) | NYC.gov Terms of Use, no explicit open license (see `corpus/README.md`) | 33 | 663 | 865 |
| 21 CFR food-safety parts (new) | eCFR versioner API, point-in-time 2025-12-01 (`corpus_scale/`) | US federal government work, public domain in the US (17 U.S.C. 105) | 25 | 2,318 | 4,168 |
| **Total local index** | | | **58** | **2,981** | **5,033** |

8,014 chunks in total, 5.2x the original 1,528. The 25 parts are 21 CFR Parts 1, 7, 101, 102,
104-108, 110-115, 117, 118, 120, 121, 123, 129-131, 133 and 172 (enforcement, labeling, CGMP,
produce safety, low-acid canning, HACCP for juice and seafood, standards of identity, direct
food additives): 3.13 MB of generated HTML.

Reproduce:

```bash
python scripts/fetch_scale_corpus.py   # 25 parts -> corpus_scale/raw/*.html + MANIFEST.json
docker compose up -d db
bash scripts/ingest_scale.sh           # local DB only; refuses a non-local DATABASE_URL
```

The fetcher converts each part's XML to simple HTML (h2 per subpart, h3 per section, p per
paragraph) so the existing extractor and chunkers apply unchanged, and records SHA-256 of both
the source XML and the generated HTML. eCFR is an editorial compilation, not an official legal
edition of the CFR. Host-side ingest (extract + chunk + embed + insert, both strategies) took
544 s for the NYC corpus (1,528 chunks, mostly PDF) and 1,501 s for the eCFR corpus
(6,486 chunks), i.e. about 3-4 chunks/s on this CPU; embedding dominates.

## 2. Retrieval quality at 5.2x corpus size (same 66 questions)

Same `evals/run_eval.py`, same 66 questions (all gold spans are in the NYC documents), run
against a local API over the 58-doc index (`results/eval_results_scale.md`), compared with the
fastembed-backed 33-doc run (`results/eval_results_cloud.md`). The 6,486 eCFR chunks act as
in-domain distractors (food safety, temperatures, sanitation).

| Strategy | Mode | Recall@10, 33 docs | Recall@10, 58 docs | Recall@5, 33 docs | Recall@5, 58 docs |
| --- | --- | ---: | ---: | ---: | ---: |
| fixed | vector | 0.8030 | 0.8030 | 0.6212 | 0.6212 |
| fixed | bm25 | 0.7424 | 0.7121 | 0.6061 | 0.5909 |
| fixed | hybrid | 0.8333 | 0.7727 | 0.7424 | 0.7121 |
| structure | vector | 0.8485 | 0.8333 | 0.7727 | 0.7727 |
| structure | bm25 | 0.6515 | 0.6364 | 0.5152 | 0.5152 |
| structure | hybrid | 0.8485 | 0.8485 | 0.6515 | 0.6515 |

Reading it: dense retrieval barely moved; BM25 lost 1-2 questions per config; fixed/hybrid lost
4 of 66 at Recall@10 because BM25 now ranks federal passages that share keywords into the fused
list. With 66 questions one question is 0.015, so only the fixed/hybrid drop is more than noise
of one or two items. The latency column in `eval_results_scale.md` is NOT comparable: it was
recorded while a local LLM job was using the CPU.

## 3. pgvector benchmark (`scripts/bench_pgvector.py`)

Method:

- Sizes are prefixes of the `chunks` table by id (NYC corpus first, then eCFR), mixing both
  chunking strategies, copied into a scratch table per size.
- HNSW build time is the wall time of `CREATE INDEX ... USING hnsw (embedding vector_cosine_ops)`
  with pgvector defaults (m=16, ef_construction=64), maintenance_work_mem 64MB.
- Ground truth is exact top-10 by cosine computed in NumPy; a Postgres sequential scan is
  cross-checked against it (agreement 1.0000 at 1,528 and 4,000 vectors and 0.9995 at 8,014;
  the residual is consistent with float ties, not investigated further).
- HNSW runs force the index (`enable_seqscan = off`). Server-side prepared statements are
  disabled in the benchmark client: in a first run, psycopg's automatic prepare cached the
  seq-scan plan from the exact phase and reused it for the "HNSW" phase, which produced
  Recall@10 = 1.0 and HNSW latency equal to exact latency. That run was discarded.
- Queries: the 66 eval questions + 134 eCFR section headings (seed 13) = 200 queries, each run
  3 times per `ef_search` after 20 warm-up queries (600 samples per cell). Latency is client
  wall time for execute + fetch over the Colima port-forward and excludes query embedding.

| Vectors | HNSW build (s) | Index (MB) | Planner picks HNSW unforced | ef_search | Recall@10 vs exact | p50 (ms) | p95 (ms) | p99 (ms) | Exact scan p50 / p95 / p99 (ms) |
| ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,528 | 0.443 | 3.13 | no (seq scan) | 10 | 0.8490 | 1.58 | 2.49 | 5.09 | 2.16 / 2.95 / 4.15 |
| 1,528 | 0.443 | 3.13 | no (seq scan) | 40 | 0.9750 | 1.76 | 2.51 | 3.66 | 2.16 / 2.95 / 4.15 |
| 1,528 | 0.443 | 3.13 | no (seq scan) | 80 | 0.9955 | 1.93 | 2.53 | 3.10 | 2.16 / 2.95 / 4.15 |
| 1,528 | 0.443 | 3.13 | no (seq scan) | 200 | 1.0000 | 2.43 | 3.43 | 5.39 | 2.16 / 2.95 / 4.15 |
| 4,000 | 1.233 | 8.17 | yes | 10 | 0.8930 | 1.75 | 2.76 | 3.67 | 3.33 / 4.75 / 5.87 |
| 4,000 | 1.233 | 8.17 | yes | 40 | 0.9840 | 1.92 | 3.12 | 4.61 | 3.33 / 4.75 / 5.87 |
| 4,000 | 1.233 | 8.17 | yes | 80 | 0.9940 | 2.06 | 2.72 | 3.44 | 3.33 / 4.75 / 5.87 |
| 4,000 | 1.233 | 8.17 | yes | 200 | 0.9990 | 2.64 | 3.36 | 4.32 | 3.33 / 4.75 / 5.87 |
| 8,014 | 2.002 | 16.32 | yes | 10 | 0.9295 | 1.59 | 2.25 | 2.69 | 4.76 / 5.66 / 6.35 |
| 8,014 | 2.002 | 16.32 | yes | 40 | 0.9945 | 1.85 | 2.46 | 3.29 | 4.76 / 5.66 / 6.35 |
| 8,014 | 2.002 | 16.32 | yes | 80 | 0.9975 | 2.16 | 2.96 | 4.56 | 4.76 / 5.66 / 6.35 |
| 8,014 | 2.002 | 16.32 | yes | 200 | 1.0000 | 2.86 | 3.85 | 4.49 | 4.76 / 5.66 / 6.35 |

Query embedding on the host (fastembed ONNX, one query at a time): p50 12.98 ms, p95 21.14 ms.

Reading it:

- At this scale vector search is not the bottleneck. Exact search grows roughly linearly
  (2.2 -> 3.3 -> 4.8 ms p50) while HNSW stays around 2 ms, most of which is the client round
  trip into the VM. Query embedding (~13 ms) costs more than either.
- At `ef_search = 80` (the service's setting) Recall@10 vs exact is 0.994-0.998 at every size.
  `ef_search = 10` loses 7-15% of true neighbours.
- At 1,528 vectors the planner prefers a sequential scan even with the index present, so the
  live 33-doc service (partial indexes of 663 and 865 rows) is very likely doing exact search;
  that is the right choice at that size.
- These sizes are small for an ANN benchmark. The table supports "the service's retrieval
  layer is nowhere near its limits at 8k chunks", not claims about millions of vectors.

## 4. Grounded-generation eval (`evals/run_grounded_eval.py`)

Set (`evals/grounded_set.jsonl`, built by `python -m evals.build_grounded_set`):

- 40 answerable questions: a seeded sample (seed 7) of `evals/qa.jsonl` with their gold
  `(doc_id, char_start, char_end)` evidence spans (LLM-authored, span-verified, not fully
  human-reviewed; see the README limitations).
- 20 unanswerable questions (`evals/unanswerable.json`): written by the coding agent to sit near
  the domain (tax, zoning, labor law, licensing, rents) but outside both corpora. The builder
  extracts the full text of both corpora and fails if any listed key term appears
  (whole-word). That check rejected 14 of the first drafts (e.g. "liquor authority",
  "sick leave", "Open Restaurants" do occur in the NYC documents). Passing it does not prove no
  passage is relevant; it is a mechanical guard, not a human review.

Pipeline: the service's own hybrid retrieval (`app.search.search_hybrid`, structure chunks,
k=3) over the full local index (58 docs, 5,033 structure chunks), the service's own prompt
(`app.generation.build_rag_prompt`, which now asks for the exact refusal sentence
"I can't answer that from the provided documents."), generation, then scoring. Stages write
`results/grounded/*.jsonl` so every score can be re-derived from the saved answers.

Metrics (`evals/grounded_metrics.py`, unit-tested in `tests/test_grounded_metrics.py` and
`tests/test_grounded_harness.py`):

- **Refusal:** an answer is a refusal if it contains the canonical sentence, or is short and
  matches a small set of "the excerpts do not contain..." patterns. Refusal recall is measured
  on the unanswerable questions; false refusal rate on the answerable ones; refusal accuracy
  combines both over all 60.
- **Citations:** `[n]` markers are parsed; a cited chunk is "gold" if it contains the gold
  evidence text or overlaps at least 50% of the gold span (`app.metrics.is_chunk_relevant`, the
  same rule as the retrieval eval). Citation precision = gold citations / all citations
  (micro, over answered answerable questions). Citation recall = share of answered answerable
  questions that cite at least one gold chunk. Because each question has a single gold span,
  a citation to another passage that states the same rule counts as wrong, so precision is a
  lower bound.
- **Faithfulness (lexical proxy, not NLI):** a sentence is supported if at least 70% of its
  content tokens (lowercased, stopwords removed, light plural stripping) occur in the chunks it
  cites (or in all k chunks when it cites none), and every number in the answer must appear in
  that text. This catches invented numbers and off-context sentences; it cannot catch a
  sentence that reuses the context's words to say something false.
- 95% Wilson intervals are reported for every proportion; with 40/20 questions they are wide.

Generators:

- `mock`: a deterministic extractive baseline (copies the context sentence with the highest
  question-token overlap and cites it; refuses below 50% overlap). It exists to exercise the
  harness end to end and to calibrate the metrics (an extractive answer must score 1.0 on
  lexical faithfulness). It is **not a model result**.
- `ollama`: a local Ollama model, temperature 0, seed 0, no paid API. `qwen2.5:1.5b` was
  skipped for the eval run because on this Mac's CPU generation takes ~2-6 min/question
  (382.6 s for one k=5 test question, with prompt processing at single-digit tokens/s; a
  1,057-token test prompt on `qwen2.5:0.5b` took 114.7 s). The recorded run uses
  `qwen2.5:0.5b` (Q4) with k=3 on the 30-question balanced subset (`--every 2`: 20
  answerable, 10 unanswerable; median 132.49 s/question).

Results (`results/grounded_eval_ollama-qwen2.5-0.5b.md`, `results/grounded_eval_mock_subset30.md`,
`results/grounded_eval_mock.md`), retrieval `hybrid`/`structure`, k=3, over 5,033 chunks (58 docs):

| Metric | `qwen2.5:0.5b` (30q subset) | `mock` (30q subset; **not a model**) | `mock` (60q full; **not a model**) |
| --- | ---: | ---: | ---: |
| Median gen time (s/q) | 132.49 | 0.00 | 0.00 |
| Refusal accuracy (all) | 0.5667 (0.39-0.73) | 0.5333 (0.36-0.70) | 0.5167 (0.39-0.64) |
| Refusal recall (unanswerable) | **0.0000** (0.00-0.28) | 0.8000 (0.49-0.94) | 0.9000 (0.70-0.97) |
| False refusal rate (answerable) | 0.1500 (0.05-0.36) | 0.6000 (0.39-0.78) | 0.6750 (0.52-0.80) |
| Gold passage in k contexts | 0.7500 (0.53-0.89) | 0.7500 (0.53-0.89) | 0.5750 (0.42-0.71) |
| Answers with >= 1 valid citation | 0.2353 (0.10-0.47) | 1.0000 (0.68-1.00) | 1.0000 (0.77-1.00) |
| Citation precision | **0.0000** (0.00-0.39) | 0.6250 (0.31-0.86) | 0.3846 (0.18-0.64) |
| Citation recall | **0.0000** (0.00-0.18) | 0.6250 (0.31-0.86) | 0.3846 (0.18-0.64) |
| Citation recall when gold retrieved | **0.0000** (0.00-0.24) | 0.7143 (0.36-0.92) | 0.5556 (0.27-0.81) |
| Sentence support rate (lexical) | 0.9615 (0.81-0.99) | 1.0000 (0.68-1.00) | 1.0000 (0.77-1.00) |
| Fully faithful answers | 0.8462 (0.58-0.96) | 1.0000 (0.68-1.00) | 1.0000 (0.77-1.00) |
| Numbers found in cited text | 0.9412 (0.73-0.99) | 1.0000 (0.68-1.00) | 1.0000 (0.77-1.00) |
| Mean sentence faithfulness | 0.9231 | 1.0000 | 1.0000 |
| Out-of-range citations (total) | 0 | 0 | 0 |

Reading it:

- **`qwen2.5:0.5b` is not usable for grounded Q&A; `/ask` stays off.** On the 30-question
  balanced subset it refused **0/10** unanswerable questions (refusal recall 0.0000) and
  instead invented answers — for example stating a "$400" USPTO trademark registration fee
  (`u017`), an "8%" NYC meal sales tax (`u001`), and a "$350 to $400 per year" Con Edison
  electricity rate (`u019`).
- **Citation precision and recall are both 0.0000.** Only 23.5% of answered answerable
  questions included any `[n]` citation (`q026`, `q035`, `q042`, `q048`), and none cited the
  gold chunk even though retrieval put the gold chunk in the top 3 for 75% of the subset.
- **High lexical faithfulness (0.9231) does not mean the answers are trustworthy.**
  Faithfulness is scored only on answered answerable questions (not unanswerable ones), and
  when an answer omits citations the scorer checks against all `k` retrieved chunks — so
  copying words from context without citing passes the lexical check while failing both
  refusal and citation.
- **`mock` (not a model)** calibrates the harness: it hits 1.0000 on lexical faithfulness and
  citation validity as designed, and 0.6250 / 0.3846 citation precision on the 30q / 60q sets,
  while rejecting 60-67.5% of answerable questions due to its simple 50% token-overlap gate.
- **`qwen2.5:1.5b` was skipped** because 2-6 min/question on this CPU makes even a 30-question
  run impractical locally; keeping `POST /ask` disabled (`GENERATION_PROVIDER=none`) is the
  right call until a stronger, faster model is evaluated.

## 5. Live GET latency (Render Free + Neon Free)

`scripts/bench_live_get.py`, 2026-12-11 07:31 UTC: 200 sequential GETs at 1 request/s from a
residential connection in New York, GET only (`/health`, `/search`), 0 non-200 responses
(`results/live_get_latency.md`).

| Endpoint | n | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) | server-side p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GET /health | 50 | 126.8 | 219.2 | 235.1 | 235.1 | n/a |
| GET /search mode=bm25 | 30 | 136.0 | 244.7 | 250.9 | 250.9 | 82.9 / 93.3 |
| GET /search mode=hybrid | 90 | 1171.3 | 1821.7 | 4038.6 | 4038.6 | 1033.6 / 1737.7 |
| GET /search mode=vector | 30 | 1152.5 | 1674.5 | 1846.2 | 1846.2 | 1019.9 / 1578.8 |

- **Cold start was not measured in this run.** The first request took 224 ms, so the instance
  was already awake. The only cold-start sample remains the 22.6 s one in the README.
- p99 with n=30-90 is essentially the slowest one or two requests.
- Vector and hybrid cost ~1 s server-side on the free instance (query embedding on a fraction
  of a CPU); locally the same embedding takes ~13 ms. The vector search itself is a few ms
  (section 3), so the free-tier CPU, not pgvector, sets live latency.
