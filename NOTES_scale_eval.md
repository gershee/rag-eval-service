# NOTES: scale-eval branch

Status: DONE (all benchmarks, grounded eval on 30-question balanced subset with qwen2.5:0.5b,
docs/EVAL.md, README.md, ruff, and unit tests complete; qwen2.5:1.5b skipped at 2-6 min/question
on CPU; POST /ask stays off after 0.5b refused 0/10 unanswerables and scored 0.0 citation precision)

Branch: `scale-eval`, cut from `front-door` (itself unmerged). Local commits only, nothing
pushed or deployed. Full method + tables: `docs/EVAL.md`.

Hardware for every local number: Intel i5-7360U (2C/4T), 8 GiB, macOS 13.7.8; Postgres 16.16 +
pgvector 1.0.0 in Colima (2 vCPU / 2 GiB); fastembed ONNX bge-small on host.

## Results (all from runs in this session)

1. Scale corpus: 25 parts of 21 CFR from eCFR (point-in-time 2025-12-01, public domain,
   17 U.S.C. 105) -> 58 docs / 8,014 chunks total (2,981 fixed + 5,033 structure), 5.2x the
   original 1,528. Reproducible: `make fetch-scale ingest-scale`. Ingest 544 s (NYC) + 1,501 s
   (eCFR).
2. Retrieval eval at 58 docs, same 66 questions (results/eval_results_scale.md) vs 33-doc
   fastembed run: structure/hybrid R@10 0.8485 -> 0.8485; structure/vector 0.8485 -> 0.8333;
   fixed/hybrid 0.8333 -> 0.7727; fixed/vector unchanged 0.8030.
3. pgvector (results/bench_pgvector.md), sizes 1,528 / 4,000 / 8,014: HNSW build 0.443 /
   1.233 / 2.002 s; ef_search=80 Recall@10 vs exact 0.9955 / 0.9940 / 0.9975, p50 1.93 / 2.06 /
   2.16 ms, p99 3.10 / 3.44 / 4.56 ms; exact scan p50 2.16 / 3.33 / 4.76 ms. Planner picks a
   seq scan at 1,528 rows (so the live 33-doc service likely runs exact search).
   Caught and fixed a benchmark bug: psycopg auto-prepare cached the seq-scan plan, making the
   first "HNSW" run report recall 1.0 / exact latency. Discarded; prepare disabled.
4. Grounded eval harness: 60 questions (40 answerable w/ gold spans, 20 unanswerable checked
   absent from both corpora by whole-word term search; 14 first drafts failed that check).
   Metrics: citation precision/recall, lexical faithfulness (70% content-token support +
   numbers), refusal accuracy, Wilson CIs. Mock extractive baseline (harness check, not a
   model): results/grounded_eval_mock.md (60q) and results/grounded_eval_mock_subset30.md (30q).
   Ollama `qwen2.5:0.5b` (30q subset, median 132.49 s/q; `qwen2.5:1.5b` skipped at 2-6 min/q):
   refused 0/10 unanswerable questions, citation precision/recall 0.0000, invented answers
   (e.g. a "$400" USPTO fee) -> `/ask` stays off (`results/grounded_eval_ollama-qwen2.5-0.5b.md`).
5. Live GET probe (results/live_get_latency.md), 200 GETs at 1/s, 0 errors: instance already
   warm (first request 224 ms) so NO cold start measured; hybrid p50/p95 1171/1822 ms, bm25
   136/245 ms, /health 127/219 ms.

## Code changes
- New: scripts/fetch_scale_corpus.py, scripts/ingest_scale.sh, scripts/bench_pgvector.py,
  scripts/bench_live_get.py, evals/grounded_metrics.py (written by agy, reviewed),
  evals/build_grounded_set.py, evals/unanswerable.json, evals/grounded_set.jsonl,
  evals/run_grounded_eval.py, tests/test_grounded_metrics.py, tests/test_grounded_harness.py,
  corpus_scale/ (README, MANIFEST, 25 HTML files), docs/EVAL.md, results/*.
- Changed: app/generation.py prompt now asks for an exact refusal sentence (affects /ask only
  when generation is enabled; live /ask stays 501). Makefile targets, README section,
  .gitignore (docs/* except EVAL.md, xml cache).

## Needs Gersh's go
- Merge front-door, then scale-eval (or rebase). Push to GitHub.
- Deploying the bigger corpus to Neon is optional and NOT done: Neon Free storage cap; the
  current corpus uses ~19 MB, 8k chunks would be roughly 5x. Measure before deciding.
- Redeploy Render only if the prompt change or new docs should go live (not needed for the
  eval results to be valid).
