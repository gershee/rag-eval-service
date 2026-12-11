# NOTES: scale-eval branch

Status: IN PROGRESS (ingest of the scale corpus running; bench + grounded eval pending)

Branch: `scale-eval` (cut from `front-door`, which is itself unmerged; local only, not pushed)

## Done so far
- `scripts/fetch_scale_corpus.py`: 25 parts of 21 CFR (FDA food safety/labeling), eCFR
  point-in-time 2025-12-01, public domain (17 U.S.C. 105). 3.13 MB HTML in `corpus_scale/`.
- `scripts/ingest_scale.sh`: local-only ingest (refuses non-local DATABASE_URL), fastembed.
  NYC corpus (1,528 chunks) took 544 s on this Mac.
- `scripts/bench_pgvector.py`, `evals/grounded_metrics.py` (+22 tests, written by agy),
  `evals/build_grounded_set.py` + `evals/unanswerable.json` (60-question set),
  `evals/run_grounded_eval.py` (+6 harness tests). 54/54 unit tests green, ruff clean.
- Live GET probe (`scripts/bench_live_get.py`, 200 GETs at 1/s, 0 errors), 2026-12-11 07:31 UTC:
  first request 224 ms, i.e. the instance was ALREADY WARM, so no cold start was measured in
  this run. Warm p50/p95: /health 127/219 ms, bm25 136/245 ms, hybrid 1171/1822 ms
  (p99 4039 ms, n=90), vector 1153/1675 ms. See `results/live_get_latency.md`.

## Results
(filled in as runs complete)
