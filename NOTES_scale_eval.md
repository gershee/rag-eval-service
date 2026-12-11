# NOTES: scale-eval branch

Status: IN PROGRESS (skeleton written first so an interrupted run still leaves a report)

Branch: `scale-eval` (cut from `front-door`, which is itself unmerged; local only, not pushed)

## Plan
1. Scale corpus: add a second public corpus (US eCFR Title 21 food-safety parts, public domain) with a reproducible fetch script.
2. pgvector benchmark at 3 corpus sizes: HNSW build time, Recall@10 vs exact, p50/p95/p99 DB query latency.
3. Offline grounded-generation eval: citation precision/recall, lexical faithfulness, refusal accuracy (local ollama model, no paid API).
4. Optional: low-rate warm latency against live public GET endpoints.

## Results
(filled in as runs complete)
