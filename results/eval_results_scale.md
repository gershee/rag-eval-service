Evaluated against `http://127.0.0.1:8010` via `GET /search` (66 queries, 58 ingested docs, run at 2026-12-11T08:36:23.674724+00:00).

| Strategy | Mode | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Mean Latency (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| fixed | vector | 0.6212 | 0.8030 | 0.5215 | 0.5866 | 44.06 |
| fixed | bm25 | 0.5909 | 0.7121 | 0.4432 | 0.5071 | 191.10 |
| fixed | hybrid | 0.7121 | 0.7727 | 0.5257 | 0.5845 | 263.45 |
| structure | vector | 0.7727 | 0.8333 | 0.4819 | 0.5685 | 47.16 |
| structure | bm25 | 0.5152 | 0.6364 | 0.3884 | 0.4468 | 276.73 |
| structure | hybrid | 0.6515 | 0.8485 | 0.4499 | 0.5439 | 329.06 |
