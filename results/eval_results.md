Evaluated against `http://127.0.0.1:8000` via `GET /search` (66 queries, 33 ingested docs, run at 2026-12-04T12:18:56.190838+00:00).

| Strategy | Mode | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Mean Latency (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| fixed | vector | 0.6212 | 0.8030 | 0.5231 | 0.5881 | 72.66 |
| fixed | bm25 | 0.6061 | 0.7424 | 0.4795 | 0.5419 | 43.22 |
| fixed | hybrid | 0.7424 | 0.8333 | 0.5520 | 0.6186 | 151.29 |
| structure | vector | 0.7727 | 0.8485 | 0.4947 | 0.5815 | 81.77 |
| structure | bm25 | 0.5152 | 0.6515 | 0.4035 | 0.4619 | 55.27 |
| structure | hybrid | 0.6515 | 0.8485 | 0.4533 | 0.5474 | 157.43 |
