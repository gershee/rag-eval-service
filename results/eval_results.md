Evaluated against `http://127.0.0.1:8000` via `GET /search` (66 queries, 33 ingested docs, run at 2026-12-04T11:54:16.910457+00:00).

| Strategy | Mode | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Mean Latency (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| fixed | vector | 0.6212 | 0.8030 | 0.5231 | 0.5881 | 64.17 |
| fixed | bm25 | 0.6061 | 0.7424 | 0.4795 | 0.5419 | 41.42 |
| fixed | hybrid | 0.7424 | 0.8333 | 0.5444 | 0.6130 | 155.84 |
| structure | vector | 0.7727 | 0.8485 | 0.4947 | 0.5815 | 141.36 |
| structure | bm25 | 0.5152 | 0.6515 | 0.4035 | 0.4619 | 52.96 |
| structure | hybrid | 0.6515 | 0.8485 | 0.4611 | 0.5532 | 182.49 |
