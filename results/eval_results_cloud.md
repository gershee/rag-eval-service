Evaluated against `https://rag-eval-service.onrender.com` via `GET /search` (66 queries, 33 ingested docs, run at 2026-12-04T13:25:16.009459+00:00).

| Strategy | Mode | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Mean Latency (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| fixed | vector | 0.6212 | 0.8030 | 0.5231 | 0.5881 | 1218.44 |
| fixed | bm25 | 0.6061 | 0.7424 | 0.4795 | 0.5419 | 80.68 |
| fixed | hybrid | 0.7424 | 0.8333 | 0.5444 | 0.6130 | 1261.40 |
| structure | vector | 0.7727 | 0.8485 | 0.4947 | 0.5815 | 1146.03 |
| structure | bm25 | 0.5152 | 0.6515 | 0.4035 | 0.4619 | 82.85 |
| structure | hybrid | 0.6515 | 0.8485 | 0.4611 | 0.5532 | 1173.89 |
