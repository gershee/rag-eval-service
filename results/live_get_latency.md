Live GET latency probe at 2026-12-11T07:31:35.413907+00:00 against https://rag-eval-service.onrender.com (single sequential httpx client (keep-alive), New York residential network, 1.0s pause between requests, 0 non-200 responses).

First request (GET /health) took 224.4 ms.

| Endpoint | n | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) | server p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GET /health | 50 | 126.8 | 219.2 | 235.1 | 235.1 | n/a |
| GET /search mode=bm25 | 30 | 136.0 | 244.7 | 250.9 | 250.9 | 82.9 / 93.3 |
| GET /search mode=hybrid | 90 | 1171.3 | 1821.7 | 4038.6 | 4038.6 | 1033.6 / 1737.7 |
| GET /search mode=vector | 30 | 1152.5 | 1674.5 | 1846.2 | 1846.2 | 1019.9 / 1578.8 |
