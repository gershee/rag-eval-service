k6 load test against `GET /search` (`mode=hybrid`, `strategy=structure`, `k=10`, 10s warmup + 30s per VU level, run at 2026-12-04T12:14:15.760423+00:00).

| VUs | Requests | QPS | p50 (ms) | p95 (ms) | p99 (ms) | Error Rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 117 | 3.90 | 221.80 | 416.78 | 601.00 | 0.000% |
| 4 | 173 | 5.66 | 651.36 | 1114.28 | 1594.02 | 0.000% |
| 8 | 277 | 9.16 | 867.38 | 1417.25 | 2094.18 | 0.000% |
