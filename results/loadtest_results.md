k6 load test against `GET /search` (`mode=hybrid`, `strategy=structure`, `k=10`, 10s warmup + 30s per VU level, run at 2026-12-04T12:21:13.435807+00:00).

| VUs | Requests | QPS | p50 (ms) | p95 (ms) | p99 (ms) | Error Rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 233 | 7.76 | 101.44 | 288.63 | 543.77 | 0.000% |
| 4 | 374 | 12.34 | 289.99 | 523.31 | 646.61 | 0.000% |
| 8 | 264 | 8.67 | 809.23 | 1654.63 | 1912.34 | 0.000% |
