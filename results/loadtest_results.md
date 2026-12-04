k6 load test against `GET /search` (`mode=hybrid`, `strategy=structure`, `k=10`, 10s warmup + 30s per VU level, run at 2026-12-04T11:59:10.262286+00:00).

| VUs | Requests | QPS | p50 (ms) | p95 (ms) | p99 (ms) | Error Rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 29 | 0.93 | 1114.09 | 1573.76 | 1614.36 | 0.000% |
| 4 | 217 | 7.15 | 512.93 | 854.02 | 1296.25 | 0.000% |
| 8 | 197 | 6.34 | 1087.01 | 2114.15 | 2670.47 | 0.000% |
