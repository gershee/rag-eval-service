# Load test run history (local benchmark)

Two back-to-back `make loadtest` runs on 2026-12-04, same stack and data, single k6 container at a time. The host was shared with other workloads (macOS load average 12-42 during the runs), which explains the run-to-run spread. README shows run B.

## Run A

k6 load test against `GET /search` (`mode=hybrid`, `strategy=structure`, `k=10`, 10s warmup + 30s per VU level, run at 2026-12-04T12:18:10.296180+00:00).

| VUs | Requests | QPS | p50 (ms) | p95 (ms) | p99 (ms) | Error Rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 115 | 3.84 | 167.12 | 691.11 | 1368.25 | 0.000% |
| 4 | 416 | 13.78 | 282.29 | 390.77 | 459.05 | 0.000% |
| 8 | 269 | 8.88 | 594.16 | 1152.66 | 9356.49 | 0.000% |

## Run B

k6 load test against `GET /search` (`mode=hybrid`, `strategy=structure`, `k=10`, 10s warmup + 30s per VU level, run at 2026-12-04T12:21:13.435807+00:00).

| VUs | Requests | QPS | p50 (ms) | p95 (ms) | p99 (ms) | Error Rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 233 | 7.76 | 101.44 | 288.63 | 543.77 | 0.000% |
| 4 | 374 | 12.34 | 289.99 | 523.31 | 646.61 | 0.000% |
| 8 | 264 | 8.67 | 809.23 | 1654.63 | 1912.34 | 0.000% |
