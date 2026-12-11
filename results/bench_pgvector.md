pgvector benchmark, run at 2026-12-11T08:14:22.887363+00:00 (PostgreSQL 16.16 (Debian 16.16-1.pgdg13+1) on x86_64-pc-linux-gnu, pgvector 1.0.0, HNSW m=16, ef_construction=64 (pgvector defaults), maintenance_work_mem 64MB).

Hardware: Intel(R) Core(TM) i5-7360U CPU @ 2.30GHz (2 physical / 4 logical), 8.0 GiB RAM, macOS 13.7.8 (x86_64); Postgres in Docker (Colima VM: 2 CPUs, 2062786560 bytes). Latency is client wall time (execute + fetch over the VM port-forward), excludes query embedding. 200 queries x 3 repeats per cell.

| Vectors | HNSW build (s) | Index (MB) | Planner uses HNSW by default | ef_search | Recall@10 vs exact | p50 (ms) | p95 (ms) | p99 (ms) | Exact p50 / p95 / p99 (ms) |
| ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,528 | 0.443 | 3.13 | no (seq scan) | 10 | 0.8490 | 1.58 | 2.49 | 5.09 | 2.16 / 2.95 / 4.15 |
| 1,528 | 0.443 | 3.13 | no (seq scan) | 40 | 0.9750 | 1.76 | 2.51 | 3.66 | 2.16 / 2.95 / 4.15 |
| 1,528 | 0.443 | 3.13 | no (seq scan) | 80 | 0.9955 | 1.93 | 2.53 | 3.1 | 2.16 / 2.95 / 4.15 |
| 1,528 | 0.443 | 3.13 | no (seq scan) | 200 | 1.0000 | 2.43 | 3.43 | 5.39 | 2.16 / 2.95 / 4.15 |
| 4,000 | 1.233 | 8.17 | yes | 10 | 0.8930 | 1.75 | 2.76 | 3.67 | 3.33 / 4.75 / 5.87 |
| 4,000 | 1.233 | 8.17 | yes | 40 | 0.9840 | 1.92 | 3.12 | 4.61 | 3.33 / 4.75 / 5.87 |
| 4,000 | 1.233 | 8.17 | yes | 80 | 0.9940 | 2.06 | 2.72 | 3.44 | 3.33 / 4.75 / 5.87 |
| 4,000 | 1.233 | 8.17 | yes | 200 | 0.9990 | 2.64 | 3.36 | 4.32 | 3.33 / 4.75 / 5.87 |
| 8,014 | 2.002 | 16.32 | yes | 10 | 0.9295 | 1.59 | 2.25 | 2.69 | 4.76 / 5.66 / 6.35 |
| 8,014 | 2.002 | 16.32 | yes | 40 | 0.9945 | 1.85 | 2.46 | 3.29 | 4.76 / 5.66 / 6.35 |
| 8,014 | 2.002 | 16.32 | yes | 80 | 0.9975 | 2.16 | 2.96 | 4.56 | 4.76 / 5.66 / 6.35 |
| 8,014 | 2.002 | 16.32 | yes | 200 | 1.0000 | 2.86 | 3.85 | 4.49 | 4.76 / 5.66 / 6.35 |

Query embedding on the host (fastembed ONNX, 1 query at a time): p50 12.98 ms, p95 21.14 ms.
