# NYC Restaurant Regulations RAG & Retrieval-Eval Service

A containerized FastAPI + PostgreSQL 16 (`pgvector`) retrieval, optional RAG generation, and retrieval-evaluation service built over **33 real public NYC DOHMH restaurant regulation documents** (PDF + HTML).

**Status:**

- Retrieval is live on the demo.
- Answer generation is off on the demo because neither generator tested is good enough: `qwen2.5:0.5b` refused 0 of 10 unanswerable questions and never cited the right passage, and the extractive baseline wrongly refuses 45% of answerable questions.
- Uploads and multi-tenant mode are in the code, off on the demo.

---

## Live demo

**https://rag-eval-service.onrender.com** (free tier, no payment method; see caveats below)

```bash
curl https://rag-eval-service.onrender.com/health
curl "https://rag-eval-service.onrender.com/search?q=what+temperature+must+cold+food+be+held+at&k=3"
# interactive API docs: https://rag-eval-service.onrender.com/docs
```

Hosting: Render Free web service (512 MB RAM, shared CPU; [`Dockerfile.render`](Dockerfile.render))
plus Neon Free Postgres 16 with `pgvector` (AWS us-east-1). To fit 512 MB the live instance sets
`EMBEDDING_BACKEND=fastembed`, which runs the **same** `BAAI/bge-small-en-v1.5` model (384-d) through
ONNX Runtime instead of PyTorch. The local Docker Compose stack still uses PyTorch/sentence-transformers.
Corpus, chunking and indexes are identical (33 docs; 663 `fixed` + 865 `structure` chunks).

Measured on the deployed instance (2026-12-04, client in New York, plain `curl`/Python over HTTPS):

| What | Result |
| --- | --- |
| Retrieval eval, same 66 questions, all 6 configs (`results/eval_results_cloud.md`) | Recall@10: hybrid/fixed 0.8333, hybrid/structure 0.8485, vector/structure 0.8485 |
| Warm `GET /search` hybrid, k=10 (8 requests) | 0.91-1.74 s total, median 1.31 s |
| Warm `mode=bm25` / `mode=vector` (1 request each) | 0.28 s / 0.65 s total |
| Mean server-side latency in the eval run | hybrid ~1.2 s, vector ~1.2 s, bm25 ~0.08 s |
| Cold start after ~17.5 min idle (1 sample) | first `/health` took 22.6 s; requests after that took 1.0-2.2 s |

Reading these numbers:

- **Recall@10 matches the local run** (Recall@5 and all vector/bm25 rows are identical to the
  Docker run; only hybrid MRR/nDCG moved, by less than 0.01, e.g. fixed/hybrid MRR@10 0.5520 local
  vs 0.5444 cloud). Embeddings were regenerated with the ONNX runtime, so tiny float differences can
  reorder near-tied candidates; I did not investigate further.
- **Latency is much higher than the local numbers below.** The free instance has a fraction of a CPU,
  so embedding the query (the vector and hybrid paths) takes about a second; the BM25 path, which
  needs no embedding, stays under 0.1 s server-side. Do not compare these to the load-test table.
- **Cold start:** Render Free spins the service down after 15 minutes without inbound traffic. The next
  request waits while the container restarts and loads the model (22.6 s in my one measurement; that
  figure also includes any Neon wake-up, which I did not time separately). An instance that had been
  idle 14 min 43 s was still awake.
- **Neon Free** suspends its compute after 5 minutes idle (per Neon's docs) and resumes on the next
  connection. The app's connection pool is configured to validate connections before use; I did not
  test a suspend/resume cycle in isolation.
- Free tiers have usage caps (Render: monthly free instance hours; Neon: monthly compute hours and a
  storage cap; this corpus uses about 19 MB), and free offerings can change. No load test was run against the live instance.
- `POST /ask` is disabled on the live instance (`GENERATION_PROVIDER=none`); only retrieval is served.

---

## Problem Statement

New York City restaurant operators must comply with dense, overlapping rules across NYC Health Code Article 81, Chapter 23 letter-grading rules, the Food Protection Course Training Manual, and DOHMH fact sheets. Searching these regulations purely by exact keywords misses paraphrased operator questions (e.g., *"how long should staff scrub hands"* vs. *"Rub hands together for 20 seconds"*), while pure dense vector search can miss exact section numbers (`§81.09`) or fine amounts (`$200`, `14–27 points`).

This service implements and benchmarks **6 retrieval configurations** (`{fixed, structure}` chunking × `{vector, bm25, hybrid}` search) against a curated, programmatically verified 66-question evaluation suite, and load-tests the API with `k6`.

---

## Architecture

```mermaid
flowchart LR
    C["NYC.gov DOHMH Corpus\n(33 PDF + HTML docs)"] --> I["Ingestion CLI\n(app.ingest)"]
    I --> CH["Chunkers\nfixed (256 tok) & structure"]
    CH --> EMB["BAAI/bge-small-en-v1.5\n(384-d CPU, pre-baked)"]
    EMB --> PG[("PostgreSQL 16 + pgvector\nHNSW (cosine) + GIN (tsvector)")]

    U["Client / evals / k6"] --> API["FastAPI Service\n(GET /search, POST /ask, GET /health)"]
    API --> QEMB["Query Embedder\n(loaded once at startup)"]
    QEMB --> PG
    PG --> RRF["Hybrid RRF Fusion (k=60)\nin Python (app.fusion)"]
    RRF --> API
    API -. "GENERATION_PROVIDER=openai-compatible\n(501 when none)" .-> LLM["Optional OpenAI-Compatible LLM"]
```

---

## Quickstart (Docker Compose)

1. **Copy environment template:**
   ```bash
   cp .env.example .env
   ```
2. **Start PostgreSQL (`pgvector/pgvector:pg16`) and the API:**
   ```bash
   make up
   ```
3. **Ingest the corpus for both `fixed` and `structure` strategies:**
   ```bash
   make ingest
   ```
4. **Query the API:**
   ```bash
   curl -s "http://127.0.0.1:8000/health" | jq
   curl -s "http://127.0.0.1:8000/search?q=how+long+do+you+cool+hot+food&k=5&mode=hybrid&strategy=structure" | jq
   ```
   Optional generation (`POST /ask`) is disabled by default and returns **HTTP 501** unless `GENERATION_PROVIDER=openai-compatible` and provider credentials are set in `.env`:
   ```bash
   curl -i -X POST http://127.0.0.1:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"query":"What score earns an A grade?"}'
   ```

---

## Design Details

- **Corpus (`corpus/`):** 33 real NYC DOHMH PDFs and HTML pages fetched idempotently via [scripts/fetch_corpus.py](scripts/fetch_corpus.py) with SHA-256 verification in [corpus/MANIFEST.json](corpus/MANIFEST.json). See [corpus/README.md](corpus/README.md) for licensing notes.
- **Chunking (`app/chunking.py`):**
  - `fixed`: 256-token sliding window with 48-token overlap.
  - `structure`: splits on HTML/PDF headings and paragraph boundaries, merges short blocks (`min_chars=250`), targets `900` chars, caps at `1400` chars.
  - Both strategies store exact `(char_start, char_end)` offsets into normalized extracted text.
- **Storage & Indexes (`app/db.py`):** Single `chunks` table partitioned logically by `strategy` (`'fixed' | 'structure'`), with a `GIN` index on generated English `tsvector` and **partial HNSW indexes per strategy** (`WHERE strategy = 'fixed'` and `WHERE strategy = 'structure'`) to avoid post-filtering recall degradation.
- **Hybrid Search (`app/search.py`, `app/fusion.py`):** Executes vector cosine similarity (with `SET LOCAL hnsw.ef_search = 80`) and PostgreSQL `ts_rank_cd` full-text search (converting `plainto_tsquery` `&` terms to `|` disjunction so paraphrased queries match partial keywords), then merges the top candidate pools in **Python** using Reciprocal Rank Fusion (`k=60`).
- **Evaluation (`evals/`):** 66 questions in [evals/qa.jsonl](evals/qa.jsonl) defined at `(doc_id, char_start, char_end)` span level so `fixed` and `structure` chunks are evaluated fairly. `make eval` queries the live `GET /search` HTTP endpoint. See [evals/README.md](evals/README.md).

---

## Results

> **Local benchmark, not production.** Every number below was produced by `make eval` / `make loadtest` / `make machine` on the machine listed under *Machine Specs* (Intel i5 MacBook, Colima VM, single uvicorn worker, k6 running on the same VM). Treat them as relative comparisons, not capacity claims.

### Retrieval Evaluation (`make eval`)

<!-- EVAL_TABLE:BEGIN -->
Evaluated against `http://127.0.0.1:8000` via `GET /search` (66 queries, 33 ingested docs, run at 2026-12-04T12:18:56.190838+00:00).

| Strategy | Mode | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Mean Latency (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| fixed | vector | 0.6212 | 0.8030 | 0.5231 | 0.5881 | 72.66 |
| fixed | bm25 | 0.6061 | 0.7424 | 0.4795 | 0.5419 | 43.22 |
| fixed | hybrid | 0.7424 | 0.8333 | 0.5520 | 0.6186 | 151.29 |
| structure | vector | 0.7727 | 0.8485 | 0.4947 | 0.5815 | 81.77 |
| structure | bm25 | 0.5152 | 0.6515 | 0.4035 | 0.4619 | 55.27 |
| structure | hybrid | 0.6515 | 0.8485 | 0.4533 | 0.5474 | 157.43 |
<!-- EVAL_TABLE:END -->

**Reading this table:**

- `bm25` is the API's name for Postgres full-text ranking (`ts_rank_cd`). It is keyword search, not true BM25: it has no inverse document frequency term.
- There are 66 questions, so the 95% Wilson interval on Recall@10 of 0.8485 (56 of 66) is 0.74 to 0.92.
- The top configurations are within noise of each other at Recall@10.
- Hybrid fusion helped `fixed` chunks at Recall@5 (49 of 66 vs 41) but hurt `structure` chunks (43 of 66 vs 51). On this set the demo default (`structure`/`hybrid`) is not the best choice for the first 5 results: `structure`/`vector` finds more.
- Chunk sizes and RRF `k=60` were set before the eval was first run and have not been changed since, so they were not tuned on these questions.
- The questions were written by an LLM from the same documents, and there is no separate held-out set.
- Per-question results were not saved for these runs, so paired tests are not possible from the committed files; `make eval` now saves them.

### Load Test (`make loadtest`)

<!-- LOADTEST_TABLE:BEGIN -->
k6 load test against `GET /search` (`mode=hybrid`, `strategy=structure`, `k=10`, 10s warmup + 30s per VU level, run at 2026-12-04T12:21:13.435807+00:00).

| VUs | Requests | QPS | p50 (ms) | p95 (ms) | p99 (ms) | Error Rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 233 | 7.76 | 101.44 | 288.63 | 543.77 | 0.000% |
| 4 | 374 | 12.34 | 289.99 | 523.31 | 646.61 | 0.000% |
| 8 | 264 | 8.67 | 809.23 | 1654.63 | 1912.34 | 0.000% |
<!-- LOADTEST_TABLE:END -->

Run-to-run variance is large on this shared laptop (host load average 12-42 during the runs); an earlier back-to-back run is kept in [results/loadtest_history.md](results/loadtest_history.md). Throughput peaked at 4 VUs in both runs and dropped at 8 VUs; the likely cause is CPU contention (one uvicorn worker, k6 and Postgres sharing a 2-core host), not investigated further.

### Machine Specs (`make machine`)

<!-- MACHINE:BEGIN -->
Captured automatically by `scripts/machine_info.sh` at `2026-12-04T12:10:25Z`:

| Property | Value |
| --- | --- |
| OS | macOS 13.7.8 (22H730) (x86_64) |
| CPU | Intel(R) Core(TM) i5-7360U CPU @ 2.30GHz |
| Host Cores | 2 physical / 4 logical |
| Host RAM | 8.00 GiB |
| Docker CLI | Docker version 29.4.1, build 055a478ea9 |
| Docker Engine / VM CPUs | 4 |
| Docker Engine / VM RAM | 3.82 GiB |
| Colima Status | colima is running using macOS Virtualization.Framework; arch: x86_64; runtime: docker; mountType: virtiofs |
<!-- MACHINE:END -->

---

## Scale benchmark and grounded-generation eval (local run)

Full method and tables: [docs/EVAL.md](docs/EVAL.md). All measured on the i5-7360U Mac below
(Postgres in a 2 vCPU / 2 GiB Colima VM), not on the live instance.

- **Corpus 5.2x larger:** added 25 parts of 21 CFR (FDA food safety and labeling, eCFR
  2025-12-01, public domain) via [scripts/fetch_scale_corpus.py](scripts/fetch_scale_corpus.py):
  58 docs, 8,014 chunks (2,981 `fixed` + 5,033 `structure`). See
  [corpus_scale/README.md](corpus_scale/README.md).
- **Retrieval held up with in-domain distractors:** on the same 66 questions, structure/hybrid
  Recall@10 stayed 0.8485 and structure/vector went 0.8485 -> 0.8333; fixed/hybrid dropped
  0.8333 -> 0.7727 (BM25 pulls federal passages into the fusion).
- **pgvector HNSW** (m=16, ef_construction=64): build 0.44 s / 1.23 s / 2.00 s at
  1,528 / 4,000 / 8,014 vectors; at `ef_search=80` Recall@10 vs exact 0.9955 / 0.9940 / 0.9975
  with p50 1.9-2.2 ms and p99 3.1-4.6 ms (client wall time); exact scan p50 grows 2.2 -> 4.8 ms.
  Query embedding (~13 ms) costs more than the search at this size.
- **Grounded generation eval:** 60 questions (40 answerable with gold spans, 20 unanswerable,
  mechanically checked absent from both corpora) scoring citation precision/recall, lexical
  faithfulness and refusal accuracy, run with a local Ollama model (no paid API). Results:
  on a 30-question balanced subset, `qwen2.5:0.5b` (median 132 s/question on CPU) refused
  0/10 unanswerable questions, scored 0.0000 citation precision/recall, and hallucinated
  answers (e.g. a "$400" USPTO fee); `qwen2.5:1.5b` was skipped at 2-6 min/question, so `POST /ask` stays off.
- **Live GET probe** (200 requests at 1/s, 0 errors): warm `/search` hybrid p50 1.17 s,
  p95 1.82 s; bm25 p50 0.14 s. The instance was already warm, so no new cold-start number.

---

## Bring your own data

Documents can now be ingested into isolated named **collections** while keeping the existing NYC DOHMH corpus as the read-only default `demo` collection:

- **Supported formats:** PDF (`pypdf`), HTML / public web page URLs (`beautifulsoup4`), Markdown, plain text, and `.docx` (stdlib `zipfile` + `xml.etree.ElementTree`, zero extra dependencies).
- **CLI (`rag ingest`):**
  ```bash
  # Local DB only (refuses non-local DATABASE_URL)
  rag ingest path/to/docs_or_file_or_url --collection my-docs
  rag collections
  ```
- **API & UI (gated OFF by default):** `UPLOADS_ENABLED=false` by default so public deployments remain unchanged. When `UPLOADS_ENABLED=true`, `POST /collections/{name}/documents` (multipart file upload or JSON `{"url": "..."}` / `{"text": "..."}`), `DELETE /collections/{name}`, and a **"Try your own docs"** panel + collection selector on `/` are enabled. `GET /search` and `POST /ask` accept an optional `collection` parameter (defaulting to `demo`).
- **Safety guards (`app/safety.py`):** 20 MB per-file limit (`MAX_UPLOAD_BYTES`), 200 files per collection (`MAX_COLLECTION_FILES`), byte-level content sniffing allowlist, and SSRF protection (blocks non-HTTP(S) schemes, `localhost`/`.local`/`.internal`, and private/loopback/link-local/reserved IPs on DNS resolution and across redirects). Fetches connect directly to the first validated IP on every hop while sending the original `Host` header and TLS SNI hostname, so DNS rebinding cannot redirect a connection. Fetches enforce a byte cap, a 5-redirect cap, a per-read timeout (15 s default), and a 60 s total deadline across all hops.

---

## Multi-tenant mode

Off by default (`AUTH_MODE=off`), so the public demo behaves exactly as before. With
`AUTH_MODE=api_key` and a tenant registry (`TENANTS_FILE` or `TENANTS_JSON`, example in
[config/tenants.example.json](config/tenants.example.json)) the service adds:

- API-key auth (SHA-256 hashes only in config) and per-tenant collection access with
  `reader` / `writer` / `admin` roles. Another tenant's collection gets a 403, whether or not it
  exists.
- An append-only `audit_log` table in Postgres, written only when `AUTH_MODE=api_key` (with `AUTH_MODE=off`, no rows are written, while `X-Request-ID` is still returned): one row per search, ask, ingest, delete,
  collection list and audit read, including denied requests. Rows hold the query's SHA-256,
  never the query itself. Triggers reject UPDATE, DELETE and TRUNCATE, and rows are hash-chained
  so edits made around the triggers can be detected. `GET /audit` is scoped to the caller's
  tenant; `GET /audit/verify` (admin) re-checks the chain.
- Regex PII scrubbing (email, phone, SSN, card numbers, custom terms and patterns) on all
  log output, including uvicorn access logs, and optionally on documents before chunking.
- `GENERATION_PROVIDER=extractive`: an offline retrieve, check evidence, cite-or-refuse
  baseline for `POST /ask`. It is not an LLM.

Threat model, limits and every setting: [docs/SECURITY.md](docs/SECURITY.md).

`make security-eval` runs the whole thing in-process against a local Postgres and writes
[results/security_eval.md](results/security_eval.md). Last run on this machine:

- Tenant isolation: 52/52 allow/deny decisions correct, no other tenant's content in any
  response.
- Audit: 126/126 requests logged exactly once (41 of them denied), no raw query text in any
  row, hash chain verifies, UPDATE/DELETE/TRUNCATE all rejected.
- PII: no misses or false hits on 48 labelled fixtures. These fixtures were written alongside
  the scrubber, so read this as a regression check rather than an accuracy figure. On the
  33-document NYC corpus it flags 38 agency phone numbers and email addresses.
- Extractive refusal baseline on the 60-question grounded set (BM25 only, k=5): refusal
  accuracy 0.67 (95% CI 0.54-0.77), but it wrongly refuses 45% of answerable questions.
  0.67 refusal accuracy is exactly what always answering would score (40 of the 60 questions
  are answerable), so it shows no overall gain over that.
  Citation precision 0.35. This is a weak baseline, kept so a real model can be measured
  against it.

---

## Local Development & Makefile Targets

| Target | Action |
| --- | --- |
| `make lint` | Run `ruff check .` and `ruff format --check .` |
| `make test` | Run unit tests (`pytest -m "not integration" -v`) |
| `make test-integration-local` | Run Postgres RBAC/audit integration tests via `scripts/local_pg.py` |
| `make security-eval` | Run in-process security, audit, PII, and extractive-agent eval |
| `make up` | Build and start `db` + `api` containers, wait for `/health` |
| `make ingest` | Run one-shot `ingest` service for both `fixed` and `structure` |
| `make eval` | Benchmark all 6 `(strategy, mode)` pairs via `GET /search` |
| `make loadtest` | Run `grafana/k6` at 1, 4, 8 VUs (10s warmup + 30s each) |
| `make machine` | Write hardware/Docker specs to `results/machine.md` |
| `make update-readme` | Inject `results/*.md` tables into `README.md` |
| `make down` | Stop containers |

Cloud deployment notes (Fly.io and Google Cloud Run + Supabase pgvector, marked untested) are in [DEPLOY.md](DEPLOY.md).

---

## Limitations

- **Small domain corpus:** 33 NYC DOHMH restaurant regulatory documents (~21 MB raw), which is representative for a targeted compliance assistant rather than web-scale retrieval.
- **LLM-assisted QA labels:** Questions and evidence spans in `evals/qa.jsonl` were authored by an LLM reading real passages. Every evidence span is programmatically verified verbatim against extracted text, and a 15-pair sample is saved in [evals/spotcheck_sample.md](evals/spotcheck_sample.md), **but no human has fully reviewed all 66 labels yet**.
- **Single-passage ground truth:** Each question maps to one gold evidence passage; duplicate mentions of a rule across multiple documents (e.g., Article 81 vs. the Article 81 Reference Book) are not exhaustively annotated as multi-doc ground truth.
- **Local hardware benchmark:** Measured benchmarks run locally on a 2-core Intel MacBook inside a Colima VM (4 vCPU / 4 GB RAM) with `UVICORN_WORKERS=1`, not production cloud infrastructure.
