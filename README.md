# NYC Restaurant Regulations RAG & Retrieval-Eval Service

A containerized FastAPI + PostgreSQL 16 (`pgvector`) retrieval, optional RAG generation, and retrieval-evaluation service built over **33 real public NYC DOHMH restaurant regulation documents** (PDF + HTML).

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

### Retrieval Evaluation (`make eval`)

<!-- EVAL_TABLE -->

### Load Test (`make loadtest`)

<!-- LOADTEST_TABLE -->

### Machine Specs (`make machine`)

<!-- MACHINE -->

---

## Local Development & Makefile Targets

| Target | Action |
| --- | --- |
| `make lint` | Run `ruff check .` and `ruff format --check .` |
| `make test` | Run unit tests (`pytest -m "not integration" -v`) |
| `make up` | Build and start `db` + `api` containers, wait for `/health` |
| `make ingest` | Run one-shot `ingest` service for both `fixed` and `structure` |
| `make eval` | Benchmark all 6 `(strategy, mode)` pairs via `GET /search` |
| `make loadtest` | Run `grafana/k6` at 1, 8, 32 VUs (10s warmup + 30s each) |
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
