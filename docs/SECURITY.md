# Security Model: Multi-Tenant RBAC, Audit Log, and PII Scrubbing

This document describes the threat model, controls, configuration, and known limitations of the multi-tenant security features added to `rag-eval-service`.

By default (`AUTH_MODE=off`), the service behaves identically to the single-tenant public demo. No audit rows are written in that mode; every response still carries an `X-Request-ID`. Enabling `AUTH_MODE=api_key` activates tenant authentication, collection-level RBAC, audit logging, and the tenant-scoped `/audit` API.

---

## Threat Model & Controls

### 1. Tenant Isolation (Collection-Level RBAC)

- **Mechanism:** Tenants are defined in JSON (`TENANTS_JSON` or `TENANTS_FILE`) with a role (`reader`, `writer`, or `admin`), owned `collections` (exact slugs or case-sensitive `fnmatch` globs such as `acme-*`), and optional `read_only_collections` (such as `demo`).
- **Enforcement:**
  - `GET /search` and `POST /ask` require `can_read(collection)`.
  - `POST /collections/{name}/documents` and `DELETE /collections/{name}` require both the global `UPLOADS_ENABLED=true` switch and `can_write(collection)` (owned `collections` only — never `read_only_collections`, and never for `reader` tenants).
  - `GET /collections` filters the returned list to collections the caller can read.
  - Unauthorized collection access always returns HTTP `403` with the identical message `"Collection not accessible for this tenant."` regardless of whether the collection exists, avoiding collection-existence enumeration.
  - Overlapping collection ownership (a name or glob that another tenant's glob covers) and duplicate key hashes across tenants are rejected at startup (`ValueError`). Globs that only partly overlap, such as `a*-x` and `ab*`, are not detected.
  - `GET /health` remains public for liveness checks.
- **Limits:** Isolation is enforced in the application layer and via `WHERE collection = ...` query scoping in PostgreSQL, not via PostgreSQL Row-Level Security (RLS) or per-tenant database credentials.

### 2. API Key Handling

- **Storage:** Only lowercase SHA-256 hex digests (`key_sha256`) are stored in the tenant registry. Raw API keys are never persisted or logged.
- **Verification:** Incoming keys from `Authorization: Bearer <key>` or `X-API-Key: <key>` are hashed with SHA-256 and compared against **every** registered key hash using `hmac.compare_digest` without early exit, avoiding timing side-channels across tenants.
- **Log-safe identifier:** Authenticated principals carry `key_id` = first 12 hex characters of the key's SHA-256 digest (not the raw key) for audit correlation.
- **Limits:** API keys are static bearer secrets without built-in expiration or automatic rotation. Key rotation is done by adding a second hash to `key_sha256`, updating clients, and removing the old hash. TLS termination must be provided by a reverse proxy or platform ingress in front of uvicorn.

### 3. Immutable Append-Only Audit Log

- **When active:** The audit store is active only when `AUTH_MODE=api_key` and `AUDIT_ENABLED=true`. With `AUTH_MODE=off` the middleware never touches the audit table, so `AUDIT_FAIL_CLOSED` has no effect.
- **Coverage:** When active, middleware assigns or validates `X-Request-ID` on every response and records one `audit_log` row for every request to `GET /search`, `POST /ask`, `POST /collections/{name}/documents`, `DELETE /collections/{name}`, `GET /collections`, `GET /audit`, and `GET /audit/verify`, including `401`/`403`/`404`/`422`/`5xx` outcomes.
- **Field limits:** `path` and `collection` are stripped of NUL bytes and truncated to 256 characters before building the `AuditEvent`.
- **Privacy:** Only `query_sha256` (SHA-256 of the raw query) is recorded by default. Raw queries are never stored. If `AUDIT_STORE_QUERY_PREVIEW=true`, a PII-scrubbed preview truncated to 200 characters is stored in `query_preview`.
- **Fail-closed default:** When `AUDIT_FAIL_CLOSED=true` (default), if appending the audit row fails, the middleware discards the response and returns HTTP `503`. The row is written after the request is handled, so by then an upload or delete has already gone through. A `503` on a write means it is missing from the log, not that it didn't happen.
- **Database immutability:** `BEFORE UPDATE OR DELETE` (row-level) and `BEFORE TRUNCATE` (statement-level) triggers execute `audit_log_block_mutation()`, raising an exception (`audit_log is append-only`).
- **Tamper-evident hash chain:** Inserts serialize on a transaction-scoped PostgreSQL advisory lock (`pg_advisory_xact_lock`), read the previous row's `row_hash` (genesis = 64 zeros), and store `row_hash = sha256(prev_hash + "|" + canonical_json)`. Admins can verify the chain via `GET /audit/verify`.
- **Limits (important):**
  - Triggers protect against application bugs and non-owner DB roles, **not** a PostgreSQL superuser or table owner: a superuser can disable or drop the trigger and rewrite rows.
  - The hash chain makes post-hoc row modification or deletion detectable (unless an attacker with superuser access also recomputes every subsequent `row_hash` from the modified row onward).
  - For true WORM (write-once-read-many) compliance, continuously ship audit rows and periodic chain-head hashes off-box to independent append-only storage (e.g., S3 Object Lock or a separate SIEM).

### 4. PII Scrubber (`app/pii.py`)

- **Controls:**
  - `PII_SCRUB_LOGS=true` (default) installs `PIILogFilter` on root handlers, `app.*` loggers and the `uvicorn`, `uvicorn.access` and `uvicorn.error` loggers (uvicorn's access log does not propagate to root and carries the full `?q=` query string; percent-encoded values are decoded before matching) so log lines do not carry raw emails, phone numbers, SSNs, credit cards, or configured custom terms/patterns.
  - `PII_SCRUB_INGEST=true` (off by default) scrubs extracted document text before chunking and embedding, storing tokens (`[EMAIL]`, `[PHONE]`, `[SSN]`, `[CARD]`, `[REDACTED]`) in `chunks.text` and returning per-entity counts in `pii_redactions`.
- **Limits (important):**
  - The scrubber is regex- and validator-based (SSN area/group/serial rules, Luhn check for cards), **not** an ML NER model.
  - It is English/US-centric (NANP phone formats plus `+`-prefixed international numbers; US SSNs). It does **not** detect person names, street addresses, dates of birth, medical record numbers, or non-US national IDs unless supplied via `PII_CUSTOM_TERMS` or `PII_CUSTOM_PATTERNS`.
  - Document `sha256` and `raw_text_chars` reflect the original uploaded bytes and pre-scrub extracted length.

### 5. Grounded Extractive Agent (`GENERATION_PROVIDER=extractive`)

- `app/agent.py` implements a deterministic extractive agent (`retrieve -> evidence_check -> compose | refuse`) with zero network calls and no LLM.
- Sentences from retrieved hits are scored by distinct query content-token coverage; if the best sentence falls below `min_coverage` (default `0.5`) or `min_overlap_tokens` (default `2`), it returns `"I can't answer that from the provided documents."` with `refused=true`.

### 6. URL Fetch and SSRF Guards (`app/safety.py`)

- **Scheme, host, and IP checks:** Only `http` and `https` URLs without credentials are allowed. `localhost`, `.localhost`, `.local`, `.internal`, and any non-public IP (private, loopback, link-local, multicast, reserved, unspecified, or IPv4-mapped equivalents) are blocked before connecting.
- **DNS pinning:** After resolving and validating all returned IPs, `fetch_url_safely` connects directly to those addresses, trying the next one if a connection fails. It sends the original `Host` header (including non-default ports) and, for HTTPS, passes `extensions={"sni_hostname": <original host>}` so TLS certificate checks still verify the hostname. Redirects are validated and pinned on every hop, and the returned final URL keeps the original hostname form.
- **Limits:** 20 MB maximum response size (`MAX_UPLOAD_BYTES`), 5 redirects maximum, 15 s per-read timeout (`URL_FETCH_TIMEOUT_SECONDS`), and a 60 s total limit (`total_timeout_seconds`), checked between hops and on every body chunk. A server that sends its response headers very slowly can outlast the total limit, because each read only has to beat the 15 s timeout.

---

## Configuration Reference

| Variable | Default | Purpose |
| --- | --- | --- |
| `AUTH_MODE` | `off` | `off` (public single-tenant) or `api_key` (multi-tenant RBAC) |
| `TENANTS_FILE` | *(unset)* | Path to tenant registry JSON (see `config/tenants.example.json`) |
| `TENANTS_JSON` | *(unset)* | Inline tenant registry JSON (takes precedence over `TENANTS_FILE`) |
| `AUDIT_ENABLED` | `true` | Enable audit log recording on audited routes (active only with `AUTH_MODE=api_key`) |
| `AUDIT_FAIL_CLOSED` | `true` | Return HTTP 503 if audit append fails |
| `AUDIT_STORE_QUERY_PREVIEW` | `false` | Store PII-scrubbed, 200-char truncated query preview in `audit_log` |
| `PII_SCRUB_ENABLED` | `true` | Master toggle for constructing the PII scrubber |
| `PII_SCRUB_INGEST` | `false` | Scrub extracted document text before chunking and embedding |
| `PII_SCRUB_LOGS` | `true` | Attach `PIILogFilter` to root handlers, `app.*` and `uvicorn*` loggers |
| `PII_ENTITIES` | `email,phone,ssn,credit_card` | Comma-separated built-in entity detectors |
| `PII_CUSTOM_TERMS` | `""` | Comma-separated case-insensitive whole-word terms to redact as `[REDACTED]` |
| `PII_CUSTOM_PATTERNS` | `""` | `\|\|`-separated regexes to redact as `[REDACTED]` |
| `GENERATION_PROVIDER` | `none` | `none`, `openai-compatible`, or `extractive` (offline grounded agent) |

## Known limits of the evaluation

- `evals/pii_fixtures.jsonl` was written together with the scrubber, so its perfect score is a
  regression check, not an accuracy estimate. `tests/test_pii_review.py` adds cases written
  separately during review.
- Audit writes are serialized by one advisory lock to keep the hash chain linear. That caps
  write throughput and has not been load-tested here.
- If a client resends an `X-Request-ID` that is already in the log, the server issues a fresh
  one. Two concurrent requests with the same new ID can race the unique constraint; with
  `AUDIT_FAIL_CLOSED=true` the loser gets a 503.
- Retrieval in the eval is keyword search only (hash embeddings, no model download), and the agent is a
  deterministic extractive baseline, not an LLM.
