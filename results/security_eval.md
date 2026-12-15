# Security, RBAC, Audit, PII, and Grounded Agent Evaluation

- **Run timestamp (UTC):** `2026-12-15T00:29:16.663325+00:00`
- **Git commit:** `f156d59`
- **Agent:** deterministic extractive GroundedAgent (not an LLM)
- **Retrieval / Embeddings:** deterministic HashEmbedder (retrieval is BM25 only)
- **Scope note:** Numbers are measured from this single in-process run on this machine.

## 1. Cross-Tenant Isolation

| Metric | Value |
| --- | ---: |
| Total probes | 52 |
| Correct policy decisions | 52 / 52 |
| Cross-tenant data leaks | 0 |

## 2. Audit Completeness & Immutability

| Check | Result |
| --- | ---: |
| Audited HTTP requests issued | 126 |
| New `audit_log` rows written | 126 |
| Response `X-Request-ID` found exactly once | 126 / 126 |
| Denied requests (401/403/404/422) recorded with exact status | 41 / 41 |
| Raw query strings found in audit text columns | 0 |
| Hash chain `verify_chain()` (`rows=133`) | `ok=True` |
| `UPDATE` blocked by trigger | `True` |
| `DELETE` blocked by trigger | `True` |
| `TRUNCATE` blocked by trigger | `True` |

## 3. PII Redaction

Evaluated on `48` labelled fixtures (`16` regulation-style hard negatives, `0` false positives on hard negatives).

| Entity | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| email | 14 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| phone | 14 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| ssn | 9 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| credit_card | 8 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| overall | 45 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |

- **Ingest-path check (`pii_scrub_ingest=true`):** `ok=True` (raw absent=True, tokens present=True, chunks checked=1)
- **Log scrubbing check:** `ok=True` (raw absent=True, tokens present=True)

### Real Corpus Scan (`corpus/MANIFEST.json`, 33 NYC DOHMH docs)

Scanned `33` extracted documents; total matches: `38` (`{"email": 18, "phone": 20, "ssn": 0, "credit_card": 0}`).

| Doc ID | Entity | Match | Context (±20 chars) |
| --- | --- | --- | --- |
| `fpc-manual` | `phone` | `212-676-1600` | `unity Sanitation at 212-676-1600/01 or use the follo` |
| `fpc-manual` | `phone` | `(212) 676-1600` | ` Information Phone: (212) 676-1600 Fax: (212) 676-1666` |
| `fpc-manual` | `phone` | `(212) 676-1666` | `(212) 676-1600 Fax: (212) 676-1666 web: www .nyc.gov/h` |
| `fpc-manual` | `phone` | `1-877-692-3647` | `ne, 1-877-NYC DOH7 (1-877-692-3647) or on the web at n` |
| `fpc-manual` | `phone` | `1-866-697-8487` | ` at 1-866 NY QUITS (1-866-697-8487). Questions Any que` |
| `operating-a-restaurant` | `email` | `infobfscs@health.nyc.gov` | `ealth Department at infobfscs@health.nyc.gov or 212-676-1600  Di` |
| `operating-a-restaurant` | `phone` | `212-676-1600` | `s@health.nyc.gov or 212-676-1600  Dining Out NYC pro` |
| `operating-a-restaurant` | `email` | `diningoutnyc@dot.nyc.gov` | `f Transportation at diningoutnyc@dot.nyc.gov or 212-839-4500  ##` |
| `operating-a-restaurant` | `phone` | `212-839-4500` | `tnyc@dot.nyc.gov or 212-839-4500  ## Additional Reso` |
| `haccp-plan-checklist` | `phone` | `(212) 646-1600` | ` point, please call (212) 646-1600 and ask to speak to` |
| `haccp-plan-checklist` | `email` | `infobfscs@health.nyc.gov` | `am or send email to infobfscs@health.nyc.gov with subject ‘HACCP` |
| `haccp-plan-checklist` | `email` | `infobfscs@health.nyc.gov` | `06 O r by email to: infobfscs@health.nyc.gov i Cured food means ` |
| `adulterated-foods` | `phone` | `646-632-6001` | `unity Sanitation at 646-632-6001 or infobfscs@health` |
| `adulterated-foods` | `email` | `infobfscs@health.nyc.gov` | ` at 646-632-6001 or infobfscs@health.nyc.gov.  How does the NYC ` |
| `rat-guidance-outdoor-dining` | `phone` | `718-482-4994` | `ion. To check, call 718-482-4994 or visit dec.ny.gov` |
| `pet-cafes` | `phone` | `212-676-1600` | `alth Department) at 212-676-1600 to be sure your set` |
| `pet-cafes` | `phone` | `646-364-1765` | ` Health Services at 646-364-1765, call 311 or visit ` |
| `childrens-meal-faq` | `phone` | `646-632-6001` | ` of Food Safety, at 646-632-6001 or infobfscs@health` |
| `childrens-meal-faq` | `email` | `infobfscs@health.nyc.gov` | ` at 646-632-6001 or infobfscs@health.nyc.gov. To view this infor` |
| `added-sugars-warning-rule` | `email` | `sugar@health.nyc.gov` | `ed food item, email sugar@health.nyc.gov for assistance. Whe` |

## 4. Grounded Agent Refusal & Citations (`extractive`, BM25, `k=5`, `strategy=structure`)

Evaluated on all `60` questions in `evals/grounded_set.jsonl` (`40` answerable, `20` unanswerable). Deterministic extractive agent (not an LLM) over BM25 retrieval (hash embeddings).

| Metric | Value | 95% Wilson CI |
| --- | ---: | ---: |
| Refusal accuracy | 0.6667 | [0.5406, 0.7727] |
| Refusal recall (unanswerables) | 0.9000 | [0.6990, 0.9721] |
| False refusal rate (answerables) | 0.4500 | [0.3071, 0.6017] |
| Gold in top-5 BM25 context | 0.6000 | [0.4460, 0.7365] |
| Citation precision | 0.3548 | [0.2112, 0.5305] |
| Citation recall | 0.5000 | [0.3072, 0.6928] |
| Citation recall (given gold) | 0.8462 | [0.5776, 0.9567] |
| Faithfulness mean | 1.0000 | - |
| Invalid citations | 0 | - |

### Cross-Tenant Unanswerables (`globex` asking `acme` sentinel questions)

- Direct `POST /ask` against `acme` collections as `globex`: `3 / 3` denied with HTTP `403`.
- Same questions asked against `globex`'s own collection: refusal recall = `1.0000` [0.4385, 1.0000], refusal accuracy = `1.0000` [0.4385, 1.0000].

### `min_coverage` Threshold Sweep (Threshold Tuning on the Same 60-Item Set — Not Held-Out)

| `min_coverage` | Refusal Accuracy | Refusal Recall | False Refusal Rate | Citation Precision | Citation Recall | Faithfulness |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.3 | 0.7333 | 0.4500 | 0.1250 | 0.3585 | 0.5429 | 1.0000 |
| 0.4 | 0.7167 | 0.6500 | 0.2500 | 0.3721 | 0.5333 | 1.0000 |
| 0.5 | 0.6667 | 0.9000 | 0.4500 | 0.3548 | 0.5000 | 1.0000 |
| 0.6 | 0.5833 | 1.0000 | 0.6250 | 0.4500 | 0.6000 | 1.0000 |
| 0.7 | 0.3667 | 1.0000 | 0.9500 | 0.5000 | 0.5000 | 1.0000 |
