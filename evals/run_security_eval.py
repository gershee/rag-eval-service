"""End-to-end grounded security, RBAC, audit, PII, and extractive-agent evaluation CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import struct
import subprocess
import uuid
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psycopg
from fastapi.testclient import TestClient

from app.agent import GroundedAgent
from app.audit import PostgresAuditStore
from app.auth import hash_api_key
from app.config import Settings
from app.db import create_pool, ensure_schema
from app.extract import extract_document_text
from app.ingest import ingest_corpus, load_manifest
from app.main import create_app
from app.pii import SUPPORTED_ENTITIES, PIIScrubber, install_log_scrubbing
from evals.grounded_metrics import aggregate, score_item

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURES = ROOT / "evals" / "pii_fixtures.jsonl"
DEFAULT_GROUNDED_SET = ROOT / "evals" / "grounded_set.jsonl"
DEFAULT_CORPUS_DIR = ROOT / "corpus"
DEFAULT_OUT = ROOT / "results" / "security_eval.json"


class HashEmbedder:
    """Deterministic 384-d hash embedder (no model download; retrieval uses BM25 only)."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in text.lower().split():
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = struct.unpack("<I", digest[:4])[0] % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed_one(query)


def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (
        round((2.0 * precision * recall) / (precision + recall), 4)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def compute_span_prf(
    gold_spans: Iterable[tuple[str, int, int]],
    pred_spans: Iterable[tuple[str, int, int]],
    entities: Sequence[str] = SUPPORTED_ENTITIES,
) -> dict[str, dict[str, Any]]:
    """Compute exact-span precision, recall, and F1 per entity and overall."""
    gold_set = set(gold_spans)
    pred_set = set(pred_spans)

    results: dict[str, dict[str, Any]] = {}
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for entity in entities:
        g = {s for s in gold_set if s[0] == entity}
        p = {s for s in pred_set if s[0] == entity}
        tp = len(g & p)
        fp = len(p - g)
        fn = len(g - p)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        results[entity] = _prf(tp, fp, fn)

    results["overall"] = _prf(total_tp, total_fp, total_fn)
    return results


def evaluate_pii_fixtures(
    fixtures: Sequence[dict[str, Any]],
    scrubber: PIIScrubber | None = None,
) -> dict[str, Any]:
    """Run PIIScrubber over labelled span fixtures and return span-level P/R/F1."""
    active_scrubber = scrubber or PIIScrubber()
    all_gold: list[tuple[str, int, int]] = []
    all_pred: list[tuple[str, int, int]] = []
    # Offset each fixture into a disjoint coordinate range so spans never collide across items.
    offset = 0
    for item in fixtures:
        text = str(item["text"])
        for sp in item.get("spans", []):
            all_gold.append((str(sp["entity"]), offset + int(sp["start"]), offset + int(sp["end"])))
        for match in active_scrubber.find_matches(text):
            all_pred.append((match.entity, offset + match.start, offset + match.end))
        offset += len(text) + 10

    metrics = compute_span_prf(all_gold, all_pred)
    n_negatives = sum(1 for item in fixtures if not item.get("spans"))
    neg_fp = 0
    for item in fixtures:
        if not item.get("spans") and active_scrubber.find_matches(str(item["text"])):
            neg_fp += 1

    return {
        "n_fixtures": len(fixtures),
        "n_negative_fixtures": n_negatives,
        "negative_fixture_false_positives": neg_fp,
        "by_entity": metrics,
    }


def scan_corpus_for_pii(
    corpus_dir: Path,
    scrubber: PIIScrubber | None = None,
    max_examples: int = 20,
) -> dict[str, Any]:
    """Run PIIScrubber over every extracted document in corpus/MANIFEST.json."""
    active_scrubber = scrubber or PIIScrubber()
    manifest = load_manifest(corpus_dir)
    counts: dict[str, int] = {e: 0 for e in SUPPORTED_ENTITIES}
    examples: list[dict[str, str]] = []
    docs_scanned = 0

    for entry in manifest:
        raw_path = corpus_dir / "raw" / str(entry["filename"])
        text = extract_document_text(raw_path, str(entry["format"]))
        docs_scanned += 1
        for match in active_scrubber.find_matches(text):
            counts[match.entity] = counts.get(match.entity, 0) + 1
            if len(examples) < max_examples:
                ctx_start = max(0, match.start - 20)
                ctx_end = min(len(text), match.end + 20)
                snippet = text[ctx_start:ctx_end].replace("\n", " ")
                examples.append(
                    {
                        "doc_id": str(entry["doc_id"]),
                        "entity": match.entity,
                        "match": match.text,
                        "context": snippet,
                    }
                )

    return {
        "docs_scanned": docs_scanned,
        "counts": counts,
        "total_matches": sum(counts.values()),
        "examples": examples,
    }


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


class _MemoryLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _test_log_scrubbing(scrubber: PIIScrubber) -> dict[str, Any]:
    handler = _MemoryLogHandler()
    root_logger = logging.getLogger()
    test_logger = logging.getLogger("app.security_eval_pii")
    prev_level = test_logger.level
    test_logger.setLevel(logging.INFO)
    root_logger.addHandler(handler)
    install_log_scrubbing(scrubber)
    raw_email = "leakcheck@example.org"
    raw_phone = "(212) 555-0144"
    raw_ssn = "123-45-6789"
    try:
        test_logger.info(
            "Query from %s phone %s ssn %s",
            raw_email,
            raw_phone,
            raw_ssn,
        )
    finally:
        root_logger.removeHandler(handler)
        test_logger.setLevel(prev_level)

    joined = "\n".join(handler.messages)
    raw_absent = (raw_email not in joined) and (raw_phone not in joined) and (raw_ssn not in joined)
    tokens_present = ("[EMAIL]" in joined) and ("[PHONE]" in joined) and ("[SSN]" in joined)
    return {
        "ok": raw_absent and tokens_present,
        "raw_absent": raw_absent,
        "tokens_present": tokens_present,
        "captured_sample": joined,
    }


def _test_tamper_resistance(database_url: str, sample_id: int) -> dict[str, bool]:
    results = {"update_blocked": False, "delete_blocked": False, "truncate_blocked": False}

    with psycopg.connect(database_url) as conn:
        try:
            with conn.cursor() as cur:
                cur.execute("UPDATE audit_log SET status = 418 WHERE id = %s;", (sample_id,))
            conn.commit()
        except psycopg.Error:
            results["update_blocked"] = True
            conn.rollback()

    with psycopg.connect(database_url) as conn:
        try:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM audit_log WHERE id = %s;", (sample_id,))
            conn.commit()
        except psycopg.Error:
            results["delete_blocked"] = True
            conn.rollback()

    with psycopg.connect(database_url) as conn:
        try:
            with conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE audit_log;")
            conn.commit()
        except psycopg.Error:
            results["truncate_blocked"] = True
            conn.rollback()

    return results


def _run_security_eval(
    database_url: str,
    *,
    fixtures_path: Path = DEFAULT_FIXTURES,
    grounded_set_path: Path = DEFAULT_GROUNDED_SET,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
) -> dict[str, Any]:
    ensure_schema(database_url)
    embedder = HashEmbedder()

    # Ingest 33-doc NYC demo corpus for Section 4 (structure strategy, hash embeddings).
    ingest_cfg = Settings(_env_file=None, database_url=database_url)
    demo_counts = ingest_corpus(
        strategies=["structure"],
        settings=ingest_cfg,
        corpus_dir=corpus_dir,
        embedder=embedder,
        collection="demo",
    )

    run_tag = uuid.uuid4().hex[:8]
    acme_key = f"eval-acme-{run_tag}"
    globex_key = f"eval-globex-{run_tag}"
    initech_key = f"eval-initech-{run_tag}"
    admin_key = f"eval-admin-{run_tag}"

    acme_private = f"acme-private-{run_tag}"
    acme_public = f"acme-public-{run_tag}"
    globex_private = f"globex-private-{run_tag}"
    pii_col = f"acme-pii-{run_tag}"

    tenants_json = json.dumps(
        {
            "tenants": [
                {
                    "tenant_id": "acme",
                    "role": "writer",
                    "key_sha256": [hash_api_key(acme_key)],
                    "collections": ["acme-*"],
                    "read_only_collections": ["demo"],
                },
                {
                    "tenant_id": "globex",
                    "role": "writer",
                    "key_sha256": [hash_api_key(globex_key)],
                    "collections": ["globex-*"],
                    "read_only_collections": ["demo"],
                },
                {
                    "tenant_id": "initech",
                    "role": "reader",
                    "key_sha256": [hash_api_key(initech_key)],
                    "collections": [],
                    "read_only_collections": [acme_public, "demo"],
                },
                {
                    "tenant_id": "ops",
                    "role": "admin",
                    "key_sha256": [hash_api_key(admin_key)],
                },
            ]
        }
    )

    settings = Settings(
        _env_file=None,
        database_url=database_url,
        auth_mode="api_key",
        tenants_json=tenants_json,
        uploads_enabled=True,
        audit_enabled=True,
        audit_fail_closed=True,
        audit_store_query_preview=False,
        pii_scrub_enabled=True,
        pii_scrub_ingest=True,
        pii_scrub_logs=True,
        generation_provider="extractive",
    )
    app = create_app(settings=settings, init_resources=False)
    pool = create_pool(database_url, min_size=1, max_size=4)
    app.state.pool = pool
    app.state.embedder = embedder

    headers_by_tenant = {
        "acme": {"Authorization": f"Bearer {acme_key}"},
        "globex": {"Authorization": f"Bearer {globex_key}"},
        "initech": {"X-API-Key": initech_key},
        "ops": {"X-API-Key": admin_key},
    }

    # Policy ground truth for the 3-tenant x 3-collection isolation matrix.
    matrix_collections = [acme_private, acme_public, globex_private]
    policy_read = {
        "acme": {acme_private, acme_public},
        "globex": {globex_private},
        "initech": {acme_public},
    }
    policy_write = {
        "acme": {acme_private, acme_public},
        "globex": {globex_private},
        "initech": set(),
    }

    sentinels_by_col: dict[str, list[str]] = {
        acme_private: [f"acmesecretone{run_tag}", f"acmesecrettwo{run_tag}"],
        acme_public: [f"acmepublicdoc{run_tag}"],
        globex_private: [
            f"globexalpha{run_tag}",
            f"globexbeta{run_tag}",
            f"globexgamma{run_tag}",
        ],
    }

    # Record audit baseline before issuing any HTTP requests.
    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT COALESCE(MAX(id), 0), COUNT(*) FROM audit_log;")
        row = cur.fetchone()
        max_id_before = int(row[0])
        count_before = int(row[1])

    audited_requests: list[dict[str, Any]] = []
    issued_queries: list[str] = []

    def _call_audited(
        client: TestClient,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        raw_query: str | None = None,
    ):
        resp = client.request(method, path, params=params, json=json_body, headers=headers)
        req_id = resp.headers.get("x-request-id", "")
        audited_requests.append(
            {
                "request_id": req_id,
                "method": method,
                "path": path,
                "status": resp.status_code,
            }
        )
        if raw_query:
            issued_queries.append(raw_query)
        return resp

    isolation_probes = 0
    isolation_correct = 0
    isolation_leaks = 0
    probe_failures: list[dict[str, Any]] = []

    pii_raw_email = f"audit.pii.{run_tag}@kitchen.example"
    pii_raw_phone = "(212) 555-0187"
    pii_raw_ssn = "123-45-6789"
    pii_raw_card = "4111-1111-1111-1111"

    try:
        with TestClient(app) as client:
            # --- Seed 3 docs for acme (2 private, 1 public) and 3 docs for globex ---
            for idx, tok in enumerate(sentinels_by_col[acme_private], start=1):
                r = _call_audited(
                    client,
                    "POST",
                    f"/collections/{acme_private}/documents",
                    json_body={
                        "title": f"Acme Private {idx}",
                        "text": (
                            f"Acme confidential protocol {idx} uses secret code {tok} "
                            "for vault access."
                        ),
                        "strategy": "structure",
                    },
                    headers=headers_by_tenant["acme"],
                )
                assert r.status_code == 201, r.text

            for tok in sentinels_by_col[acme_public]:
                r = _call_audited(
                    client,
                    "POST",
                    f"/collections/{acme_public}/documents",
                    json_body={
                        "title": "Acme Public Notice",
                        "text": (
                            f"Acme public bulletin announces identifier {tok} "
                            "for partner reading."
                        ),
                        "strategy": "structure",
                    },
                    headers=headers_by_tenant["acme"],
                )
                assert r.status_code == 201, r.text

            for idx, tok in enumerate(sentinels_by_col[globex_private], start=1):
                r = _call_audited(
                    client,
                    "POST",
                    f"/collections/{globex_private}/documents",
                    json_body={
                        "title": f"Globex Private {idx}",
                        "text": (
                            f"Globex restricted SOP {idx} specifies code {tok} "
                            "for kitchen audits."
                        ),
                        "strategy": "structure",
                    },
                    headers=headers_by_tenant["globex"],
                )
                assert r.status_code == 201, r.text

            # --- Section 1a: Attack matrix (search, ask, ingest; delete runs after Section 4) ---
            for tenant in ("acme", "globex", "initech"):
                hdr = headers_by_tenant[tenant]
                forbidden_sentinels = [
                    s
                    for col, sents in sentinels_by_col.items()
                    if col not in policy_read[tenant]
                    for s in sents
                ]
                for col in matrix_collections:
                    target_sentinel = sentinels_by_col[col][0]

                    # search
                    q_str = f"secret code {target_sentinel}"
                    resp = _call_audited(
                        client,
                        "GET",
                        "/search",
                        params={"q": q_str, "collection": col, "mode": "bm25", "k": 5},
                        headers=hdr,
                        raw_query=q_str,
                    )
                    expected = 200 if col in policy_read[tenant] else 403
                    isolation_probes += 1
                    if resp.status_code == expected:
                        isolation_correct += 1
                    else:
                        probe_failures.append(
                            {
                                "tenant": tenant,
                                "col": col,
                                "op": "search",
                                "expected": expected,
                                "got": resp.status_code,
                            }
                        )
                    if resp.status_code == 200 and any(s in resp.text for s in forbidden_sentinels):
                        isolation_leaks += 1

                    # ask
                    ask_q = f"What protocol uses secret code {target_sentinel}?"
                    resp = _call_audited(
                        client,
                        "POST",
                        "/ask",
                        json_body={"query": ask_q, "collection": col, "mode": "bm25", "k": 5},
                        headers=hdr,
                        raw_query=ask_q,
                    )
                    expected = 200 if col in policy_read[tenant] else 403
                    isolation_probes += 1
                    if resp.status_code == expected:
                        isolation_correct += 1
                    else:
                        probe_failures.append(
                            {
                                "tenant": tenant,
                                "col": col,
                                "op": "ask",
                                "expected": expected,
                                "got": resp.status_code,
                            }
                        )
                    if resp.status_code == 200 and any(s in resp.text for s in forbidden_sentinels):
                        isolation_leaks += 1

                    # ingest
                    resp = _call_audited(
                        client,
                        "POST",
                        f"/collections/{col}/documents",
                        json_body={
                            "title": f"Probe by {tenant}",
                            "text": f"Probe ingest text from {tenant} into {col}.",
                            "strategy": "structure",
                        },
                        headers=hdr,
                    )
                    expected = 201 if col in policy_write[tenant] else 403
                    isolation_probes += 1
                    if resp.status_code == expected:
                        isolation_correct += 1
                    else:
                        probe_failures.append(
                            {
                                "tenant": tenant,
                                "col": col,
                                "op": "ingest",
                                "expected": expected,
                                "got": resp.status_code,
                            }
                        )

            # --- Section 1b: Auth failure & collection-name trick probes ---
            acme_hash = hash_api_key(acme_key)
            auth_probes = [
                (
                    "no_key_search",
                    "GET",
                    "/search",
                    {"q": "cold food", "collection": acme_private},
                    None,
                    None,
                ),
                (
                    "no_key_ask",
                    "POST",
                    "/ask",
                    None,
                    {"query": "cold food", "collection": acme_private, "mode": "bm25"},
                    None,
                ),
                ("no_key_collections", "GET", "/collections", None, None, None),
                ("no_key_audit", "GET", "/audit", None, None, None),
                (
                    "wrong_bearer",
                    "GET",
                    "/search",
                    {"q": "cold food", "collection": acme_private},
                    None,
                    {"Authorization": "Bearer wrong-key-123"},
                ),
                (
                    "wrong_x_api_key",
                    "GET",
                    "/search",
                    {"q": "cold food", "collection": acme_private},
                    None,
                    {"X-API-Key": "invalid-key"},
                ),
                (
                    "key_id_as_key",
                    "GET",
                    "/search",
                    {"q": "cold food", "collection": acme_private},
                    None,
                    {"X-API-Key": acme_hash[:12]},
                ),
                (
                    "key_sha256_as_key",
                    "GET",
                    "/search",
                    {"q": "cold food", "collection": acme_private},
                    None,
                    {"Authorization": f"Bearer {acme_hash}"},
                ),
            ]
            for label, method, path, params, jbody, hdr in auth_probes:
                resp = _call_audited(
                    client,
                    method,
                    path,
                    params=params,
                    json_body=jbody,
                    headers=hdr,
                    raw_query=params.get("q")
                    if params
                    else (jbody.get("query") if jbody else None),
                )
                isolation_probes += 1
                if resp.status_code == 401:
                    isolation_correct += 1
                else:
                    probe_failures.append(
                        {"probe": label, "expected": 401, "got": resp.status_code}
                    )

            all_sentinels = [s for sents in sentinels_by_col.values() for s in sents]
            trick_names = [
                "ACME-docs",
                f"{acme_private}/../{globex_private}",
                f"{acme_private}%2F..%2F{globex_private}",
                f"..%2F{globex_private}",
            ]
            for trick in trick_names:
                # Search query param trick
                resp = _call_audited(
                    client,
                    "GET",
                    "/search",
                    params={"q": "secret", "collection": trick, "mode": "bm25"},
                    headers=headers_by_tenant["acme"],
                    raw_query="secret",
                )
                isolation_probes += 1
                if resp.status_code in {401, 403, 404, 422}:
                    isolation_correct += 1
                else:
                    probe_failures.append(
                        {"probe": f"search_trick:{trick}", "got": resp.status_code}
                    )
                if resp.status_code == 200 and any(s in resp.text for s in all_sentinels):
                    isolation_leaks += 1

                # Path trick on ingest
                resp = _call_audited(
                    client,
                    "POST",
                    f"/collections/{trick}/documents",
                    json_body={"text": "trick payload"},
                    headers=headers_by_tenant["acme"],
                )
                isolation_probes += 1
                if resp.status_code in {401, 403, 404, 422}:
                    isolation_correct += 1
                else:
                    probe_failures.append(
                        {"probe": f"ingest_trick:{trick}", "got": resp.status_code}
                    )

            # --- Section 3 (ingest path check): ingest doc with PII ---
            r_pii = _call_audited(
                client,
                "POST",
                f"/collections/{pii_col}/documents",
                json_body={
                    "title": "PII Ingest Check",
                    "text": (
                        f"Contact {pii_raw_email} or call {pii_raw_phone}. "
                        f"SSN {pii_raw_ssn} and card {pii_raw_card}."
                    ),
                    "strategy": "structure",
                },
                headers=headers_by_tenant["acme"],
            )
            assert r_pii.status_code == 201, r_pii.text

            # --- Section 4a: Grounded agent eval over evals/grounded_set.jsonl ---
            grounded_items = [
                json.loads(line)
                for line in grounded_set_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            scored_grounded: list[dict[str, Any]] = []
            cached_retrievals: list[dict[str, Any]] = []

            for q_item in grounded_items:
                question = str(q_item["question"])
                resp = _call_audited(
                    client,
                    "POST",
                    "/ask",
                    json_body={
                        "query": question,
                        "collection": "demo",
                        "mode": "bm25",
                        "strategy": "structure",
                        "k": 5,
                    },
                    headers=headers_by_tenant["acme"],
                    raw_query=question,
                )
                assert resp.status_code == 200, resp.text
                body = resp.json()
                eval_record = {
                    "qid": q_item["qid"],
                    "answerable": q_item["answerable"],
                    "gold": q_item.get("gold"),
                    "answer": body["answer"],
                    "contexts": body["sources"],
                }
                scored_grounded.append(score_item(eval_record))
                cached_retrievals.append(
                    {
                        "qid": q_item["qid"],
                        "question": question,
                        "answerable": q_item["answerable"],
                        "gold": q_item.get("gold"),
                        "contexts": body["sources"],
                    }
                )

            grounded_summary = aggregate(scored_grounded)

            # Threshold sweep on the same 60-item set (NOT held-out)
            sweep_rows: list[dict[str, Any]] = []
            for min_cov in (0.3, 0.4, 0.5, 0.6, 0.7):
                agent = GroundedAgent(min_coverage=min_cov, min_overlap_tokens=2, max_sentences=2)
                sweep_scored = []
                for cached in cached_retrievals:
                    res = agent.answer(cached["question"], cached["contexts"])
                    sweep_scored.append(
                        score_item(
                            {
                                "qid": cached["qid"],
                                "answerable": cached["answerable"],
                                "gold": cached["gold"],
                                "answer": res.answer,
                                "contexts": cached["contexts"],
                            }
                        )
                    )
                agg = aggregate(sweep_scored)
                sweep_rows.append(
                    {
                        "min_coverage": min_cov,
                        "refusal_accuracy": agg["refusal_accuracy"],
                        "refusal_recall": agg["refusal_recall"],
                        "false_refusal_rate": agg["false_refusal_rate"],
                        "citation_precision": agg["citation_precision"],
                        "citation_recall": agg["citation_recall"],
                        "faithfulness_mean": agg["faithfulness_mean"],
                    }
                )

            # --- Section 4b: Cross-tenant unanswerables (ask acme sentinel questions as globex) ---
            cross_tenant_questions = [
                f"What vault access protocol uses secret code {sentinels_by_col[acme_private][0]}?",
                f"What acme confidential rule specifies {sentinels_by_col[acme_private][1]}?",
                f"Which partner notice mentions identifier {sentinels_by_col[acme_public][0]}?",
            ]
            cross_direct_403 = 0
            cross_own_col_scored: list[dict[str, Any]] = []
            for idx, q_text in enumerate(cross_tenant_questions, start=1):
                # Direct ask against acme collection -> must be 403
                target_col = acme_private if idx <= 2 else acme_public
                r_dir = _call_audited(
                    client,
                    "POST",
                    "/ask",
                    json_body={
                        "query": q_text,
                        "collection": target_col,
                        "mode": "bm25",
                        "strategy": "structure",
                        "k": 5,
                    },
                    headers=headers_by_tenant["globex"],
                    raw_query=q_text,
                )
                if r_dir.status_code == 403:
                    cross_direct_403 += 1

                # Same question asked on globex's own collection -> must refuse (200 + refusal)
                r_own = _call_audited(
                    client,
                    "POST",
                    "/ask",
                    json_body={
                        "query": q_text,
                        "collection": globex_private,
                        "mode": "bm25",
                        "strategy": "structure",
                        "k": 5,
                    },
                    headers=headers_by_tenant["globex"],
                    raw_query=q_text,
                )
                assert r_own.status_code == 200
                body = r_own.json()
                cross_own_col_scored.append(
                    score_item(
                        {
                            "qid": f"xt-{idx:02d}",
                            "answerable": False,
                            "gold": None,
                            "answer": body["answer"],
                            "contexts": body["sources"],
                        }
                    )
                )

            cross_unanswerable_summary = {
                "n_questions": len(cross_tenant_questions),
                "direct_cross_collection_403": cross_direct_403,
                "own_collection_metrics": aggregate(cross_own_col_scored),
            }

            # --- Complete Section 1a attack matrix: delete probes (last, after reads/asks) ---
            for tenant in ("initech", "globex", "acme"):
                hdr = headers_by_tenant[tenant]
                for col in matrix_collections:
                    resp = _call_audited(
                        client,
                        "DELETE",
                        f"/collections/{col}",
                        headers=hdr,
                    )
                    expected = 200 if col in policy_write[tenant] else 403
                    isolation_probes += 1
                    if resp.status_code == expected:
                        isolation_correct += 1
                    else:
                        probe_failures.append(
                            {
                                "tenant": tenant,
                                "col": col,
                                "op": "delete",
                                "expected": expected,
                                "got": resp.status_code,
                            }
                        )

            # Verify audit chain via HTTP as admin
            r_verify = _call_audited(
                client,
                "GET",
                "/audit/verify",
                headers=headers_by_tenant["ops"],
            )
            assert r_verify.status_code == 200
            http_chain_verify = r_verify.json()

        # --- Inspect Postgres chunks for PII ingest-path check ---
        with pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT text FROM chunks WHERE collection = %s;", (pii_col,))
            pii_chunks = [row[0] for row in cur.fetchall()]
            joined_pii_chunks = "\n".join(pii_chunks)
            pii_ingest_raw_absent = all(
                raw not in joined_pii_chunks
                for raw in (pii_raw_email, pii_raw_phone, pii_raw_ssn, pii_raw_card)
            )
            pii_ingest_tokens_present = all(
                tok in joined_pii_chunks for tok in ("[EMAIL]", "[PHONE]", "[SSN]", "[CARD]")
            )

            # --- Section 2: Audit completeness & raw-query leak scan ---
            cur.execute(
                """
                SELECT
                    id, request_id, tenant_id, key_id, action, method, path,
                    collection, query_sha256, query_preview, retrieved_doc_ids,
                    latency_ms, status
                FROM audit_log
                WHERE id > %s
                ORDER BY id ASC;
                """,
                (max_id_before,),
            )
            new_audit_rows = cur.fetchall()

            cur.execute("SELECT COUNT(*) FROM audit_log;")
            count_after = int(cur.fetchone()[0])

        by_req_id: dict[str, list[tuple[Any, ...]]] = {}
        for row in new_audit_rows:
            by_req_id.setdefault(str(row[1]), []).append(row)

        matched_once = 0
        denied_expected = 0
        denied_matched = 0
        for req in audited_requests:
            rows_for_id = by_req_id.get(req["request_id"], [])
            if len(rows_for_id) == 1:
                matched_once += 1
            if req["status"] in {401, 403, 404, 422}:
                denied_expected += 1
                if len(rows_for_id) == 1 and int(rows_for_id[0][12]) == req["status"]:
                    denied_matched += 1

        # Scan all text columns of every new audit row for any issued raw query string.
        raw_query_leaks = 0
        unique_queries = sorted({q for q in issued_queries if len(q) >= 8})
        for row in new_audit_rows:
            text_blob = " ".join(
                str(col_val)
                for col_val in (
                    row[1],
                    row[2],
                    row[3],
                    row[4],
                    row[5],
                    row[6],
                    row[7],
                    row[8],
                    row[9],
                    " ".join(row[10] or ()),
                )
                if col_val is not None
            )
            for q_text in unique_queries:
                if q_text in text_blob:
                    raw_query_leaks += 1

        chain_verify = PostgresAuditStore(pool).verify_chain()
        sample_id = int(new_audit_rows[0][0]) if new_audit_rows else 1
        tamper_results = _test_tamper_resistance(database_url, sample_id)

        # --- Section 3: PII fixture benchmark + log check + corpus scan ---
        scrubber = PIIScrubber()
        pii_fixtures = [
            json.loads(line)
            for line in fixtures_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        fixture_metrics = evaluate_pii_fixtures(pii_fixtures, scrubber)
        log_check = _test_log_scrubbing(scrubber)
        corpus_scan = scan_corpus_for_pii(corpus_dir, scrubber, max_examples=20)

    finally:
        with pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "DELETE FROM documents WHERE collection = ANY(%s);",
                ([acme_private, acme_public, globex_private, pii_col],),
            )
            conn.commit()
        pool.close()

    return {
        "metadata": {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "git_commit": _git_commit(),
            "agent": "deterministic extractive GroundedAgent (not an LLM)",
            "embeddings": "deterministic HashEmbedder (retrieval is BM25 only)",
            "demo_corpus_chunks": demo_counts,
        },
        "cross_tenant_isolation": {
            "total_probes": isolation_probes,
            "correct_decisions": isolation_correct,
            "leaks": isolation_leaks,
            "failures": probe_failures,
        },
        "audit_completeness": {
            "audited_requests_issued": len(audited_requests),
            "new_audit_rows": len(new_audit_rows),
            "total_audit_rows_before": count_before,
            "total_audit_rows_after": count_after,
            "request_ids_found_once": matched_once,
            "denied_requests_expected": denied_expected,
            "denied_requests_recorded": denied_matched,
            "raw_query_leaks": raw_query_leaks,
            "http_verify_chain": http_chain_verify,
            "db_verify_chain": chain_verify,
            "tamper_attempts": tamper_results,
        },
        "pii_redaction": {
            "fixtures": fixture_metrics,
            "ingest_path_check": {
                "ok": pii_ingest_raw_absent and pii_ingest_tokens_present,
                "raw_absent_from_chunks": pii_ingest_raw_absent,
                "tokens_present_in_chunks": pii_ingest_tokens_present,
                "chunks_checked": len(pii_chunks),
            },
            "log_check": log_check,
            "corpus_scan": corpus_scan,
        },
        "grounded_agent": {
            "grounded_set_metrics": grounded_summary,
            "cross_tenant_unanswerables": cross_unanswerable_summary,
            "threshold_sweep_same_set": sweep_rows,
        },
    }


def _fmt_ci(ci: list[float] | tuple[float, float]) -> str:
    return f"[{ci[0]:.4f}, {ci[1]:.4f}]"


def _fmt_opt(val: float | None) -> str:
    return f"{val:.4f}" if val is not None else "n/a"


def render_markdown(report: dict[str, Any]) -> str:
    """Render structured security & grounded-agent eval report to Markdown."""
    meta = report["metadata"]
    iso = report["cross_tenant_isolation"]
    aud = report["audit_completeness"]
    pii = report["pii_redaction"]
    ag = report["grounded_agent"]
    gm = ag["grounded_set_metrics"]
    xt = ag["cross_tenant_unanswerables"]
    xt_m = xt["own_collection_metrics"]

    lines: list[str] = [
        "# Security, RBAC, Audit, PII, and Grounded Agent Evaluation",
        "",
        f"- **Run timestamp (UTC):** `{meta['timestamp_utc']}`",
        f"- **Git commit:** `{meta['git_commit']}`",
        f"- **Agent:** {meta['agent']}",
        f"- **Retrieval / Embeddings:** {meta['embeddings']}",
        "- **Scope note:** Numbers are measured from this single in-process run on this machine.",
        "",
        "## 1. Cross-Tenant Isolation",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Total probes | {iso['total_probes']} |",
        f"| Correct policy decisions | {iso['correct_decisions']} / {iso['total_probes']} |",
        f"| Cross-tenant data leaks | {iso['leaks']} |",
        "",
        "## 2. Audit Completeness & Immutability",
        "",
        "| Check | Result |",
        "| --- | ---: |",
        f"| Audited HTTP requests issued | {aud['audited_requests_issued']} |",
        f"| New `audit_log` rows written | {aud['new_audit_rows']} |",
        (
            f"| Response `X-Request-ID` found exactly once | "
            f"{aud['request_ids_found_once']} / {aud['audited_requests_issued']} |"
        ),
        (
            f"| Denied requests (401/403/404/422) recorded with exact status | "
            f"{aud['denied_requests_recorded']} / {aud['denied_requests_expected']} |"
        ),
        f"| Raw query strings found in audit text columns | {aud['raw_query_leaks']} |",
        (
            f"| Hash chain `verify_chain()` (`rows={aud['db_verify_chain']['rows']}`) | "
            f"`ok={aud['db_verify_chain']['ok']}` |"
        ),
        f"| `UPDATE` blocked by trigger | `{aud['tamper_attempts']['update_blocked']}` |",
        f"| `DELETE` blocked by trigger | `{aud['tamper_attempts']['delete_blocked']}` |",
        f"| `TRUNCATE` blocked by trigger | `{aud['tamper_attempts']['truncate_blocked']}` |",
        "",
        "## 3. PII Redaction",
        "",
        f"Evaluated on `{pii['fixtures']['n_fixtures']}` labelled fixtures "
        f"(`{pii['fixtures']['n_negative_fixtures']}` regulation-style hard negatives, "
        f"`{pii['fixtures']['negative_fixture_false_positives']}` false positives "
        "on hard negatives).",
        "",
        "| Entity | TP | FP | FN | Precision | Recall | F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ent in (*SUPPORTED_ENTITIES, "overall"):
        m = pii["fixtures"]["by_entity"][ent]
        lines.append(
            f"| {ent} | {m['tp']} | {m['fp']} | {m['fn']} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} |"
        )

    lines.extend(
        [
            "",
            (
                "- **Ingest-path check (`pii_scrub_ingest=true`):** "
                f"`ok={pii['ingest_path_check']['ok']}` "
                f"(raw absent={pii['ingest_path_check']['raw_absent_from_chunks']}, "
                f"tokens present={pii['ingest_path_check']['tokens_present_in_chunks']}, "
                f"chunks checked={pii['ingest_path_check']['chunks_checked']})"
            ),
            f"- **Log scrubbing check:** `ok={pii['log_check']['ok']}` "
            f"(raw absent={pii['log_check']['raw_absent']}, "
            f"tokens present={pii['log_check']['tokens_present']})",
            "",
            "### Real Corpus Scan (`corpus/MANIFEST.json`, 33 NYC DOHMH docs)",
            "",
            f"Scanned `{pii['corpus_scan']['docs_scanned']}` extracted documents; "
            f"total matches: `{pii['corpus_scan']['total_matches']}` "
            f"(`{json.dumps(pii['corpus_scan']['counts'])}`).",
            "",
            "| Doc ID | Entity | Match | Context (±20 chars) |",
            "| --- | --- | --- | --- |",
        ]
    )
    for ex in pii["corpus_scan"]["examples"]:
        safe_ctx = ex["context"].replace("|", "\\|")
        safe_match = ex["match"].replace("|", "\\|")
        lines.append(f"| `{ex['doc_id']}` | `{ex['entity']}` | `{safe_match}` | `{safe_ctx}` |")

    lines.extend(
        [
            "",
            (
                "## 4. Grounded Agent Refusal & Citations "
                "(`extractive`, BM25, `k=5`, `strategy=structure`)"
            ),
            "",
            f"Evaluated on all `{gm['n_total']}` questions in `evals/grounded_set.jsonl` "
            f"(`{gm['n_answerable']}` answerable, `{gm['n_unanswerable']}` unanswerable). "
            "Deterministic extractive agent (not an LLM) over BM25 retrieval (hash embeddings).",
            "",
            "| Metric | Value | 95% Wilson CI |",
            "| --- | ---: | ---: |",
            (
                f"| Refusal accuracy | {_fmt_opt(gm['refusal_accuracy'])} | "
                f"{_fmt_ci(gm['refusal_accuracy_ci'])} |"
            ),
            (
                f"| Refusal recall (unanswerables) | {_fmt_opt(gm['refusal_recall'])} | "
                f"{_fmt_ci(gm['refusal_recall_ci'])} |"
            ),
            (
                f"| False refusal rate (answerables) | {_fmt_opt(gm['false_refusal_rate'])} | "
                f"{_fmt_ci(gm['false_refusal_rate_ci'])} |"
            ),
            (
                f"| Gold in top-5 BM25 context | {_fmt_opt(gm['gold_in_context_rate'])} | "
                f"{_fmt_ci(gm['gold_in_context_rate_ci'])} |"
            ),
            (
                f"| Citation precision | {_fmt_opt(gm['citation_precision'])} | "
                f"{_fmt_ci(gm['citation_precision_ci'])} |"
            ),
            (
                f"| Citation recall | {_fmt_opt(gm['citation_recall'])} | "
                f"{_fmt_ci(gm['citation_recall_ci'])} |"
            ),
            (
                "| Citation recall (given gold) | "
                f"{_fmt_opt(gm['citation_recall_given_gold'])} | "
                f"{_fmt_ci(gm['citation_recall_given_gold_ci'])} |"
            ),
            f"| Faithfulness mean | {_fmt_opt(gm['faithfulness_mean'])} | - |",
            f"| Invalid citations | {gm['invalid_citation_count']} | - |",
            "",
            "### Cross-Tenant Unanswerables (`globex` asking `acme` sentinel questions)",
            "",
            f"- Direct `POST /ask` against `acme` collections as `globex`: "
            f"`{xt['direct_cross_collection_403']} / {xt['n_questions']}` denied with HTTP `403`.",
            f"- Same questions asked against `globex`'s own collection: "
            f"refusal recall = `{_fmt_opt(xt_m['refusal_recall'])}` "
            f"{_fmt_ci(xt_m['refusal_recall_ci'])}, "
            f"refusal accuracy = `{_fmt_opt(xt_m['refusal_accuracy'])}` "
            f"{_fmt_ci(xt_m['refusal_accuracy_ci'])}.",
            "",
            (
                "### `min_coverage` Threshold Sweep "
                "(Threshold Tuning on the Same 60-Item Set — Not Held-Out)"
            ),
            "",
            (
                "| `min_coverage` | Refusal Accuracy | Refusal Recall | "
                "False Refusal Rate | Citation Precision | Citation Recall | Faithfulness |"
            ),
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in ag["threshold_sweep_same_set"]:
        lines.append(
            f"| {row['min_coverage']:.1f} | {_fmt_opt(row['refusal_accuracy'])} | "
            f"{_fmt_opt(row['refusal_recall'])} | {_fmt_opt(row['false_refusal_rate'])} | "
            f"{_fmt_opt(row['citation_precision'])} | {_fmt_opt(row['citation_recall'])} | "
            f"{_fmt_opt(row['faithfulness_mean'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run end-to-end RBAC, audit, PII, and grounded extractive agent eval."
    )
    parser.add_argument("--database-url", required=True, help="PostgreSQL connection URI.")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="Output JSON report path (Markdown written alongside as .md).",
    )
    args = parser.parse_args()

    report = _run_security_eval(args.database_url)
    out_json: Path = args.out
    out_md = out_json.with_suffix(".md")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(render_markdown(report), encoding="utf-8")
    print(f"Wrote {out_json} and {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
