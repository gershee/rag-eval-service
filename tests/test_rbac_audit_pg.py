"""Integration tests for RBAC, PII ingest scrubbing, and immutable audit_log on real Postgres."""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import uuid

import psycopg
import pytest
from fastapi.testclient import TestClient

from app.audit import PostgresAuditStore
from app.auth import hash_api_key
from app.config import Settings
from app.db import create_pool, ensure_schema
from app.main import create_app

RBAC_PG_URL = os.environ.get("RBAC_PG_URL", "").strip()

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not RBAC_PG_URL, reason="Set RBAC_PG_URL to run Postgres RBAC/audit tests."),
]


class HashEmbedder:
    """Deterministic 384-d hash embedder requiring no model weights or network."""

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


def test_ensure_schema_is_idempotent() -> None:
    ensure_schema(RBAC_PG_URL)
    ensure_schema(RBAC_PG_URL)


def test_audit_log_triggers_block_update_delete_and_truncate() -> None:
    ensure_schema(RBAC_PG_URL)
    pool = create_pool(RBAC_PG_URL, min_size=1, max_size=2)
    try:
        store = PostgresAuditStore(pool)
        from app.audit import AuditEvent

        rec = store.append(
            AuditEvent(
                request_id=f"pg-immut-{uuid.uuid4().hex[:16]}",
                tenant_id="acme",
                action="search",
                method="GET",
                path="/search",
                collection="acme-docs",
                latency_ms=1.5,
                status=200,
            )
        )
    finally:
        pool.close()

    # UPDATE must be blocked by BEFORE UPDATE trigger
    with psycopg.connect(RBAC_PG_URL) as conn:
        with pytest.raises(psycopg.Error, match="audit_log is append-only"):
            with conn.cursor() as cur:
                cur.execute("UPDATE audit_log SET status = 403 WHERE id = %s;", (rec.id,))
        conn.rollback()

    # DELETE must be blocked by BEFORE DELETE trigger
    with psycopg.connect(RBAC_PG_URL) as conn:
        with pytest.raises(psycopg.Error, match="audit_log is append-only"):
            with conn.cursor() as cur:
                cur.execute("DELETE FROM audit_log WHERE id = %s;", (rec.id,))
        conn.rollback()

    # TRUNCATE must be blocked by BEFORE TRUNCATE trigger
    with psycopg.connect(RBAC_PG_URL) as conn:
        with pytest.raises(psycopg.Error, match="audit_log is append-only"):
            with conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE audit_log;")
        conn.rollback()


def test_multi_tenant_isolation_pii_ingest_scrubbing_and_audit_completeness() -> None:
    ensure_schema(RBAC_PG_URL)
    run_tag = uuid.uuid4().hex[:8]
    col_a = f"acme-it-{run_tag}"
    col_b = f"globex-it-{run_tag}"
    sentinel_a = f"sentinelalpha{run_tag}"
    sentinel_b = f"sentinelbeta{run_tag}"

    raw_email = f"owner.{run_tag}@acme-kitchen.example"
    raw_phone = "(212) 555-0187"
    raw_ssn = "123-45-6789"

    tenants_json = json.dumps(
        {
            "tenants": [
                {
                    "tenant_id": "acme",
                    "role": "writer",
                    "key_sha256": [hash_api_key("pg-acme-key")],
                    "collections": ["acme-*"],
                },
                {
                    "tenant_id": "globex",
                    "role": "writer",
                    "key_sha256": [hash_api_key("pg-globex-key")],
                    "collections": ["globex-*"],
                },
                {
                    "tenant_id": "ops",
                    "role": "admin",
                    "key_sha256": [hash_api_key("pg-admin-key")],
                },
            ]
        }
    )

    settings = Settings(
        _env_file=None,
        database_url=RBAC_PG_URL,
        auth_mode="api_key",
        tenants_json=tenants_json,
        uploads_enabled=True,
        pii_scrub_enabled=True,
        pii_scrub_ingest=True,
        pii_scrub_logs=True,
        generation_provider="extractive",
    )
    app = create_app(settings=settings, init_resources=False)
    pool = create_pool(RBAC_PG_URL, min_size=1, max_size=4)
    app.state.pool = pool
    app.state.embedder = HashEmbedder()

    acme_hdr = {"Authorization": "Bearer pg-acme-key"}
    globex_hdr = {"Authorization": "Bearer pg-globex-key"}
    admin_hdr = {"X-API-Key": "pg-admin-key"}

    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM audit_log;")
        before_audit_rows = int(cur.fetchone()[0])

    issued_req_ids: list[str] = []
    try:
        with TestClient(app) as client:
            # 1. Tenant A ingests doc with sentinel + PII
            r1 = client.post(
                f"/collections/{col_a}/documents",
                json={
                    "title": "Acme Confidential",
                    "text": (
                        f"Acme secret token {sentinel_a}. Contact {raw_email} or "
                        f"{raw_phone} with tax ID {raw_ssn}."
                    ),
                    "strategy": "structure",
                },
                headers=acme_hdr,
            )
            assert r1.status_code == 201
            issued_req_ids.append(r1.headers["x-request-id"])
            redactions = r1.json()["ingested"][0]["pii_redactions"]
            assert redactions.get("email") == 1
            assert redactions.get("phone") == 1
            assert redactions.get("ssn") == 1

            # 2. Tenant B ingests doc with its own sentinel
            r2 = client.post(
                f"/collections/{col_b}/documents",
                json={
                    "title": "Globex Confidential",
                    "text": f"Globex secret token {sentinel_b} for internal ops.",
                    "strategy": "structure",
                },
                headers=globex_hdr,
            )
            assert r2.status_code == 201
            issued_req_ids.append(r2.headers["x-request-id"])

            # 3. Same-tenant search finds its sentinel
            r3 = client.get(
                "/search",
                params={"q": sentinel_a, "collection": col_a, "mode": "bm25"},
                headers=acme_hdr,
            )
            assert r3.status_code == 200
            issued_req_ids.append(r3.headers["x-request-id"])
            results_a = r3.json()["results"]
            assert len(results_a) >= 1
            assert sentinel_a in results_a[0]["text"]
            assert "[EMAIL]" in results_a[0]["text"]
            assert "[PHONE]" in results_a[0]["text"]
            assert "[SSN]" in results_a[0]["text"]

            # 4. Cross-tenant search returns 403
            r4 = client.get(
                "/search",
                params={"q": sentinel_b, "collection": col_b, "mode": "bm25"},
                headers=acme_hdr,
            )
            assert r4.status_code == 403
            issued_req_ids.append(r4.headers["x-request-id"])

            # 5. Tenant B finds its own sentinel
            r5 = client.get(
                "/search",
                params={"q": sentinel_b, "collection": col_b, "mode": "bm25"},
                headers=globex_hdr,
            )
            assert r5.status_code == 200
            issued_req_ids.append(r5.headers["x-request-id"])
            assert sentinel_b in r5.json()["results"][0]["text"]

            # 6. Admin verifies chain via HTTP
            r6 = client.get("/audit/verify", headers=admin_hdr)
            assert r6.status_code == 200
            issued_req_ids.append(r6.headers["x-request-id"])
            assert r6.json()["ok"] is True

        # Verify raw PII is absent from every chunk in col_a and tokens are present
        with pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT text FROM chunks WHERE collection = %s;", (col_a,))
            chunk_texts = [row[0] for row in cur.fetchall()]
            assert chunk_texts
            joined = "\n".join(chunk_texts)
            assert raw_email not in joined
            assert raw_phone not in joined
            assert raw_ssn not in joined
            assert "[EMAIL]" in joined
            assert "[PHONE]" in joined
            assert "[SSN]" in joined

            # Verify audit completeness: N requests -> N new rows with matching request_ids
            cur.execute("SELECT COUNT(*) FROM audit_log;")
            after_audit_rows = int(cur.fetchone()[0])
            assert after_audit_rows - before_audit_rows == len(issued_req_ids)

            cur.execute(
                "SELECT request_id FROM audit_log WHERE request_id = ANY(%s);",
                (issued_req_ids,),
            )
            found_ids = {row[0] for row in cur.fetchall()}
            assert found_ids == set(issued_req_ids)

        # Verify entire Postgres audit hash chain directly
        chain_check = PostgresAuditStore(pool).verify_chain()
        assert chain_check["ok"] is True
        assert chain_check["rows"] == after_audit_rows
        assert chain_check["first_bad_id"] is None
    finally:
        with pool.connection() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE collection IN (%s, %s);", (col_a, col_b))
            conn.commit()
        pool.close()
