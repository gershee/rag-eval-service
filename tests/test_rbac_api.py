"""Unit tests for multi-tenant RBAC, audit middleware, /audit API, and extractive /ask."""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.audit import AuditEvent, MemoryAuditStore, query_sha256
from app.auth import COLLECTION_DENIED_DETAIL, hash_api_key
from app.config import Settings
from app.main import create_app


class _DummyEmbedder:
    def embed_documents(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        return [[0.1] * 384 for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        return [0.1] * 384


class _MockCollectionsPool:
    """Minimal mock pool supporting /collections listing and document uploads/deletes."""

    def __init__(self, collections: list[str]) -> None:
        self.collections = list(collections)

    class _Cursor:
        def __init__(self, pool: _MockCollectionsPool) -> None:
            self.pool = pool
            self._rows: list[tuple] = []
            self.rowcount = 0

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute(self, query: str, params=None) -> None:
            q = " ".join(str(query).split())
            if "SELECT collection, COUNT(*) FROM documents" in q:
                self._rows = [(c, 1) for c in self.pool.collections]
            elif "SELECT collection, strategy, COUNT(*) FROM chunks" in q:
                self._rows = [(c, "structure", 2) for c in self.pool.collections]
            elif "SELECT COUNT(*) FROM documents WHERE collection = %s AND doc_id <> %s" in q:
                self._rows = [(0,)]
            elif "SELECT COUNT(*) FROM documents WHERE collection = %s" in q:
                self._rows = [(1,)]
            elif "SELECT strategy, COUNT(*) FROM chunks WHERE collection = %s" in q:
                self._rows = [("structure", 1)]
            elif q.startswith("DELETE FROM documents WHERE collection = %s"):
                self.rowcount = 1
            else:
                self._rows = []

        def executemany(self, _query: str, _rows: list[tuple]) -> None:
            pass

        def fetchone(self):
            return self._rows[0] if self._rows else (0,)

        def fetchall(self):
            return self._rows

    class _Conn:
        def __init__(self, pool: _MockCollectionsPool) -> None:
            self.pool = pool

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def cursor(self):
            return _MockCollectionsPool._Cursor(self.pool)

        def commit(self) -> None:
            pass

    def connection(self):
        return self._Conn(self)


def _tenants_json() -> str:
    return json.dumps(
        {
            "tenants": [
                {
                    "tenant_id": "acme",
                    "role": "writer",
                    "key_sha256": [hash_api_key("acme-key")],
                    "collections": ["acme-*"],
                    "read_only_collections": ["demo"],
                },
                {
                    "tenant_id": "globex",
                    "role": "writer",
                    "key_sha256": [hash_api_key("globex-key")],
                    "collections": ["globex-*"],
                },
                {
                    "tenant_id": "reader1",
                    "role": "reader",
                    "key_sha256": [hash_api_key("reader-key")],
                    "read_only_collections": ["acme-docs", "demo"],
                },
                {
                    "tenant_id": "ops",
                    "role": "admin",
                    "key_sha256": [hash_api_key("admin-key")],
                },
            ]
        }
    )


def _make_rbac_app(
    monkeypatch: pytest.MonkeyPatch,
    *,
    audit_fail_closed: bool = True,
    generation_provider: str = "extractive",
) -> tuple[Any, MemoryAuditStore]:
    fake_hits = [
        {
            "chunk_id": 10,
            "collection": "acme-docs",
            "doc_id": "acme-handbook",
            "strategy": "structure",
            "ordinal": 0,
            "text": "Cold food must be held at 41 degrees Fahrenheit or below at all times.",
            "char_start": 0,
            "char_end": 70,
            "title": "Acme Handbook",
            "url": "",
            "format": "txt",
            "score": 0.9,
            "vector_score": None,
            "bm25_score": 0.9,
        },
        {
            "chunk_id": 11,
            "collection": "acme-docs",
            "doc_id": "acme-handbook",
            "strategy": "structure",
            "ordinal": 1,
            "text": "Handwashing requires scrubbing with soap for 20 seconds.",
            "char_start": 71,
            "char_end": 127,
            "title": "Acme Handbook",
            "url": "",
            "format": "txt",
            "score": 0.5,
            "vector_score": None,
            "bm25_score": 0.5,
        },
        {
            "chunk_id": 12,
            "collection": "acme-docs",
            "doc_id": "acme-sop-2",
            "strategy": "structure",
            "ordinal": 0,
            "text": "Sanitize counters every shift.",
            "char_start": 0,
            "char_end": 30,
            "title": "Acme SOP 2",
            "url": "",
            "format": "txt",
            "score": 0.3,
            "vector_score": None,
            "bm25_score": 0.3,
        },
    ]
    monkeypatch.setattr("app.main.search_bm25", lambda *_a, **_kw: fake_hits)
    monkeypatch.setattr("app.main.search_hybrid", lambda *_a, **_kw: fake_hits)

    settings = Settings(
        _env_file=None,
        auth_mode="api_key",
        tenants_json=_tenants_json(),
        uploads_enabled=True,
        audit_fail_closed=audit_fail_closed,
        generation_provider=generation_provider,  # type: ignore[arg-type]
    )
    app = create_app(settings=settings, init_resources=False)
    app.state.pool = _MockCollectionsPool(["acme-docs", "globex-docs", "demo"])
    app.state.embedder = _DummyEmbedder()
    store = MemoryAuditStore()
    app.state.audit_store = store
    return app, store


def test_create_app_fails_fast_when_api_key_without_tenants() -> None:
    settings = Settings(_env_file=None, auth_mode="api_key")
    with pytest.raises(ValueError, match="AUTH_MODE=api_key"):
        create_app(settings=settings, init_resources=False)


def test_rbac_auth_isolation_audit_and_extractive_ask(monkeypatch: pytest.MonkeyPatch) -> None:
    app, store = _make_rbac_app(monkeypatch)
    acme_hdr = {"Authorization": "Bearer acme-key"}
    reader_hdr = {"X-API-Key": "reader-key"}
    admin_hdr = {"X-API-Key": "admin-key"}

    seen_request_ids: list[str] = []

    with TestClient(app) as client:
        # 401 no key & bad key
        r_no_key = client.get("/search", params={"q": "cold food", "collection": "acme-docs"})
        assert r_no_key.status_code == 401
        assert r_no_key.headers["www-authenticate"] == "Bearer"
        seen_request_ids.append(r_no_key.headers["x-request-id"])

        r_bad_key = client.get(
            "/search",
            params={"q": "cold food", "collection": "acme-docs"},
            headers={"Authorization": "Bearer nope"},
        )
        assert r_bad_key.status_code == 401
        seen_request_ids.append(r_bad_key.headers["x-request-id"])

        # Tenant A searches own collection -> 200
        raw_query = "secret cold food temperature query"
        r_own = client.get(
            "/search",
            params={"q": raw_query, "collection": "acme-docs", "mode": "bm25"},
            headers={**acme_hdr, "X-Request-ID": "custom-req-0001"},
        )
        assert r_own.status_code == 200
        assert r_own.headers["x-request-id"] == "custom-req-0001"
        seen_request_ids.append("custom-req-0001")

        # Tenant A searches tenant B collection -> 403
        r_cross = client.get(
            "/search",
            params={"q": "cold food", "collection": "globex-docs", "mode": "bm25"},
            headers=acme_hdr,
        )
        assert r_cross.status_code == 403
        assert r_cross.json()["detail"] == COLLECTION_DENIED_DETAIL
        seen_request_ids.append(r_cross.headers["x-request-id"])

        # Tenant A ingests into tenant B -> 403
        r_ing_b = client.post(
            "/collections/globex-docs/documents",
            json={"text": "hello world"},
            headers=acme_hdr,
        )
        assert r_ing_b.status_code == 403
        assert r_ing_b.json()["detail"] == COLLECTION_DENIED_DETAIL
        seen_request_ids.append(r_ing_b.headers["x-request-id"])

        # Reader ingests -> 403
        r_reader_ing = client.post(
            "/collections/acme-docs/documents",
            json={"text": "hello world"},
            headers=reader_hdr,
        )
        assert r_reader_ing.status_code == 403
        seen_request_ids.append(r_reader_ing.headers["x-request-id"])

        # /collections filtered per tenant
        r_cols_acme = client.get("/collections", headers=acme_hdr)
        assert r_cols_acme.status_code == 200
        assert [c["name"] for c in r_cols_acme.json()["collections"]] == ["acme-docs", "demo"]
        seen_request_ids.append(r_cols_acme.headers["x-request-id"])

        r_cols_admin = client.get("/collections", headers=admin_hdr)
        assert r_cols_admin.status_code == 200
        assert [c["name"] for c in r_cols_admin.json()["collections"]] == [
            "acme-docs",
            "demo",
            "globex-docs",
        ]
        seen_request_ids.append(r_cols_admin.headers["x-request-id"])

        # Extractive /ask works offline and returns citations + refused=False
        r_ask = client.post(
            "/ask",
            json={
                "query": "What temperature must cold food be held at?",
                "collection": "acme-docs",
                "mode": "bm25",
            },
            headers=acme_hdr,
        )
        assert r_ask.status_code == 200
        ask_body = r_ask.json()
        assert ask_body["refused"] is False
        assert ask_body["citations"] == [1]
        assert "41 degrees Fahrenheit" in ask_body["answer"]
        seen_request_ids.append(r_ask.headers["x-request-id"])

        # /audit returns only own rows for non-admin
        r_audit_acme = client.get("/audit", headers=acme_hdr)
        assert r_audit_acme.status_code == 200
        acme_audit = r_audit_acme.json()
        assert acme_audit["tenant_scope"] == "acme"
        assert acme_audit["count"] >= 4
        assert all(rec["tenant_id"] == "acme" for rec in acme_audit["records"])
        seen_request_ids.append(r_audit_acme.headers["x-request-id"])

        # Non-admin requesting another tenant's audit -> 403
        r_audit_other = client.get("/audit", params={"tenant_id": "globex"}, headers=acme_hdr)
        assert r_audit_other.status_code == 403
        seen_request_ids.append(r_audit_other.headers["x-request-id"])

        # Non-admin /audit/verify -> 403; admin -> 200 ok=True
        r_verify_denied = client.get("/audit/verify", headers=acme_hdr)
        assert r_verify_denied.status_code == 403
        seen_request_ids.append(r_verify_denied.headers["x-request-id"])

        r_verify_ok = client.get("/audit/verify", headers=admin_hdr)
        assert r_verify_ok.status_code == 200
        assert r_verify_ok.json()["ok"] is True
        seen_request_ids.append(r_verify_ok.headers["x-request-id"])

        # Admin sees all audit rows
        r_audit_admin = client.get("/audit", headers=admin_hdr)
        assert r_audit_admin.status_code == 200
        admin_audit = r_audit_admin.json()
        assert admin_audit["tenant_scope"] == "all"
        tenants_present = {rec["tenant_id"] for rec in admin_audit["records"]}
        assert {"acme", "reader1", "ops", "unauthenticated"}.issubset(tenants_present)
        seen_request_ids.append(r_audit_admin.headers["x-request-id"])

        # POST /audit and DELETE /audit -> 405
        assert client.post("/audit", headers=admin_hdr).status_code == 405
        assert client.delete("/audit", headers=admin_hdr).status_code == 405

    # Every audited request produced exactly one row with matching X-Request-ID.
    all_rows = store.query(tenant_id=None, limit=500)
    assert len(all_rows) == len(seen_request_ids)
    assert {r.request_id for r in all_rows} == set(seen_request_ids)

    # Search audit row has query_sha256 == sha256(raw_query), no raw query anywhere,
    # and de-duplicated retrieved_doc_ids.
    search_rec = next(r for r in all_rows if r.request_id == "custom-req-0001")
    assert search_rec.query_sha256 == query_sha256(raw_query)
    assert search_rec.query_preview is None
    assert list(search_rec.retrieved_doc_ids) == ["acme-handbook", "acme-sop-2"]
    for rec in all_rows:
        assert raw_query not in json.dumps(rec.to_dict())

    assert store.verify_chain()["ok"] is True


def test_audit_fail_closed_returns_503(monkeypatch: pytest.MonkeyPatch) -> None:
    app, _ = _make_rbac_app(monkeypatch, audit_fail_closed=True)

    class _BrokenAuditStore:
        def append(self, _event: AuditEvent):
            raise RuntimeError("disk full")

        def has_request_id(self, _request_id: str) -> bool:
            return False

        def query(self, *_args, **_kwargs):
            return []

        def verify_chain(self):
            return {"ok": False, "rows": 0, "first_bad_id": None}

    app.state.audit_store = _BrokenAuditStore()
    with TestClient(app) as client:
        resp = client.get(
            "/search",
            params={"q": "cold food", "collection": "acme-docs", "mode": "bm25"},
            headers={"X-API-Key": "acme-key"},
        )
    assert resp.status_code == 503
    assert resp.json()["detail"] == "Audit log unavailable; request not served."


def test_auth_mode_off_blocks_audit_and_keeps_search_open(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.main.search_bm25", lambda *_a, **_kw: [])
    settings = Settings(_env_file=None, auth_mode="off")
    app = create_app(settings=settings, init_resources=False)
    app.state.pool = _MockCollectionsPool(["demo"])
    app.state.embedder = _DummyEmbedder()

    with TestClient(app) as client:
        r_search = client.get("/search", params={"q": "cold food", "mode": "bm25"})
        assert r_search.status_code == 200
        r_audit = client.get("/audit")
        assert r_audit.status_code == 403
        assert r_audit.json()["detail"] == "Audit log requires AUTH_MODE=api_key."
        r_verify = client.get("/audit/verify")
        assert r_verify.status_code == 403


def test_auth_mode_off_skips_audit_store_calls_and_returns_request_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.main.search_bm25", lambda *_a, **_kw: [])
    calls: list[str] = []

    class _SpyFailAuditStore:
        def append(self, _event: AuditEvent):
            calls.append("append")
            raise RuntimeError("should not be called")

        def has_request_id(self, _request_id: str) -> bool:
            calls.append("has_request_id")
            raise RuntimeError("should not be called")

        def query(self, *_args, **_kwargs):
            return []

        def verify_chain(self):
            return {"ok": True, "rows": 0, "first_bad_id": None}

    settings = Settings(_env_file=None, auth_mode="off", audit_enabled=True, audit_fail_closed=True)
    app = create_app(settings=settings, init_resources=False)
    app.state.pool = _MockCollectionsPool(["demo"])
    app.state.embedder = _DummyEmbedder()
    app.state.audit_store = _SpyFailAuditStore()

    with TestClient(app) as client:
        r_cols = client.get("/collections")
        assert r_cols.status_code == 200
        assert r_cols.headers["x-request-id"]

        r_search = client.get(
            "/search",
            params={"q": "cold food", "mode": "bm25"},
            headers={"X-Request-ID": "anon-req-12345"},
        )
        assert r_search.status_code == 200
        assert r_search.headers["x-request-id"] == "anon-req-12345"

        r_del = client.delete("/collections/my-docs")
        assert r_del.status_code == 403
        assert r_del.headers["x-request-id"]

    assert calls == []


def test_audit_fields_capped_and_nul_stripped(monkeypatch: pytest.MonkeyPatch) -> None:
    app, store = _make_rbac_app(monkeypatch)
    acme_hdr = {"Authorization": "Bearer acme-key"}
    long_col = "a" * 500 + "\x00" + "tail"
    long_path_col = "b" * 1000 + "%00" + "end"

    with TestClient(app) as client:
        r1 = client.get(
            "/search",
            params={"q": "cold food", "collection": long_col, "mode": "bm25"},
            headers=acme_hdr,
        )
        assert r1.status_code == 422

        r2 = client.delete(f"/collections/{long_path_col}", headers=acme_hdr)
        assert r2.status_code in (403, 422)

    rows = store.query(tenant_id=None, limit=10)
    assert len(rows) == 2
    for rec in rows:
        assert len(rec.path) <= 256
        assert "\x00" not in rec.path
        if rec.collection is not None:
            assert len(rec.collection) <= 256
            assert "\x00" not in rec.collection

    assert store.verify_chain()["ok"] is True
