"""Unit tests for append-only hash-chained MemoryAuditStore."""

from __future__ import annotations

from dataclasses import replace

from app.audit import GENESIS_HASH, AuditEvent, MemoryAuditStore, query_sha256


def _event(req_id: str, tenant_id: str, action: str = "search", status: int = 200) -> AuditEvent:
    return AuditEvent(
        request_id=req_id,
        tenant_id=tenant_id,
        key_id="abc123def456",
        action=action,
        method="GET",
        path="/search",
        collection=f"{tenant_id}-docs",
        query_sha256=query_sha256("cold food"),
        query_preview=None,
        retrieved_doc_ids=("doc-1", "doc-2"),
        latency_ms=12.3456,
        status=status,
    )


def test_memory_audit_chain_verifies_and_detects_tampering() -> None:
    store = MemoryAuditStore()
    assert store.verify_chain() == {"ok": True, "rows": 0, "first_bad_id": None}

    r1 = store.append(_event("req-00000001", "acme"))
    r2 = store.append(_event("req-00000002", "globex"))
    r3 = store.append(_event("req-00000003", "acme"))

    assert r1.prev_hash == GENESIS_HASH
    assert r2.prev_hash == r1.row_hash
    assert r3.prev_hash == r2.row_hash
    assert store.verify_chain() == {"ok": True, "rows": 3, "first_bad_id": None}

    # Tamper with record #2 directly in internal storage and verify chain detects id=2.
    store._records[1] = replace(store._records[1], status=403)
    res = store.verify_chain()
    assert res == {"ok": False, "rows": 3, "first_bad_id": 2}


def test_memory_audit_query_scoping_and_limit() -> None:
    store = MemoryAuditStore()
    store.append(_event("req-10000001", "acme", action="search", status=200))
    store.append(_event("req-10000002", "globex", action="search", status=403))
    store.append(_event("req-10000003", "acme", action="ask", status=200))
    store.append(_event("req-10000004", "acme", action="search", status=200))

    acme_rows = store.query(tenant_id="acme")
    assert len(acme_rows) == 3
    assert all(r.tenant_id == "acme" for r in acme_rows)

    limited = store.query(tenant_id="acme", limit=2)
    assert len(limited) == 2
    assert [r.request_id for r in limited] == ["req-10000004", "req-10000003"]

    by_action = store.query(tenant_id="acme", action="ask")
    assert len(by_action) == 1
    assert by_action[0].request_id == "req-10000003"

    all_403 = store.query(tenant_id=None, status=403)
    assert len(all_403) == 1
    assert all_403[0].tenant_id == "globex"

    assert store.has_request_id("req-10000002") is True
    assert store.has_request_id("req-missing") is False
