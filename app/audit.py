"""Append-only, hash-chained audit log backed by Postgres or in-memory store."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

GENESIS_HASH = "0" * 64
_AUDIT_LOCK_KEY = 730419285610293847


def query_sha256(text: str) -> str:
    """Return lowercase SHA-256 hex digest of a raw query string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _format_ts(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat(timespec="microseconds")


def parse_since(since: datetime | str | None) -> datetime | None:
    """Parse an optional ISO-8601 timestamp or datetime into a UTC-aware datetime."""
    if since is None:
        return None
    if isinstance(since, datetime):
        return since.replace(tzinfo=UTC) if since.tzinfo is None else since.astimezone(UTC)
    raw = since.strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    dt = datetime.fromisoformat(raw)
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def compute_row_hash(
    *,
    prev_hash: str,
    request_id: str,
    tenant_id: str,
    key_id: str | None,
    action: str,
    method: str,
    path: str,
    collection: str | None,
    query_sha256_hex: str | None,
    query_preview: str | None,
    retrieved_doc_ids: list[str] | tuple[str, ...],
    latency_ms: float,
    status: int,
    created_at: datetime,
) -> str:
    """Compute SHA-256 tamper-evident hash over prev_hash and canonical row JSON."""
    payload = {
        "request_id": request_id,
        "tenant_id": tenant_id,
        "key_id": key_id,
        "action": action,
        "method": method,
        "path": path,
        "collection": collection,
        "query_sha256": query_sha256_hex,
        "query_preview": query_preview,
        "retrieved_doc_ids": list(retrieved_doc_ids),
        "latency_ms": round(float(latency_ms), 3),
        "status": int(status),
        "created_at": _format_ts(created_at),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    material = f"{prev_hash}|{canonical}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AuditEvent:
    """Input event recorded by middleware for an audited HTTP request."""

    request_id: str
    tenant_id: str
    action: str
    method: str
    path: str
    latency_ms: float
    status: int
    key_id: str | None = None
    collection: str | None = None
    query_sha256: str | None = None
    query_preview: str | None = None
    retrieved_doc_ids: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class AuditRecord:
    """Persisted audit log row including chain hashes."""

    id: int
    request_id: str
    tenant_id: str
    key_id: str | None
    action: str
    method: str
    path: str
    collection: str | None
    query_sha256: str | None
    query_preview: str | None
    retrieved_doc_ids: tuple[str, ...]
    latency_ms: float
    status: int
    created_at: datetime
    prev_hash: str
    row_hash: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize record to JSON-safe dictionary with all columns."""
        return {
            "id": self.id,
            "request_id": self.request_id,
            "tenant_id": self.tenant_id,
            "key_id": self.key_id,
            "action": self.action,
            "method": self.method,
            "path": self.path,
            "collection": self.collection,
            "query_sha256": self.query_sha256,
            "query_preview": self.query_preview,
            "retrieved_doc_ids": list(self.retrieved_doc_ids),
            "latency_ms": self.latency_ms,
            "status": self.status,
            "created_at": _format_ts(self.created_at),
            "prev_hash": self.prev_hash,
            "row_hash": self.row_hash,
        }


class AuditStore(Protocol):
    """Append-only audit log storage protocol."""

    def append(self, event: AuditEvent) -> AuditRecord: ...

    def has_request_id(self, request_id: str) -> bool: ...

    def query(
        self,
        tenant_id: str | None,
        collection: str | None = None,
        action: str | None = None,
        status: int | None = None,
        request_id: str | None = None,
        since: datetime | str | None = None,
        limit: int = 100,
    ) -> list[AuditRecord]: ...

    def verify_chain(self) -> dict[str, Any]: ...


def _verify_records(records: list[AuditRecord]) -> dict[str, Any]:
    expected_prev = GENESIS_HASH
    for rec in records:
        if rec.prev_hash != expected_prev:
            return {"ok": False, "rows": len(records), "first_bad_id": rec.id}
        expected_hash = compute_row_hash(
            prev_hash=rec.prev_hash,
            request_id=rec.request_id,
            tenant_id=rec.tenant_id,
            key_id=rec.key_id,
            action=rec.action,
            method=rec.method,
            path=rec.path,
            collection=rec.collection,
            query_sha256_hex=rec.query_sha256,
            query_preview=rec.query_preview,
            retrieved_doc_ids=rec.retrieved_doc_ids,
            latency_ms=rec.latency_ms,
            status=rec.status,
            created_at=rec.created_at,
        )
        if rec.row_hash != expected_hash:
            return {"ok": False, "rows": len(records), "first_bad_id": rec.id}
        expected_prev = rec.row_hash
    return {"ok": True, "rows": len(records), "first_bad_id": None}


class MemoryAuditStore:
    """Thread-safe, append-only in-memory audit store for unit tests (no update/delete API)."""

    def __init__(self) -> None:
        self._records: list[AuditRecord] = []
        self._request_ids: set[str] = set()
        self._lock = threading.Lock()

    def append(self, event: AuditEvent) -> AuditRecord:
        with self._lock:
            if event.request_id in self._request_ids:
                raise ValueError(f"Duplicate audit request_id: {event.request_id!r}")
            prev_hash = self._records[-1].row_hash if self._records else GENESIS_HASH
            created_at = datetime.now(UTC)
            latency_ms = round(float(event.latency_ms), 3)
            doc_ids = tuple(event.retrieved_doc_ids)
            row_hash = compute_row_hash(
                prev_hash=prev_hash,
                request_id=event.request_id,
                tenant_id=event.tenant_id,
                key_id=event.key_id,
                action=event.action,
                method=event.method,
                path=event.path,
                collection=event.collection,
                query_sha256_hex=event.query_sha256,
                query_preview=event.query_preview,
                retrieved_doc_ids=doc_ids,
                latency_ms=latency_ms,
                status=event.status,
                created_at=created_at,
            )
            record = AuditRecord(
                id=len(self._records) + 1,
                request_id=event.request_id,
                tenant_id=event.tenant_id,
                key_id=event.key_id,
                action=event.action,
                method=event.method,
                path=event.path,
                collection=event.collection,
                query_sha256=event.query_sha256,
                query_preview=event.query_preview,
                retrieved_doc_ids=doc_ids,
                latency_ms=latency_ms,
                status=int(event.status),
                created_at=created_at,
                prev_hash=prev_hash,
                row_hash=row_hash,
            )
            self._records.append(record)
            self._request_ids.add(event.request_id)
            return record

    def has_request_id(self, request_id: str) -> bool:
        with self._lock:
            return request_id in self._request_ids

    def query(
        self,
        tenant_id: str | None,
        collection: str | None = None,
        action: str | None = None,
        status: int | None = None,
        request_id: str | None = None,
        since: datetime | str | None = None,
        limit: int = 100,
    ) -> list[AuditRecord]:
        since_dt = parse_since(since)
        with self._lock:
            snapshot = list(self._records)
        out: list[AuditRecord] = []
        for rec in reversed(snapshot):
            if tenant_id is not None and rec.tenant_id != tenant_id:
                continue
            if collection is not None and rec.collection != collection:
                continue
            if action is not None and rec.action != action:
                continue
            if status is not None and rec.status != status:
                continue
            if request_id is not None and rec.request_id != request_id:
                continue
            if since_dt is not None and rec.created_at < since_dt:
                continue
            out.append(rec)
            if len(out) >= limit:
                break
        return out

    def verify_chain(self) -> dict[str, Any]:
        with self._lock:
            snapshot = list(self._records)
        return _verify_records(snapshot)


def _row_to_record(row: tuple[Any, ...]) -> AuditRecord:
    created_at = row[13]
    if isinstance(created_at, datetime):
        ts = (
            created_at.replace(tzinfo=UTC)
            if created_at.tzinfo is None
            else created_at.astimezone(UTC)
        )
    else:
        ts = parse_since(str(created_at)) or datetime.now(UTC)
    return AuditRecord(
        id=int(row[0]),
        request_id=str(row[1]),
        tenant_id=str(row[2]),
        key_id=str(row[3]) if row[3] is not None else None,
        action=str(row[4]),
        method=str(row[5]),
        path=str(row[6]),
        collection=str(row[7]) if row[7] is not None else None,
        query_sha256=str(row[8]) if row[8] is not None else None,
        query_preview=str(row[9]) if row[9] is not None else None,
        retrieved_doc_ids=tuple(row[10] or ()),
        latency_ms=float(row[11]),
        status=int(row[12]),
        created_at=ts,
        prev_hash=str(row[14]),
        row_hash=str(row[15]),
    )


class PostgresAuditStore:
    """PostgreSQL append-only hash-chained audit store serialized via advisory lock."""

    def __init__(self, pool: Any) -> None:
        self._pool = pool

    def append(self, event: AuditEvent) -> AuditRecord:
        created_at = datetime.now(UTC)
        latency_ms = round(float(event.latency_ms), 3)
        doc_ids = list(event.retrieved_doc_ids)

        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT pg_advisory_xact_lock(%s);", (_AUDIT_LOCK_KEY,))
                cur.execute("SELECT row_hash FROM audit_log ORDER BY id DESC LIMIT 1;")
                last_row = cur.fetchone()
                prev_hash = str(last_row[0]) if last_row else GENESIS_HASH

                row_hash = compute_row_hash(
                    prev_hash=prev_hash,
                    request_id=event.request_id,
                    tenant_id=event.tenant_id,
                    key_id=event.key_id,
                    action=event.action,
                    method=event.method,
                    path=event.path,
                    collection=event.collection,
                    query_sha256_hex=event.query_sha256,
                    query_preview=event.query_preview,
                    retrieved_doc_ids=doc_ids,
                    latency_ms=latency_ms,
                    status=event.status,
                    created_at=created_at,
                )

                cur.execute(
                    """
                    INSERT INTO audit_log (
                        request_id, tenant_id, key_id, action, method, path,
                        collection, query_sha256, query_preview, retrieved_doc_ids,
                        latency_ms, status, created_at, prev_hash, row_hash
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING id;
                    """,
                    (
                        event.request_id,
                        event.tenant_id,
                        event.key_id,
                        event.action,
                        event.method,
                        event.path,
                        event.collection,
                        event.query_sha256,
                        event.query_preview,
                        doc_ids,
                        latency_ms,
                        int(event.status),
                        created_at,
                        prev_hash,
                        row_hash,
                    ),
                )
                row_id = int(cur.fetchone()[0])
            conn.commit()

        return AuditRecord(
            id=row_id,
            request_id=event.request_id,
            tenant_id=event.tenant_id,
            key_id=event.key_id,
            action=event.action,
            method=event.method,
            path=event.path,
            collection=event.collection,
            query_sha256=event.query_sha256,
            query_preview=event.query_preview,
            retrieved_doc_ids=tuple(doc_ids),
            latency_ms=latency_ms,
            status=int(event.status),
            created_at=created_at,
            prev_hash=prev_hash,
            row_hash=row_hash,
        )

    def has_request_id(self, request_id: str) -> bool:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT 1 FROM audit_log WHERE request_id = %s LIMIT 1;", (request_id,))
            return cur.fetchone() is not None

    def query(
        self,
        tenant_id: str | None,
        collection: str | None = None,
        action: str | None = None,
        status: int | None = None,
        request_id: str | None = None,
        since: datetime | str | None = None,
        limit: int = 100,
    ) -> list[AuditRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if tenant_id is not None:
            clauses.append("tenant_id = %s")
            params.append(tenant_id)
        if collection is not None:
            clauses.append("collection = %s")
            params.append(collection)
        if action is not None:
            clauses.append("action = %s")
            params.append(action)
        if status is not None:
            clauses.append("status = %s")
            params.append(int(status))
        if request_id is not None:
            clauses.append("request_id = %s")
            params.append(request_id)
        since_dt = parse_since(since)
        if since_dt is not None:
            clauses.append("created_at >= %s")
            params.append(since_dt)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql_query = f"""
            SELECT
                id, request_id, tenant_id, key_id, action, method, path,
                collection, query_sha256, query_preview, retrieved_doc_ids,
                latency_ms, status, created_at, prev_hash, row_hash
            FROM audit_log
            {where}
            ORDER BY id DESC
            LIMIT %s;
        """
        params.append(int(limit))
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(sql_query, params)
            rows = cur.fetchall()
        return [_row_to_record(r) for r in rows]

    def verify_chain(self) -> dict[str, Any]:
        sql_query = """
            SELECT
                id, request_id, tenant_id, key_id, action, method, path,
                collection, query_sha256, query_preview, retrieved_doc_ids,
                latency_ms, status, created_at, prev_hash, row_hash
            FROM audit_log
            ORDER BY id ASC;
        """
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(sql_query)
            rows = cur.fetchall()
        return _verify_records([_row_to_record(r) for r in rows])
