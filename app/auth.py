"""Multi-tenant API-key authentication and collection-level RBAC."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from fastapi import HTTPException, Request

if TYPE_CHECKING:
    from app.config import Settings

Role = Literal["reader", "writer", "admin"]

TENANT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
VALID_ROLES: frozenset[str] = frozenset({"reader", "writer", "admin"})
COLLECTION_DENIED_DETAIL = "Collection not accessible for this tenant."

_GLOB_CHARS = frozenset("*?[")


def hash_api_key(raw_key: str) -> str:
    """Return lowercase SHA-256 hex digest of a raw API key."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def _is_glob(pattern: str) -> bool:
    return any(ch in _GLOB_CHARS for ch in pattern)


@dataclass(frozen=True)
class Principal:
    """Authenticated caller identity (never carries the raw API key)."""

    tenant_id: str
    role: str
    key_id: str | None = None
    collections: tuple[str, ...] = ()
    read_only_collections: tuple[str, ...] = ()

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    def can_read(self, collection: str) -> bool:
        """Return True if this principal may read from `collection`."""
        if self.role in ("admin", "anonymous"):
            return True
        return any(fnmatchcase(collection, pat) for pat in self.collections) or any(
            fnmatchcase(collection, pat) for pat in self.read_only_collections
        )

    def can_write(self, collection: str) -> bool:
        """Return True if this principal may ingest into or delete `collection`."""
        if self.role in ("admin", "anonymous"):
            return True
        if self.role != "writer":
            return False
        return any(fnmatchcase(collection, pat) for pat in self.collections)


ANONYMOUS_PRINCIPAL = Principal(tenant_id="anonymous", role="anonymous", key_id=None)


@dataclass(frozen=True)
class TenantConfig:
    """Validated tenant entry from the tenant registry."""

    tenant_id: str
    role: Role
    key_sha256: tuple[str, ...]
    collections: tuple[str, ...] = ()
    read_only_collections: tuple[str, ...] = ()


def _parse_str_list(raw: Any, *, field_name: str, tenant_id: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(x, str) and x.strip() for x in raw):
        raise ValueError(f"Tenant {tenant_id!r} field {field_name!r} must be a list of strings.")
    return tuple(x.strip() for x in raw)


class TenantRegistry:
    """In-memory tenant registry supporting constant-time key lookup."""

    def __init__(self, tenants: tuple[TenantConfig, ...]) -> None:
        self.tenants: tuple[TenantConfig, ...] = tenants
        self._key_entries: tuple[tuple[str, TenantConfig], ...] = tuple(
            (key_hash, tenant) for tenant in tenants for key_hash in tenant.key_sha256
        )

    def __len__(self) -> int:
        return len(self.tenants)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TenantRegistry:
        """Validate and construct a TenantRegistry from a parsed JSON mapping."""
        if not isinstance(data, Mapping) or "tenants" not in data:
            raise ValueError("Tenant registry JSON must be an object with a 'tenants' list.")
        raw_tenants = data["tenants"]
        if not isinstance(raw_tenants, list):
            raise ValueError("Tenant registry 'tenants' field must be a list.")

        seen_tenants: set[str] = set()
        seen_hashes: dict[str, str] = {}
        owned_patterns: list[tuple[str, str]] = []
        tenants: list[TenantConfig] = []

        for idx, item in enumerate(raw_tenants):
            if not isinstance(item, Mapping):
                raise ValueError(f"Tenant entry #{idx} must be an object.")

            tenant_id = item.get("tenant_id")
            if not isinstance(tenant_id, str) or not TENANT_ID_RE.match(tenant_id):
                raise ValueError(
                    f"Invalid tenant_id {tenant_id!r}: must match {TENANT_ID_RE.pattern}"
                )
            if tenant_id in seen_tenants:
                raise ValueError(f"Duplicate tenant_id: {tenant_id!r}")
            seen_tenants.add(tenant_id)

            role = item.get("role")
            if not isinstance(role, str) or role not in VALID_ROLES:
                raise ValueError(
                    f"Invalid role {role!r} for tenant {tenant_id!r}; "
                    f"expected one of {sorted(VALID_ROLES)}."
                )

            raw_keys = item.get("key_sha256")
            if not isinstance(raw_keys, list) or not raw_keys:
                raise ValueError(f"Tenant {tenant_id!r} must define a non-empty 'key_sha256' list.")
            norm_keys: list[str] = []
            for raw_hash in raw_keys:
                if not isinstance(raw_hash, str):
                    raise ValueError(f"Tenant {tenant_id!r} has non-string key_sha256 entry.")
                h = raw_hash.strip().lower()
                if not SHA256_HEX_RE.match(h):
                    raise ValueError(
                        f"Tenant {tenant_id!r} has invalid key_sha256 entry "
                        "(expected 64 hex chars)."
                    )
                if h in seen_hashes:
                    raise ValueError(
                        f"Duplicate key_sha256 hash shared between tenants "
                        f"{seen_hashes[h]!r} and {tenant_id!r}."
                    )
                seen_hashes[h] = tenant_id
                norm_keys.append(h)

            collections = _parse_str_list(
                item.get("collections"), field_name="collections", tenant_id=tenant_id
            )
            read_only = _parse_str_list(
                item.get("read_only_collections"),
                field_name="read_only_collections",
                tenant_id=tenant_id,
            )

            for pat in collections:
                for prev_tenant, prev_pat in owned_patterns:
                    if prev_tenant == tenant_id:
                        continue
                    if pat == prev_pat:
                        raise ValueError(
                            f"Overlapping collection ownership for {pat!r} "
                            f"between {prev_tenant!r} and {tenant_id!r}."
                        )
                    if not _is_glob(pat) and _is_glob(prev_pat) and fnmatchcase(pat, prev_pat):
                        raise ValueError(
                            f"Overlapping collection ownership: literal {pat!r} ({tenant_id!r}) "
                            f"matches pattern {prev_pat!r} ({prev_tenant!r})."
                        )
                    if _is_glob(pat) and not _is_glob(prev_pat) and fnmatchcase(prev_pat, pat):
                        raise ValueError(
                            f"Overlapping collection ownership: literal {prev_pat!r} "
                            f"({prev_tenant!r}) matches pattern {pat!r} ({tenant_id!r})."
                        )
                owned_patterns.append((tenant_id, pat))

            tenants.append(
                TenantConfig(
                    tenant_id=tenant_id,
                    role=role,  # type: ignore[arg-type]
                    key_sha256=tuple(norm_keys),
                    collections=collections,
                    read_only_collections=read_only,
                )
            )

        return cls(tuple(tenants))

    @classmethod
    def from_json(cls, raw: str) -> TenantRegistry:
        """Parse and validate a tenant registry from a JSON string."""
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid tenants JSON: {exc}") from exc
        return cls.from_dict(parsed)

    @classmethod
    def from_file(cls, path: str | Path) -> TenantRegistry:
        """Load and validate a tenant registry from a JSON file path."""
        p = Path(path)
        if not p.exists():
            raise ValueError(f"Tenants file not found: {p}")
        return cls.from_json(p.read_text(encoding="utf-8"))

    @classmethod
    def from_settings(cls, settings: Settings) -> TenantRegistry:
        """Load tenant registry from settings (`tenants_json` wins over `tenants_file`)."""
        if settings.tenants_json:
            return cls.from_json(settings.tenants_json)
        if settings.tenants_file:
            return cls.from_file(settings.tenants_file)
        return cls(())

    def authenticate(self, headers: Mapping[str, str]) -> Principal | None:
        """Authenticate an API key from Authorization: Bearer or X-API-Key headers."""
        raw_key = _extract_api_key(headers)
        if not raw_key:
            return None

        candidate_hash = hash_api_key(raw_key)
        matched_tenant: TenantConfig | None = None
        matched_hash: str | None = None

        # Compare against every registered key without early exit to avoid timing leaks.
        for stored_hash, tenant in self._key_entries:
            if hmac.compare_digest(candidate_hash, stored_hash):
                matched_tenant = tenant
                matched_hash = stored_hash

        if matched_tenant is None or matched_hash is None:
            return None

        return Principal(
            tenant_id=matched_tenant.tenant_id,
            role=matched_tenant.role,
            key_id=matched_hash[:12],
            collections=matched_tenant.collections,
            read_only_collections=matched_tenant.read_only_collections,
        )


def _extract_api_key(headers: Mapping[str, str]) -> str | None:
    """Extract bearer token or X-API-Key from request headers (case-insensitive)."""
    lowered = {k.lower(): v for k, v in headers.items()}
    auth = lowered.get("authorization", "").strip()
    if auth:
        parts = auth.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip()
    api_key = lowered.get("x-api-key", "").strip()
    if api_key:
        return api_key
    return None


def _record_audit_principal(request: Request, tenant_id: str, key_id: str | None) -> None:
    audit_ctx = getattr(request.state, "audit", None)
    if isinstance(audit_ctx, dict):
        audit_ctx["tenant_id"] = tenant_id
        audit_ctx["key_id"] = key_id


def get_principal(request: Request) -> Principal:
    """FastAPI dependency returning the caller Principal or raising 401 in api_key mode."""
    settings: Settings = request.app.state.settings
    if settings.auth_mode == "off":
        _record_audit_principal(request, ANONYMOUS_PRINCIPAL.tenant_id, None)
        return ANONYMOUS_PRINCIPAL

    registry: TenantRegistry = request.app.state.tenant_registry
    principal = registry.authenticate(request.headers)
    if principal is None:
        _record_audit_principal(request, "unauthenticated", None)
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    _record_audit_principal(request, principal.tenant_id, principal.key_id)
    return principal


def require_collection_read(principal: Principal, collection: str) -> None:
    """Raise 403 if the principal cannot read from `collection`."""
    if not principal.can_read(collection):
        raise HTTPException(status_code=403, detail=COLLECTION_DENIED_DETAIL)


def require_collection_write(principal: Principal, collection: str) -> None:
    """Raise 403 if the principal cannot write to or delete `collection`."""
    if not principal.can_write(collection):
        raise HTTPException(status_code=403, detail=COLLECTION_DENIED_DETAIL)


def require_admin(principal: Principal) -> None:
    """Raise 403 unless the principal has the admin role."""
    if not principal.is_admin:
        raise HTTPException(status_code=403, detail="Admin role required.")
