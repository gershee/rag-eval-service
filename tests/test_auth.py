"""Unit tests for tenant API-key registry and collection RBAC."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.auth import TenantRegistry, hash_api_key
from app.config import Settings


def _sample_registry_dict() -> dict:
    return {
        "tenants": [
            {
                "tenant_id": "acme",
                "role": "writer",
                "key_sha256": [hash_api_key("acme-secret-key")],
                "collections": ["acme-*"],
                "read_only_collections": ["demo"],
            },
            {
                "tenant_id": "viewer",
                "role": "reader",
                "key_sha256": [hash_api_key("viewer-secret-key")],
                "collections": ["viewer-docs"],
                "read_only_collections": ["demo", "acme-public"],
            },
            {
                "tenant_id": "ops",
                "role": "admin",
                "key_sha256": [hash_api_key("admin-secret-key")],
            },
        ]
    }


def test_authenticate_bearer_and_x_api_key_and_wrong_key() -> None:
    reg = TenantRegistry.from_dict(_sample_registry_dict())

    p_bearer = reg.authenticate({"Authorization": "Bearer acme-secret-key"})
    assert p_bearer is not None
    assert p_bearer.tenant_id == "acme"
    assert p_bearer.role == "writer"
    assert p_bearer.key_id == hash_api_key("acme-secret-key")[:12]
    assert not p_bearer.is_admin

    p_hdr = reg.authenticate({"x-api-key": "viewer-secret-key"})
    assert p_hdr is not None
    assert p_hdr.tenant_id == "viewer"
    assert p_hdr.role == "reader"

    assert reg.authenticate({"Authorization": "Bearer wrong-key"}) is None
    assert reg.authenticate({"X-API-Key": "wrong-key"}) is None
    assert reg.authenticate({}) is None
    assert reg.authenticate({"Authorization": "Basic dXNlcjpwYXNz"}) is None


def test_roles_and_glob_ownership() -> None:
    reg = TenantRegistry.from_dict(_sample_registry_dict())

    acme = reg.authenticate({"X-API-Key": "acme-secret-key"})
    assert acme is not None
    assert acme.can_read("acme-docs")
    assert acme.can_write("acme-docs")
    assert acme.can_read("demo")
    assert not acme.can_write("demo")
    assert not acme.can_read("globex-docs")
    assert not acme.can_write("globex-docs")
    assert not acme.can_read("ACME-docs")  # case-sensitive

    viewer = reg.authenticate({"X-API-Key": "viewer-secret-key"})
    assert viewer is not None
    assert viewer.can_read("viewer-docs")
    assert viewer.can_read("demo")
    assert viewer.can_read("acme-public")
    assert not viewer.can_write("viewer-docs")
    assert not viewer.can_write("demo")
    assert not viewer.can_read("acme-private")

    ops = reg.authenticate({"X-API-Key": "admin-secret-key"})
    assert ops is not None
    assert ops.is_admin
    assert ops.can_read("anything")
    assert ops.can_write("anything")


def test_registry_validation_errors() -> None:
    h1 = hash_api_key("key-one")
    h2 = hash_api_key("key-two")

    # Bad tenant_id
    with pytest.raises(ValueError, match="Invalid tenant_id"):
        TenantRegistry.from_dict(
            {"tenants": [{"tenant_id": "BAD_ID!", "role": "reader", "key_sha256": [h1]}]}
        )

    # Bad role
    with pytest.raises(ValueError, match="Invalid role"):
        TenantRegistry.from_dict(
            {"tenants": [{"tenant_id": "acme", "role": "superuser", "key_sha256": [h1]}]}
        )

    # Bad sha256
    with pytest.raises(ValueError, match="invalid key_sha256"):
        TenantRegistry.from_dict(
            {"tenants": [{"tenant_id": "acme", "role": "reader", "key_sha256": ["not-a-hash"]}]}
        )

    # Duplicate key hash across tenants
    with pytest.raises(ValueError, match="Duplicate key_sha256"):
        TenantRegistry.from_dict(
            {
                "tenants": [
                    {"tenant_id": "acme", "role": "writer", "key_sha256": [h1]},
                    {"tenant_id": "globex", "role": "writer", "key_sha256": [h1]},
                ]
            }
        )

    # Overlapping literal collection ownership
    with pytest.raises(ValueError, match="Overlapping collection ownership"):
        TenantRegistry.from_dict(
            {
                "tenants": [
                    {
                        "tenant_id": "acme",
                        "role": "writer",
                        "key_sha256": [h1],
                        "collections": ["shared-docs"],
                    },
                    {
                        "tenant_id": "globex",
                        "role": "writer",
                        "key_sha256": [h2],
                        "collections": ["shared-docs"],
                    },
                ]
            }
        )


def test_from_settings_inline_wins_over_file(tmp_path: Path) -> None:
    file_data = {
        "tenants": [
            {"tenant_id": "fromfile", "role": "reader", "key_sha256": [hash_api_key("file-key")]}
        ]
    }
    inline_data = {
        "tenants": [
            {
                "tenant_id": "frominline",
                "role": "reader",
                "key_sha256": [hash_api_key("inline-key")],
            }
        ]
    }
    tf = tmp_path / "tenants.json"
    tf.write_text(json.dumps(file_data), encoding="utf-8")

    s_file = Settings(_env_file=None, tenants_file=str(tf))
    reg_file = TenantRegistry.from_settings(s_file)
    assert reg_file.authenticate({"X-API-Key": "file-key"}) is not None

    s_both = Settings(_env_file=None, tenants_file=str(tf), tenants_json=json.dumps(inline_data))
    reg_both = TenantRegistry.from_settings(s_both)
    assert reg_both.authenticate({"X-API-Key": "inline-key"}) is not None
    assert reg_both.authenticate({"X-API-Key": "file-key"}) is None


@pytest.mark.parametrize("order", [("acme-*", "acme-eu-*"), ("acme-eu-*", "acme-*")])
def test_nested_glob_ownership_is_rejected(order: tuple[str, str]) -> None:
    tenants = [
        {
            "tenant_id": f"t{i}",
            "role": "writer",
            "key_sha256": [hash_api_key(f"key-{i}")],
            "collections": [pattern],
        }
        for i, pattern in enumerate(order)
    ]
    with pytest.raises(ValueError, match="Overlapping collection ownership"):
        TenantRegistry.from_dict({"tenants": tenants})
