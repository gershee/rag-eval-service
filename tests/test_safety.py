"""Unit tests for collection validation, local DB guard, SSRF guard, and URL fetcher."""

from __future__ import annotations

import socket

import httpx
import pytest

from app.safety import (
    SafetyError,
    SizeLimitError,
    SSRFBlockedError,
    URLFetchError,
    fetch_url_safely,
    is_local_database_url,
    require_local_database_url,
    validate_collection_name,
    validate_url_for_ssrf,
)


def _fake_resolver(mapping: dict[str, list[str]]):
    def _resolve(host: str, port: int, type: int = 0):  # noqa: A002
        ips = mapping.get(host, [])
        if not ips:
            raise OSError(f"Name not resolved: {host}")
        return [
            (socket.AF_INET6 if ":" in ip else socket.AF_INET, type, 0, "", (ip, port))
            for ip in ips
        ]

    return _resolve


def test_collection_name_validation() -> None:
    assert validate_collection_name("demo") == "demo"
    assert validate_collection_name("gersh_notes-2026") == "gersh_notes-2026"
    for bad in ("", "Demo", "-bad", "bad name", "a/b", "x" * 64):
        with pytest.raises(ValueError):
            validate_collection_name(bad)


def test_local_database_url_guard() -> None:
    assert is_local_database_url("postgresql://rag:rag@127.0.0.1:5432/rag")
    assert is_local_database_url("postgresql://rag:rag@localhost:5432/rag")
    assert is_local_database_url("postgresql://rag:rag@db:5432/rag")
    assert not is_local_database_url("postgresql://user:pw@ep-cool-db.us-east-1.aws.neon.tech/rag")

    require_local_database_url("postgresql://rag:rag@127.0.0.1:5432/rag")
    with pytest.raises(SafetyError):
        require_local_database_url("postgresql://user:pw@ep-cool-db.us-east-1.aws.neon.tech/rag")


@pytest.mark.parametrize(
    "blocked_url",
    [
        "file:///etc/passwd",
        "ftp://93.184.216.34/pub",
        "http://user:pass@93.184.216.34/",
        "http://localhost:8000/health",
        "http://sub.localhost/test",
        "http://metadata.internal/latest",
        "http://printer.local/status",
        "http://127.0.0.1:8000/health",
        "http://[::1]:8000/health",
        "http://0.0.0.0:8000/",
        "http://10.0.0.1/",
        "http://172.16.0.5/",
        "http://192.168.1.10/",
        "http://169.254.169.254/latest/meta-data/",
        "http://100.64.0.1/",
        "http://[fe80::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://[::ffff:169.254.169.254]/",
    ],
)
def test_ssrf_blocks_non_public_targets(blocked_url: str) -> None:
    with pytest.raises(SSRFBlockedError):
        validate_url_for_ssrf(blocked_url)


def test_ssrf_blocks_mixed_public_and_private_dns_result() -> None:
    resolver = _fake_resolver({"sneaky.example.com": ["93.184.216.34", "10.0.0.2"]})
    with pytest.raises(SSRFBlockedError):
        validate_url_for_ssrf("https://sneaky.example.com/doc.html", resolver=resolver)


def test_ssrf_allows_public_ip_and_valid_redirect() -> None:
    resolver = _fake_resolver(
        {
            "example.com": ["93.184.216.34"],
            "cdn.example.com": ["93.184.216.35"],
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://example.com/start":
            return httpx.Response(302, headers={"Location": "https://cdn.example.com/final.md"})
        return httpx.Response(
            200,
            headers={"Content-Type": "text/markdown; charset=utf-8"},
            content=b"# Hello\n\nPublic content.\n",
        )

    data, final_url, ctype = fetch_url_safely(
        "https://example.com/start",
        resolver=resolver,
        transport=httpx.MockTransport(handler),
    )
    assert final_url == "https://cdn.example.com/final.md"
    assert "text/markdown" in ctype
    assert b"Public content." in data


def test_fetch_url_blocks_redirect_to_private_ip() -> None:
    resolver = _fake_resolver(
        {
            "example.com": ["93.184.216.34"],
            "internal.example.com": ["169.254.169.254"],
        }
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            302,
            headers={"Location": "http://internal.example.com/latest/meta-data/"},
        )

    with pytest.raises(SSRFBlockedError):
        fetch_url_safely(
            "https://example.com/redirect",
            resolver=resolver,
            transport=httpx.MockTransport(handler),
        )


def test_fetch_url_enforces_size_limit_and_timeout() -> None:
    resolver = _fake_resolver({"example.com": ["93.184.216.34"]})

    def big_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * 2048, headers={"Content-Type": "text/plain"})

    with pytest.raises(SizeLimitError):
        fetch_url_safely(
            "https://example.com/big.txt",
            max_bytes=1024,
            resolver=resolver,
            transport=httpx.MockTransport(big_handler),
        )

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(URLFetchError):
        fetch_url_safely(
            "https://example.com/slow.txt",
            timeout_seconds=0.1,
            resolver=resolver,
            transport=httpx.MockTransport(timeout_handler),
        )
