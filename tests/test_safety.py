"""Unit tests for collection validation, local DB guard, SSRF guard, and URL fetcher."""

from __future__ import annotations

import socket
import time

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
    seen: list[tuple[str, str | None, str | None, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(
            (
                request.url.host,
                request.headers.get("host"),
                request.extensions.get("sni_hostname"),
                request.url.path,
            )
        )
        if request.url.path == "/start":
            assert request.url.host == "93.184.216.34"
            assert request.headers.get("host") == "example.com"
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
    assert seen == [
        ("93.184.216.34", "example.com", "example.com", "/start"),
        ("93.184.216.35", "cdn.example.com", "cdn.example.com", "/final.md"),
    ]


def test_fetch_url_pins_ip_against_dns_rebinding_and_handles_port_ipv6_http() -> None:
    calls: list[str] = []

    def rebinding_resolver(host: str, port: int, type: int = 0):  # noqa: A002
        calls.append(host)
        ip = "93.184.216.34" if len(calls) == 1 else "127.0.0.1"
        return [(socket.AF_INET, type, 0, "", (ip, port))]

    seen: list[tuple[str, int | None, str | None, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(
            (
                request.url.host,
                request.url.port,
                request.headers.get("host"),
                request.extensions.get("sni_hostname"),
            )
        )
        return httpx.Response(200, text="ok", headers={"Content-Type": "text/plain"})

    _, final_url, _ = fetch_url_safely(
        "https://rebind.example/doc",
        resolver=rebinding_resolver,
        transport=httpx.MockTransport(handler),
    )
    assert final_url == "https://rebind.example/doc"
    assert seen == [("93.184.216.34", None, "rebind.example", "rebind.example")]

    # Non-default port and relative redirect keep original hostname and pin every hop.
    hop_seen: list[tuple[str, int | None, str | None, str | None, str]] = []
    v6_resolver = _fake_resolver({"v6.example": ["2001:4860:4860::8888"]})

    def port_handler(request: httpx.Request) -> httpx.Response:
        hop_seen.append(
            (
                request.url.host,
                request.url.port,
                request.headers.get("host"),
                request.extensions.get("sni_hostname"),
                request.url.path,
            )
        )
        if request.url.path == "/a":
            return httpx.Response(302, headers={"Location": "/b"})
        return httpx.Response(200, text="done", headers={"Content-Type": "text/plain"})

    _, final_v6, _ = fetch_url_safely(
        "http://v6.example:8080/a",
        resolver=v6_resolver,
        transport=httpx.MockTransport(port_handler),
    )
    assert final_v6 == "http://v6.example:8080/b"
    assert hop_seen == [
        ("2001:4860:4860::8888", 8080, "v6.example:8080", None, "/a"),
        ("2001:4860:4860::8888", 8080, "v6.example:8080", None, "/b"),
    ]


def test_fetch_url_enforces_total_timeout_on_slow_drip_and_redirects() -> None:
    resolver = _fake_resolver({"example.com": ["93.184.216.34"]})

    class _Drip(httpx.SyncByteStream):
        def __iter__(self):
            for _ in range(30):
                time.sleep(0.05)
                yield b"x"

    t0 = time.monotonic()
    with pytest.raises(URLFetchError, match="Timed out"):
        fetch_url_safely(
            "http://93.184.216.34/drip",
            timeout_seconds=1.0,
            total_timeout_seconds=0.2,
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, stream=_Drip())),
        )
    assert time.monotonic() - t0 < 1.0

    def slow_redirect(_request: httpx.Request) -> httpx.Response:
        time.sleep(0.12)
        return httpx.Response(302, headers={"Location": "https://example.com/next"})

    with pytest.raises(URLFetchError, match="Timed out"):
        fetch_url_safely(
            "https://example.com/start",
            timeout_seconds=1.0,
            total_timeout_seconds=0.2,
            max_redirects=5,
            resolver=resolver,
            transport=httpx.MockTransport(slow_redirect),
        )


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


def _addrinfo(*ips: str):
    return lambda host, port, type=None: [(0, 0, 0, "", (ip, port)) for ip in ips]


def test_fetch_tries_next_validated_ip_when_connect_fails() -> None:
    tried: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        tried.append(req.url.host)
        if ":" in req.url.host:
            raise httpx.ConnectError("no route to host", request=req)
        return httpx.Response(200, text="hi", headers={"content-type": "text/plain"})

    data, final_url, _ = fetch_url_safely(
        "https://example.com/x",
        resolver=_addrinfo("2606:4700::1111", "93.184.216.34"),
        transport=httpx.MockTransport(handler),
    )
    assert (data, final_url) == (b"hi", "https://example.com/x")
    assert tried == ["2606:4700::1111", "93.184.216.34"]


def test_fetch_reports_connect_error_when_every_ip_fails() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=req)

    with pytest.raises(URLFetchError, match="refused"):
        fetch_url_safely(
            "https://example.com/x",
            resolver=_addrinfo("93.184.216.34"),
            transport=httpx.MockTransport(handler),
        )


def test_fetch_uses_ascii_form_of_international_hostname() -> None:
    seen: list[tuple[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((req.headers["host"], req.extensions["sni_hostname"]))
        return httpx.Response(200, text="hi", headers={"content-type": "text/plain"})

    fetch_url_safely(
        "https://bücher.example/x",
        resolver=_addrinfo("93.184.216.34"),
        transport=httpx.MockTransport(handler),
    )
    assert seen == [("xn--bcher-kva.example", "xn--bcher-kva.example")]
