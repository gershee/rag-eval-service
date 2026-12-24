"""Collection validation, content sniffing, size guards, local DB check, and SSRF guard."""

from __future__ import annotations

import io
import ipaddress
import re
import socket
import time
import urllib.parse
import zipfile
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import httpx

DEFAULT_COLLECTION = "demo"
COLLECTION_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$")

_LOCAL_DB_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "db"})

_DISALLOWED_MAGIC_PREFIXES: tuple[bytes, ...] = (
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"GIF87a",
    b"GIF89a",
    b"\x7fELF",
    b"\x1f\x8b",
    b"BZh",
    b"\xfd7zXZ\x00",
    b"7z\xbc\xaf\x27\x1c",
    b"Rar!",
    b"\xca\xfe\xba\xbe",
    b"\xcf\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf",
    b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xce",
    b"OggS",
    b"fLaC",
    b"ID3",
    b"MZ\x90\x00",
)

_DISALLOWED_EXTENSIONS = frozenset(
    {
        ".exe",
        ".dll",
        ".so",
        ".dylib",
        ".bin",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".7z",
        ".rar",
        ".svg",
        ".js",
        ".mjs",
        ".ts",
        ".py",
        ".sh",
        ".bash",
        ".zsh",
        ".bat",
        ".ps1",
        ".php",
        ".wasm",
    }
)

_HTML_SNIFF_RE = re.compile(r"<!doctype\s+html|<html\b|<head\b|<body\b", re.I)
_HTML_TAG_RE = re.compile(r"<[a-z][a-z0-9]*(?:\s[^>]*)?>", re.I)
_SVG_ROOT_RE = re.compile(r"^\s*(?:<\?xml[^>]*>\s*)?<svg\b", re.I)


class SafetyError(ValueError):
    """Base error for input, upload, DB, or URL safety rejections."""


class UnsupportedFileTypeError(SafetyError):
    """Raised when content sniffing rejects an unsupported or spoofed file type."""


class SizeLimitError(SafetyError):
    """Raised when file size or collection file count exceeds configured limits."""


class SSRFBlockedError(SafetyError):
    """Raised when a URL targets a disallowed scheme, host, or non-public IP."""


class URLFetchError(SafetyError):
    """Raised when fetching a safe external URL fails or times out."""


def validate_collection_name(name: str) -> str:
    """Validate that a collection name is a lowercase slug up to 63 characters."""
    if not isinstance(name, str) or not COLLECTION_NAME_RE.match(name):
        raise ValueError(
            f"Invalid collection name {name!r}: must match {COLLECTION_NAME_RE.pattern}"
        )
    return name


def is_local_database_url(database_url: str) -> bool:
    """Return True if database_url points at a local host (127.0.0.1, localhost, ::1, db)."""
    if not database_url:
        return False
    parsed = urllib.parse.urlparse(database_url)
    host = (parsed.hostname or "").lower()
    return host in _LOCAL_DB_HOSTS


def require_local_database_url(database_url: str) -> None:
    """Refuse non-local DATABASE_URLs so CLI ingestion cannot touch remote/live databases."""
    if not is_local_database_url(database_url):
        raise SafetyError(
            f"Refusing non-local DATABASE_URL ({database_url!r}); "
            "only local Postgres hosts (127.0.0.1, localhost, ::1, db) are allowed."
        )


def _is_docx_zip(data: bytes) -> bool:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = set(zf.namelist())
            return "[Content_Types].xml" in names and "word/document.xml" in names
    except zipfile.BadZipFile:
        return False


def sniff_document_format(
    data: bytes,
    *,
    filename: str | None = None,
    content_type: str | None = None,
) -> str:
    """Detect and allowlist document format by inspecting bytes, not just file extensions."""
    if not data:
        raise UnsupportedFileTypeError("Empty file is not a supported document.")

    ext = Path(filename).suffix.lower() if filename else ""
    ctype = (content_type or "").split(";", 1)[0].strip().lower()

    if data.startswith(b"RIFF") and len(data) >= 12 and data[8:12] == b"WEBP":
        raise UnsupportedFileTypeError("Disallowed binary image format (WEBP).")
    for magic in _DISALLOWED_MAGIC_PREFIXES:
        if data.startswith(magic):
            raise UnsupportedFileTypeError("Disallowed binary file signature.")

    if b"%PDF-" in data[:1024]:
        return "pdf"

    if data.startswith((b"PK\x03\x04", b"PK\x05\x06")):
        if _is_docx_zip(data):
            return "docx"
        raise UnsupportedFileTypeError("ZIP archive is not a valid DOCX document.")

    if ext in {".pdf", ".docx"}:
        raise UnsupportedFileTypeError(
            f"File extension {ext} does not match its content signature."
        )

    if ext in _DISALLOWED_EXTENSIONS:
        raise UnsupportedFileTypeError(f"Unsupported file extension: {ext}")

    if b"\x00" in data:
        raise UnsupportedFileTypeError("Binary NUL bytes are not allowed in text documents.")

    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise UnsupportedFileTypeError(
            "File is not valid UTF-8 text or a supported document format."
        ) from exc

    if not text.strip():
        raise UnsupportedFileTypeError("Document contains no readable text.")

    ctrl_count = sum(1 for ch in text if (ord(ch) < 32 and ch not in "\t\n\r\f") or ord(ch) == 127)
    if ctrl_count > 0 and (len(text) < 200 or (ctrl_count / len(text)) > 0.01):
        raise UnsupportedFileTypeError("File contains disallowed control characters.")

    if _SVG_ROOT_RE.match(text[:1024]):
        raise UnsupportedFileTypeError("SVG documents are not allowed.")

    head = text[:4096]
    if _HTML_SNIFF_RE.search(head):
        return "html"
    if ctype in {"text/html", "application/xhtml+xml"} and _HTML_TAG_RE.search(head):
        return "html"
    if ext in {".html", ".htm"} and _HTML_TAG_RE.search(head):
        return "html"

    if ext in {".md", ".markdown"} or ctype in {"text/markdown", "text/x-markdown"}:
        return "md"

    if ext in {"", ".txt", ".text"} or ctype == "text/plain":
        return "txt"

    raise UnsupportedFileTypeError(f"Unsupported document format (ext={ext!r}, type={ctype!r}).")


def _is_public_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False

    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped

    return bool(
        ip.is_global
        and not (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        )
    )


def validate_url_for_ssrf(
    url: str,
    *,
    resolver: Callable[..., list] = socket.getaddrinfo,
) -> tuple[str, list[str]]:
    """Validate URL scheme, hostname, and all resolved IP addresses against SSRF."""
    parsed = urllib.parse.urlparse(url.strip())
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise SSRFBlockedError(f"Unsupported URL scheme: {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise SSRFBlockedError("URL credentials are not allowed.")

    host = (parsed.hostname or "").strip().rstrip(".").lower()
    if not host:
        raise SSRFBlockedError("URL is missing a hostname.")
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        raise SSRFBlockedError(f"Blocked local/internal hostname: {host!r}")

    port = parsed.port or (443 if scheme == "https" else 80)

    try:
        ipaddress.ip_address(host)
        is_literal = True
    except ValueError:
        is_literal = False

    if is_literal:
        if not _is_public_ip(host):
            raise SSRFBlockedError(f"Blocked non-public IP address: {host}")
        return url, [host]

    try:
        addrinfo = resolver(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise SSRFBlockedError(f"Could not resolve hostname {host!r}: {exc}") from exc

    resolved_ips: list[str] = []
    for item in addrinfo:
        sockaddr = item[4]
        if sockaddr:
            resolved_ips.append(str(sockaddr[0]))

    if not resolved_ips:
        raise SSRFBlockedError(f"Hostname {host!r} resolved to no addresses.")

    for ip_str in resolved_ips:
        if not _is_public_ip(ip_str):
            raise SSRFBlockedError(f"Hostname {host!r} resolved to non-public IP address: {ip_str}")

    return url, resolved_ips


def _build_pinned_request(
    url: str, pinned_ip: str
) -> tuple[str, dict[str, str], dict[str, Any] | None]:
    """Rewrite URL host to a validated IP while preserving Host header and TLS SNI hostname."""
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    # raw_host is the ASCII form: a Host header and SNI name can't hold "bücher.example".
    orig_host = httpx.URL(url).raw_host.decode("ascii").rstrip(".")
    port = parsed.port
    default_port = 443 if scheme == "https" else 80
    non_default_port = port is not None and port != default_port

    ip_host = f"[{pinned_ip}]" if ":" in pinned_ip else pinned_ip
    pinned_netloc = f"{ip_host}:{port}" if non_default_port else ip_host
    pinned_url = urllib.parse.urlunparse(parsed._replace(netloc=pinned_netloc))

    orig_host_hdr = f"[{orig_host}]" if ":" in orig_host else orig_host
    host_header = f"{orig_host_hdr}:{port}" if non_default_port else orig_host_hdr
    headers = {"User-Agent": "rag-eval-service/0.1", "Host": host_header}
    extensions: dict[str, Any] | None = {"sni_hostname": orig_host} if scheme == "https" else None
    return pinned_url, headers, extensions


def _open_pinned(
    client: httpx.Client, url: str, ips: list[str], timeout_seconds: float, deadline: float
) -> httpx.Response:
    """Open ``url`` on the first validated IP that accepts a connection."""
    last_exc: httpx.HTTPError | None = None
    for ip in dict.fromkeys(ips):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        pinned_url, headers, extensions = _build_pinned_request(url, ip)
        read = min(timeout_seconds, remaining)
        timeout = httpx.Timeout(
            connect=min(5.0, read), read=read, write=min(5.0, remaining), pool=min(5.0, remaining)
        )
        request = client.build_request(
            "GET", pinned_url, headers=headers, timeout=timeout, extensions=extensions
        )
        try:
            return client.send(request, stream=True)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            last_exc = exc
    raise last_exc or httpx.ConnectTimeout("no time left to connect")


def fetch_url_safely(
    url: str,
    *,
    timeout_seconds: float = 15.0,
    total_timeout_seconds: float = 60.0,
    max_bytes: int = 20 * 1024 * 1024,
    max_redirects: int = 5,
    resolver: Callable[..., list] = socket.getaddrinfo,
    transport: httpx.BaseTransport | None = None,
) -> tuple[bytes, str, str]:
    """Fetch an HTTP(S) URL with SSRF pinning on every hop, timeouts, and streaming byte cap."""
    current_url = url.strip()
    deadline = time.monotonic() + total_timeout_seconds

    with httpx.Client(follow_redirects=False, transport=transport) as client:
        for _ in range(max_redirects + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise URLFetchError(
                    f"Timed out fetching URL {current_url}: exceeded {total_timeout_seconds}s total"
                )
            _, resolved_ips = validate_url_for_ssrf(current_url, resolver=resolver)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise URLFetchError(
                    f"Timed out fetching URL {current_url}: exceeded {total_timeout_seconds}s total"
                )
            try:
                with closing(
                    _open_pinned(client, current_url, resolved_ips, timeout_seconds, deadline)
                ) as resp:
                    if time.monotonic() > deadline:
                        raise URLFetchError(
                            f"Timed out fetching URL {current_url}: "
                            f"exceeded {total_timeout_seconds}s total"
                        )
                    if resp.status_code in {301, 302, 303, 307, 308}:
                        location = resp.headers.get("location")
                        if not location:
                            raise URLFetchError(
                                f"Redirect response ({resp.status_code}) missing Location header."
                            )
                        current_url = urllib.parse.urljoin(current_url, location)
                        continue

                    if resp.status_code < 200 or resp.status_code >= 300:
                        raise URLFetchError(
                            f"Failed to fetch URL (HTTP {resp.status_code}): {current_url}"
                        )

                    content_length = resp.headers.get("content-length")
                    if content_length is not None:
                        try:
                            if int(content_length) > max_bytes:
                                raise SizeLimitError(
                                    f"Remote document exceeds max size ({max_bytes} bytes)."
                                )
                        except ValueError:
                            pass

                    buf = bytearray()
                    for chunk in resp.iter_bytes():
                        if time.monotonic() > deadline:
                            raise URLFetchError(
                                f"Timed out fetching URL {current_url}: "
                                f"exceeded {total_timeout_seconds}s total"
                            )
                        buf.extend(chunk)
                        if len(buf) > max_bytes:
                            raise SizeLimitError(
                                f"Remote document exceeds max size ({max_bytes} bytes)."
                            )

                    content_type = resp.headers.get("content-type", "")
                    return bytes(buf), current_url, content_type
            except (SSRFBlockedError, SizeLimitError, URLFetchError):
                raise
            except httpx.TimeoutException as exc:
                raise URLFetchError(f"Timed out fetching URL {current_url}: {exc}") from exc
            except (httpx.HTTPError, httpx.InvalidURL) as exc:
                raise URLFetchError(f"HTTP error fetching URL {current_url}: {exc}") from exc

    raise URLFetchError(f"Exceeded maximum redirects ({max_redirects}) fetching {url}")
