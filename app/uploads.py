"""Document upload parsing and collection-scoped ingestion helpers."""

from __future__ import annotations

import hashlib
import re
import urllib.parse
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from fastapi import Request
from psycopg import Connection

from app.chunking import chunk_text
from app.config import Settings
from app.embeddings import EmbeddingModel
from app.extract import (
    ExtractionError,
    extract_document_bytes,
    extract_html_title,
    extract_markdown_title,
)
from app.pii import PIIScrubber
from app.safety import SizeLimitError, sniff_document_format, validate_collection_name

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9]+")
_BOUNDARY_RE = re.compile(r'boundary=(?:"([^"]+)"|([^;\s]+))', re.I)
_PARAM_RE = re.compile(r';\s*([a-zA-Z0-9_*]+)=(?:"([^"]*)"|([^;\s]*))')


@dataclass(frozen=True)
class UploadedItem:
    """In-memory document payload ready for sniffing, extraction, and ingestion."""

    filename: str | None
    content_type: str
    data: bytes
    source_url: str = ""


def parse_multipart_form(
    content_type: str, body: bytes
) -> tuple[dict[str, list[str]], list[UploadedItem]]:
    """Binary-safe RFC 7578 multipart/form-data parser without external dependencies."""
    match = _BOUNDARY_RE.search(content_type or "")
    if not match:
        raise ValueError("Missing multipart boundary in Content-Type header.")
    boundary_str = match.group(1) or match.group(2)
    boundary = boundary_str.encode("latin-1")
    delimiter = b"--" + boundary

    fields: dict[str, list[str]] = {}
    files: list[UploadedItem] = []

    raw_parts = body.split(delimiter)
    for raw_part in raw_parts[1:]:
        if raw_part.startswith(b"--"):
            break
        if raw_part.startswith(b"\r\n"):
            part = raw_part[2:]
        elif raw_part.startswith(b"\n"):
            part = raw_part[1:]
        else:
            part = raw_part

        if part.endswith(b"\r\n"):
            part = part[:-2]
        elif part.endswith(b"\n"):
            part = part[:-1]

        sep_idx = part.find(b"\r\n\r\n")
        sep_len = 4
        if sep_idx == -1:
            sep_idx = part.find(b"\n\n")
            sep_len = 2
        if sep_idx == -1:
            continue

        header_bytes = part[:sep_idx]
        payload = part[sep_idx + sep_len :]

        headers: dict[str, str] = {}
        for line in header_bytes.decode("latin-1").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        disp = headers.get("content-disposition", "")
        if not disp:
            continue

        params: dict[str, str] = {}
        for p_match in _PARAM_RE.finditer(disp):
            key = p_match.group(1).lower()
            val = p_match.group(2) if p_match.group(2) is not None else (p_match.group(3) or "")
            params[key] = val

        name = params.get("name")
        filename = params.get("filename")
        if filename is None and "filename*" in params:
            raw_fn = params["filename*"]
            if "''" in raw_fn:
                _, encoded_fn = raw_fn.split("''", 1)
                filename = urllib.parse.unquote(encoded_fn)
            else:
                filename = raw_fn

        part_ctype = headers.get("content-type", "application/octet-stream")
        if filename is not None:
            if filename == "" and len(payload) == 0:
                continue
            files.append(
                UploadedItem(
                    filename=Path(filename).name if filename else None,
                    content_type=part_ctype,
                    data=payload,
                )
            )
        elif name is not None:
            fields.setdefault(name, []).append(payload.decode("utf-8", errors="replace"))

    return fields, files


async def read_request_body_limited(request: Request, max_bytes: int) -> bytes:
    """Read request body while strictly enforcing a byte cap."""
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > max_bytes:
                raise SizeLimitError(f"Request body exceeds limit ({max_bytes} bytes).")
        except ValueError:
            pass

    buf = bytearray()
    async for chunk in request.stream():
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise SizeLimitError(f"Request body exceeds limit ({max_bytes} bytes).")
    return bytes(buf)


def _slugify(value: str, fallback: str = "document") -> str:
    cleaned = _SLUG_CLEAN_RE.sub("-", value.lower()).strip("-")
    return cleaned or fallback


def derive_title(
    *,
    explicit_title: str | None,
    fmt: str,
    data: bytes,
    filename: str | None,
    source_url: str = "",
) -> str:
    """Choose a human-readable title from explicit input, document metadata, or source."""
    if explicit_title and explicit_title.strip():
        return explicit_title.strip()[:240]

    if fmt in {"html", "htm"}:
        html_title = extract_html_title(data.decode("utf-8", errors="replace"))
        if html_title:
            return html_title[:240]
    elif fmt in {"md", "markdown"}:
        md_title = extract_markdown_title(data.decode("utf-8", errors="replace"))
        if md_title:
            return md_title[:240]

    if filename:
        stem = Path(filename).stem.strip()
        if stem:
            return stem[:240]

    if source_url:
        parsed = urllib.parse.urlparse(source_url)
        tail = Path(parsed.path).name or parsed.netloc
        if tail:
            return tail[:240]

    return "Untitled document"


def derive_doc_id(
    *,
    sha256_hex: str,
    filename: str | None = None,
    source_url: str = "",
    title: str = "",
) -> str:
    """Create a stable, collision-resistant doc_id within a collection."""
    base = ""
    if filename:
        base = Path(filename).stem
    elif source_url:
        parsed = urllib.parse.urlparse(source_url)
        base = f"{parsed.netloc}-{parsed.path.strip('/')}"
    elif title:
        base = title
    slug = _slugify(base)[:100]
    return f"{slug}-{sha256_hex[:8]}"


def ingest_single_document(
    conn: Connection,
    *,
    collection: str,
    data: bytes,
    embedder: EmbeddingModel,
    settings: Settings,
    filename: str | None = None,
    content_type: str | None = None,
    source_url: str = "",
    explicit_title: str | None = None,
    strategies: list[str] | None = None,
    license_note: str = "user-uploaded",
    scrubber: PIIScrubber | None = None,
) -> dict[str, object]:
    """Validate, sniff, extract, chunk, embed, and upsert one document into a collection."""
    col = validate_collection_name(collection)
    if len(data) > settings.max_upload_bytes:
        raise SizeLimitError(
            f"Document size ({len(data)} bytes) exceeds max_upload_bytes "
            f"({settings.max_upload_bytes} bytes)."
        )

    fmt = sniff_document_format(data, filename=filename, content_type=content_type)
    text = extract_document_bytes(data, fmt)
    if not text or not text.strip():
        raise ExtractionError("No readable text could be extracted from document.")

    raw_text_chars = len(text)
    pii_redactions: dict[str, int] = {}
    if scrubber is not None:
        scrub_result = scrubber.scrub(text)
        text = scrub_result.text
        pii_redactions = dict(scrub_result.counts)

    sha256_hex = hashlib.sha256(data).hexdigest()
    title = derive_title(
        explicit_title=explicit_title,
        fmt=fmt,
        data=data,
        filename=filename,
        source_url=source_url,
    )
    doc_id = derive_doc_id(
        sha256_hex=sha256_hex,
        filename=filename,
        source_url=source_url,
        title=title,
    )

    with conn.cursor() as cur:
        cur.execute(
            "SELECT COUNT(*) FROM documents WHERE collection = %s AND doc_id <> %s;",
            (col, doc_id),
        )
        row = cur.fetchone()
        other_count = int(row[0]) if row else 0
        if other_count >= settings.max_collection_files:
            raise SizeLimitError(
                f"Collection {col!r} has reached the maximum of "
                f"{settings.max_collection_files} files."
            )

        fetched_at = datetime.now(UTC).isoformat()
        cur.execute(
            """
            INSERT INTO documents (
                collection, doc_id, title, url, format, sha256, bytes,
                fetched_at, license_note, raw_text_chars
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (collection, doc_id) DO UPDATE SET
                title = EXCLUDED.title,
                url = EXCLUDED.url,
                format = EXCLUDED.format,
                sha256 = EXCLUDED.sha256,
                bytes = EXCLUDED.bytes,
                fetched_at = EXCLUDED.fetched_at,
                license_note = EXCLUDED.license_note,
                raw_text_chars = EXCLUDED.raw_text_chars;
            """,
            (
                col,
                doc_id,
                title,
                source_url,
                fmt,
                sha256_hex,
                len(data),
                fetched_at,
                license_note,
                raw_text_chars,
            ),
        )

        target_strategies = strategies or ["fixed", "structure"]
        chunk_counts: dict[str, int] = {}
        for strategy in target_strategies:
            chunks = chunk_text(text, strategy=strategy, settings=settings)
            cur.execute(
                "DELETE FROM chunks WHERE collection = %s AND doc_id = %s AND strategy = %s;",
                (col, doc_id, strategy),
            )
            if chunks:
                vectors = embedder.embed_documents([c.text for c in chunks], batch_size=32)
                rows = [
                    (
                        col,
                        doc_id,
                        strategy,
                        chunk.ordinal,
                        chunk.text,
                        chunk.char_start,
                        chunk.char_end,
                        vec,
                    )
                    for chunk, vec in zip(chunks, vectors, strict=True)
                ]
                cur.executemany(
                    """
                    INSERT INTO chunks (
                        collection, doc_id, strategy, ordinal,
                        text, char_start, char_end, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
                    """,
                    rows,
                )
            chunk_counts[strategy] = len(chunks)

    conn.commit()
    return {
        "doc_id": doc_id,
        "title": title,
        "url": source_url,
        "format": fmt,
        "bytes": len(data),
        "raw_text_chars": raw_text_chars,
        "chunks": chunk_counts,
        "pii_redactions": pii_redactions,
    }
