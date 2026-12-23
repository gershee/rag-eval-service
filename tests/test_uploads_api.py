"""Unit tests for collection-scoped uploads, size/SSRF/type guards, UI gating, and rag CLI."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.cli import main as cli_main
from app.config import Settings
from app.main import create_app
from tests.test_extract import make_minimal_docx, make_minimal_pdf


class _DummyEmbedder:
    def embed_documents(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        return [[0.1] * 384 for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        return [0.1] * 384


class _RecordingDB:
    """In-memory fake Postgres pool tracking documents and chunks per collection."""

    def __init__(self, initial_other_docs: int = 0) -> None:
        self.documents: dict[tuple[str, str], dict] = {}
        self.chunks: list[tuple] = []
        self.initial_other_docs = initial_other_docs

    class _Cursor:
        def __init__(self, db: _RecordingDB) -> None:
            self.db = db
            self._rows: list[tuple] = []
            self.rowcount = 0

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute(self, query: str, params=None) -> None:
            q = " ".join(str(query).split())
            if "SELECT COUNT(*) FROM documents WHERE collection = %s AND doc_id <> %s" in q:
                col, doc_id = params
                cnt = sum(1 for (c, d) in self.db.documents if c == col and d != doc_id)
                self._rows = [(cnt + self.db.initial_other_docs,)]
            elif "SELECT COUNT(*) FROM documents WHERE collection = %s" in q:
                (col,) = params
                cnt = sum(1 for (c, _d) in self.db.documents if c == col)
                self._rows = [(cnt,)]
            elif "SELECT strategy, COUNT(*) FROM chunks WHERE collection = %s" in q:
                (col,) = params
                counts: dict[str, int] = {}
                for row in self.db.chunks:
                    if row[0] == col:
                        counts[row[2]] = counts.get(row[2], 0) + 1
                self._rows = list(counts.items())
            elif q.startswith("INSERT INTO documents"):
                col, doc_id, title, url, fmt, sha256, nbytes, fetched_at, lic, chars = params
                self.db.documents[(col, doc_id)] = {
                    "collection": col,
                    "doc_id": doc_id,
                    "title": title,
                    "url": url,
                    "format": fmt,
                    "sha256": sha256,
                    "bytes": nbytes,
                    "fetched_at": fetched_at,
                    "license_note": lic,
                    "raw_text_chars": chars,
                }
            elif q.startswith("DELETE FROM chunks WHERE collection = %s AND doc_id = %s"):
                col, doc_id, strat = params
                self.db.chunks = [
                    r
                    for r in self.db.chunks
                    if not (r[0] == col and r[1] == doc_id and r[2] == strat)
                ]
            elif q.startswith("DELETE FROM documents WHERE collection = %s"):
                (col,) = params
                before = len(self.db.documents)
                self.db.documents = {k: v for k, v in self.db.documents.items() if k[0] != col}
                self.db.chunks = [r for r in self.db.chunks if r[0] != col]
                self.rowcount = before - len(self.db.documents)
            else:
                self._rows = []

        def executemany(self, _query: str, rows: list[tuple]) -> None:
            self.db.chunks.extend(rows)

        def fetchone(self):
            return self._rows[0] if self._rows else (0,)

        def fetchall(self):
            return self._rows

    class _Conn:
        def __init__(self, db: _RecordingDB) -> None:
            self.db = db

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def cursor(self):
            return _RecordingDB._Cursor(self.db)

        def commit(self) -> None:
            pass

    def connection(self):
        return _RecordingDB._Conn(self)

    def close(self) -> None:
        pass


def _make_upload_client(
    *,
    uploads_enabled: bool = True,
    max_upload_bytes: int = 20 * 1024 * 1024,
    max_collection_files: int = 200,
    initial_other_docs: int = 0,
) -> tuple[TestClient, _RecordingDB]:
    settings = Settings(
        _env_file=None,
        uploads_enabled=uploads_enabled,
        max_upload_bytes=max_upload_bytes,
        max_collection_files=max_collection_files,
    )
    app = create_app(settings=settings, init_resources=False)
    db = _RecordingDB(initial_other_docs=initial_other_docs)
    app.state.pool = db
    app.state.embedder = _DummyEmbedder()
    return TestClient(app), db


def test_uploads_disabled_by_default_and_ui_gated() -> None:
    client, _ = _make_upload_client(uploads_enabled=False)
    with client:
        html = client.get("/").text
        assert "Try your own docs" not in html
        assert 'id="upload-form"' not in html
        assert 'id="collection"' not in html

        resp = client.post(
            "/collections/my-docs/documents",
            files={"files": ("note.txt", b"hello world", "text/plain")},
        )
        assert resp.status_code == 403
        assert "UPLOADS_ENABLED=false" in resp.json()["detail"]

        del_resp = client.delete("/collections/my-docs")
        assert del_resp.status_code == 403


def test_uploads_enabled_renders_panel_and_blocks_demo_collection() -> None:
    client, _ = _make_upload_client(uploads_enabled=True)
    with client:
        html = client.get("/").text
        assert "Try your own docs" in html
        assert 'id="upload-form"' in html
        assert 'id="collection"' in html

        demo_resp = client.post(
            "/collections/demo/documents",
            files={"files": ("note.txt", b"hello world", "text/plain")},
        )
        assert demo_resp.status_code == 403

        bad_col = client.post(
            "/collections/BadCol!/documents",
            files={"files": ("note.txt", b"hello world", "text/plain")},
        )
        assert bad_col.status_code == 422


def test_upload_all_five_formats_and_json_url(monkeypatch) -> None:
    client, db = _make_upload_client(uploads_enabled=True)
    pdf_bytes = make_minimal_pdf("PDF upload fixture sentence.")
    docx_bytes = make_minimal_docx("Policy", "DOCX upload fixture sentence.")
    html_bytes = (
        b"<html><head><title>HTML Doc</title></head><body><p>HTML fixture.</p></body></html>"
    )
    md_bytes = b"# Markdown Doc\n\nMarkdown fixture body.\n"
    txt_bytes = b"Plain text fixture body."

    monkeypatch.setattr(
        "app.main.fetch_url_safely",
        lambda url, **_kwargs: (
            b"<html><head><title>Fetched Page</title></head><body><p>Web body.</p></body></html>",
            url,
            "text/html",
        ),
    )

    with client:
        resp = client.post(
            "/collections/gersh-notes/documents",
            files=[
                ("files", ("doc.pdf", pdf_bytes, "application/pdf")),
                (
                    "files",
                    (
                        "doc.docx",
                        docx_bytes,
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    ),
                ),
                ("files", ("doc.html", html_bytes, "text/html")),
                ("files", ("doc.md", md_bytes, "text/markdown")),
                ("files", ("doc.txt", txt_bytes, "text/plain")),
            ],
        )
        assert resp.status_code == 201
        body = resp.json()
        assert body["collection"] == "gersh-notes"
        assert body["total_documents"] == 5
        assert {item["format"] for item in body["ingested"]} == {
            "pdf",
            "docx",
            "html",
            "md",
            "txt",
        }

        url_resp = client.post(
            "/collections/gersh-notes/documents",
            json={"url": "https://example.com/page.html"},
        )
        assert url_resp.status_code == 201
        assert url_resp.json()["total_documents"] == 6
        assert len(db.documents) == 6


def test_upload_enforces_size_type_count_and_ssrf_guards() -> None:
    # Size limit -> 413
    small_client, _ = _make_upload_client(uploads_enabled=True, max_upload_bytes=128)
    with small_client:
        too_big = small_client.post(
            "/collections/my-docs/documents",
            files={"files": ("big.txt", b"a" * 512, "text/plain")},
        )
        assert too_big.status_code == 413

    # File count limit -> 413
    full_client, _ = _make_upload_client(
        uploads_enabled=True, max_collection_files=2, initial_other_docs=2
    )
    with full_client:
        full_resp = full_client.post(
            "/collections/my-docs/documents",
            files={"files": ("one.txt", b"hello", "text/plain")},
        )
        assert full_resp.status_code == 413

    # Disallowed type & SSRF -> 415 / 400
    client, _ = _make_upload_client(uploads_enabled=True)
    with client:
        bad_type = client.post(
            "/collections/my-docs/documents",
            files={"files": ("fake.txt", b"\x89PNG\r\n\x1a\n\x00\x00", "text/plain")},
        )
        assert bad_type.status_code == 415

        ssrf_meta = client.post(
            "/collections/my-docs/documents",
            json={"url": "http://169.254.169.254/latest/meta-data/"},
        )
        assert ssrf_meta.status_code == 400

        ssrf_local = client.post(
            "/collections/my-docs/documents",
            json={"url": "http://127.0.0.1:8000/health"},
        )
        assert ssrf_local.status_code == 400


def test_search_passes_collection_parameter(monkeypatch) -> None:
    seen_collections: list[str] = []

    def fake_hybrid(*_args, **kwargs):
        seen_collections.append(kwargs["collection"])
        return []

    monkeypatch.setattr("app.main.search_hybrid", fake_hybrid)
    client, _ = _make_upload_client(uploads_enabled=True)
    with client:
        r1 = client.get("/search", params={"q": "cold food"})
        assert r1.status_code == 200
        assert r1.json()["collection"] == "demo"

        r2 = client.get("/search", params={"q": "notes", "collection": "gersh-notes"})
        assert r2.status_code == 200
        assert r2.json()["collection"] == "gersh-notes"

        bad = client.get("/search", params={"q": "notes", "collection": "BAD!"})
        assert bad.status_code == 422

    assert seen_collections == ["demo", "gersh-notes"]


def test_cli_ingest_refuses_non_local_db_and_ingests_fixtures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = tmp_path / "sample.md"
    sample.write_text("# Notes\n\nKeep food cold.", encoding="utf-8")

    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pw@ep-remote.neon.tech/rag")
    rc = cli_main(["ingest", str(sample), "--collection", "my-docs"])
    assert rc == 2

    db = _RecordingDB()
    monkeypatch.setenv("DATABASE_URL", "postgresql://rag:rag@127.0.0.1:5432/rag")
    monkeypatch.setattr("app.cli.ensure_schema", lambda _dsn: None)
    monkeypatch.setattr("app.cli.create_pool", lambda _dsn, **_kw: db)
    monkeypatch.setattr("app.cli.build_embedder", lambda *_args: _DummyEmbedder())

    rc_ok = cli_main(["ingest", str(sample), "--collection", "my-docs", "--strategy", "structure"])
    assert rc_ok == 0
    assert ("my-docs", next(iter(db.documents))[1]) in db.documents


def test_upload_and_ask_do_not_block_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None, uploads_enabled=True, generation_provider="extractive")
    app = create_app(settings=settings, init_resources=False)
    app.state.pool = _RecordingDB()
    app.state.embedder = _DummyEmbedder()

    def slow_fetch(*_args, **_kwargs):
        time.sleep(0.5)
        raise __import__("app.safety", fromlist=["URLFetchError"]).URLFetchError("nope")

    def slow_ingest(*_args, **_kwargs):
        time.sleep(0.5)
        return {
            "doc_id": "slow-doc",
            "title": "Slow",
            "url": "",
            "format": "txt",
            "bytes": 5,
            "raw_text_chars": 5,
            "chunks": {"structure": 1},
            "pii_redactions": {},
        }

    def slow_bm25(*_args, **_kwargs):
        time.sleep(0.5)
        return []

    async def check_nonblocking(coro) -> float:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            task = asyncio.create_task(coro(client))
            await asyncio.sleep(0.05)
            t0 = time.monotonic()
            resp = await client.get("/metrics-lite")
            elapsed = time.monotonic() - t0
            assert resp.status_code == 200
            await task
            return elapsed

    monkeypatch.setattr("app.main.fetch_url_safely", slow_fetch)
    dt_fetch = asyncio.run(
        check_nonblocking(
            lambda c: c.post("/collections/my-docs/documents", json={"url": "https://example.com"})
        )
    )
    assert dt_fetch < 0.3

    monkeypatch.setattr("app.main.ingest_single_document", slow_ingest)
    dt_ingest = asyncio.run(
        check_nonblocking(
            lambda c: c.post("/collections/my-docs/documents", json={"text": "hello"})
        )
    )
    assert dt_ingest < 0.3

    monkeypatch.setattr("app.main.search_bm25", slow_bm25)
    dt_ask = asyncio.run(
        check_nonblocking(
            lambda c: c.post(
                "/ask", json={"query": "cold food", "collection": "demo", "mode": "bm25"}
            )
        )
    )
    assert dt_ask < 0.3
