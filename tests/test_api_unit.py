"""Unit tests for FastAPI endpoints with mocked pool/embedder (no DB or torch needed)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


class _DummyEmbedder:
    def embed_query(self, query: str) -> list[float]:
        return [0.1] * 384


class _DummyPool:
    class _ConnCtx:
        def __enter__(self):
            return object()

        def __exit__(self, *_args):
            return False

    def connection(self):
        return self._ConnCtx()


def test_ask_returns_501_when_generation_disabled() -> None:
    settings = Settings(_env_file=None, generation_provider="none")
    app = create_app(settings=settings, init_resources=False)
    with TestClient(app) as client:
        resp = client.post("/ask", json={"query": "What is Grade A?"})
    assert resp.status_code == 501
    assert "GENERATION_PROVIDER=none" in resp.json()["detail"]


def test_search_and_metrics_lite_with_mocked_retrieval(monkeypatch) -> None:
    fake_hits = [
        {
            "chunk_id": 1,
            "doc_id": "restaurant-grading-faq",
            "strategy": "structure",
            "ordinal": 0,
            "text": "Restaurants with a score between 0 and 13 points earn an A.",
            "char_start": 0,
            "char_end": 58,
            "title": "Restaurant Grading FAQ",
            "url": "https://www.nyc.gov/example.pdf",
            "format": "pdf",
            "score": 0.032,
            "vector_score": 0.88,
            "bm25_score": 0.42,
        }
    ]
    monkeypatch.setattr("app.main.search_hybrid", lambda *_args, **_kwargs: fake_hits)

    settings = Settings(_env_file=None)
    app = create_app(settings=settings, init_resources=False)
    app.state.pool = _DummyPool()
    app.state.embedder = _DummyEmbedder()

    with TestClient(app) as client:
        resp = client.get("/search", params={"q": "Grade A score", "k": 5, "mode": "hybrid"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["mode"] == "hybrid"
        assert body["strategy"] == "structure"
        assert len(body["results"]) == 1
        assert body["results"][0]["doc_id"] == "restaurant-grading-faq"

        bad = client.get("/search", params={"q": "Grade A", "mode": "invalid"})
        assert bad.status_code == 422

        metrics = client.get("/metrics-lite")
        assert metrics.status_code == 200
        m_body = metrics.json()
        assert m_body["total_search_requests"] == 1
        assert m_body["requests_by_mode_strategy"] == {"hybrid:structure": 1}


def test_startup_initializes_schema_before_pool_on_empty_db(monkeypatch) -> None:
    """Empty-DB startup must create pgvector/schema on a plain connection before pool configure."""
    from pgvector.psycopg import register_vector

    state: dict[str, object] = {
        "has_vector": False,
        "has_tables": False,
        "events": [],
        "closed": False,
    }
    events: list[str] = state["events"]  # type: ignore[assignment]

    class _FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute(self, query, _params=None) -> None:
            sql_text = str(query)
            if "CREATE EXTENSION IF NOT EXISTS vector" in sql_text:
                state["has_vector"] = True
            if "CREATE TABLE IF NOT EXISTS chunks" in sql_text:
                assert state["has_vector"] is True
                state["has_tables"] = True

        def fetchall(self) -> list[tuple]:
            return []

    class _FakePlainConn:
        def __enter__(self):
            events.append("plain_connect")
            return self

        def __exit__(self, exc_type, *_args):
            events.append("plain_close")
            return False

        def cursor(self):
            return _FakeCursor()

        def commit(self) -> None:
            events.append("schema_commit")

    class _FakePoolConn:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def cursor(self):
            return _FakeCursor()

    class _FakePool:
        def __init__(self, *, conninfo, min_size, max_size, configure, check, open):
            assert open is True
            assert configure is register_vector
            events.append("create_pool")
            if not state["has_vector"]:
                raise ValueError("vector type not found in the database")
            events.append("register_vector_ok")

        def connection(self):
            return _FakePoolConn()

        def close(self) -> None:
            state["closed"] = True

    monkeypatch.setattr("app.db.psycopg.connect", lambda _dsn: _FakePlainConn())
    monkeypatch.setattr("app.db.ConnectionPool", _FakePool)
    monkeypatch.setattr("app.main.build_embedder", lambda _model, _backend: _DummyEmbedder())

    settings = Settings(_env_file=None)
    app = create_app(settings=settings, init_resources=True)

    with TestClient(app) as client:
        assert state["has_vector"] is True
        assert state["has_tables"] is True
        assert events == [
            "plain_connect",
            "schema_commit",
            "plain_close",
            "create_pool",
            "register_vector_ok",
        ]

        health = client.get("/health")
        assert health.status_code == 200
        h_body = health.json()
        assert h_body["status"] == "ok"
        assert h_body["database"] == "ok"
        assert h_body["chunk_counts"] == {}
        assert h_body["ingested_doc_ids"] == []

        for mode in ("vector", "bm25", "hybrid"):
            resp = client.get("/search", params={"q": "cold holding", "mode": mode})
            assert resp.status_code == 200
            assert resp.json()["results"] == []

    assert state["closed"] is True
