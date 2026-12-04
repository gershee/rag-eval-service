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
