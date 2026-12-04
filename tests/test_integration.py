"""Integration smoke tests against a live running API + Postgres/pgvector stack."""

from __future__ import annotations

import os

import httpx
import pytest

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")


@pytest.mark.integration
def test_live_health_search_and_ask_disabled() -> None:
    with httpx.Client(base_url=API_URL, timeout=15.0) as client:
        health = client.get("/health")
        assert health.status_code == 200
        h_data = health.json()
        assert h_data["status"] == "ok"
        assert h_data["database"] == "ok"
        assert h_data["chunk_counts"].get("fixed", 0) > 0
        assert h_data["chunk_counts"].get("structure", 0) > 0

        for strategy in ("fixed", "structure"):
            for mode in ("vector", "bm25", "hybrid"):
                res = client.get(
                    "/search",
                    params={
                        "q": "temperature danger zone cold holding",
                        "k": 5,
                        "mode": mode,
                        "strategy": strategy,
                    },
                )
                assert res.status_code == 200
                payload = res.json()
                assert len(payload["results"]) > 0

        ask = client.post("/ask", json={"query": "What is the temperature danger zone?"})
        assert ask.status_code == 501
