"""Integration tests for multi-format ingestion, CLI, collection isolation, and safety."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from tests.test_extract import make_minimal_docx, make_minimal_pdf

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8012")
LOCAL_DB_URL = os.environ.get("DATABASE_URL", "postgresql://rag:rag@127.0.0.1:5432/rag")


@pytest.mark.integration
def test_any_data_ingest_isolation_and_safety(tmp_path: Path) -> None:
    alpha = "it-col-alpha"
    beta = "it-col-beta"

    pdf_bytes = make_minimal_pdf("Sentinel nebula_pdf_8832 describes cold brine calibration.")
    docx_bytes = make_minimal_docx(
        "DOCX Section",
        "Sentinel quasar_docx_9921 covers quarterly compliance audits.",
    )
    html_bytes = (
        b"<html><head><title>HTML Fixture</title></head><body>"
        b"<main><h1>Rules</h1><p>Sentinel solstice_html_7741 applies to storage.</p></main>"
        b"</body></html>"
    )
    md_bytes = b"# Markdown Fixture\n\nSentinel tundra_md_6650 specifies freezer defrost logs.\n"
    txt_bytes = b"Sentinel zephyrium_alpha_protocol_41f states daily thermometer checks.\n"

    beta_file = tmp_path / "beta_notes.md"
    beta_file.write_text(
        "# Beta Guide\n\nSentinel cobalt_beta_protocol_5519 covers shipping dock seals.\n",
        encoding="utf-8",
    )

    with httpx.Client(base_url=API_URL, timeout=30.0) as client:
        try:
            # 1. API upload of all 5 formats into alpha
            resp = client.post(
                f"/collections/{alpha}/documents",
                files=[
                    ("files", ("alpha.pdf", pdf_bytes, "application/pdf")),
                    (
                        "files",
                        (
                            "alpha.docx",
                            docx_bytes,
                            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        ),
                    ),
                    ("files", ("alpha.html", html_bytes, "text/html")),
                    ("files", ("alpha.md", md_bytes, "text/markdown")),
                    ("files", ("alpha.txt", txt_bytes, "text/plain")),
                ],
            )
            assert resp.status_code == 201, resp.text
            payload = resp.json()
            assert payload["collection"] == alpha
            assert payload["total_documents"] == 5
            assert {item["format"] for item in payload["ingested"]} == {
                "pdf",
                "docx",
                "html",
                "md",
                "txt",
            }

            # 2. CLI ingest into beta using the installed `rag` console script
            rag_bin = str(Path(sys.executable).parent / "rag")
            env = dict(os.environ)
            env["DATABASE_URL"] = LOCAL_DB_URL
            env["EMBEDDING_BACKEND"] = "fastembed"
            env["EMBEDDING_MODEL"] = "BAAI/bge-small-en-v1.5"
            proc = subprocess.run(
                [
                    rag_bin,
                    "ingest",
                    str(beta_file),
                    "--collection",
                    beta,
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"CLI failed: {proc.stderr}"

            # 3. Verify all 5 formats searchable in alpha and isolated from beta & demo
            alpha_queries = [
                ("nebula_pdf_8832", "pdf"),
                ("quasar_docx_9921", "docx"),
                ("solstice_html_7741", "html"),
                ("tundra_md_6650", "md"),
                ("zephyrium_alpha_protocol_41f", "txt"),
            ]
            for term, expected_fmt in alpha_queries:
                for mode in ("vector", "bm25", "hybrid"):
                    for strategy in ("fixed", "structure"):
                        r_alpha = client.get(
                            "/search",
                            params={
                                "q": term,
                                "collection": alpha,
                                "mode": mode,
                                "strategy": strategy,
                                "k": 5,
                            },
                        )
                        assert r_alpha.status_code == 200
                        hits = r_alpha.json()["results"]
                        assert len(hits) >= 1
                        assert all(h["collection"] == alpha for h in hits)
                        if mode in ("bm25", "hybrid"):
                            assert any(
                                h["format"] == expected_fmt and term in h["text"] for h in hits
                            )

                        r_beta = client.get(
                            "/search",
                            params={
                                "q": term,
                                "collection": beta,
                                "mode": mode,
                                "strategy": strategy,
                                "k": 5,
                            },
                        )
                        assert r_beta.status_code == 200
                        assert all(h["collection"] == beta for h in r_beta.json()["results"])
                        assert not any(term in h["text"] for h in r_beta.json()["results"])

            # 4. Verify beta searchable and isolated from alpha and demo
            for mode in ("vector", "bm25", "hybrid"):
                r_beta_hit = client.get(
                    "/search",
                    params={
                        "q": "cobalt_beta_protocol_5519",
                        "collection": beta,
                        "mode": mode,
                        "k": 5,
                    },
                )
                assert r_beta_hit.status_code == 200
                beta_hits = r_beta_hit.json()["results"]
                assert len(beta_hits) >= 1
                assert all(h["collection"] == beta for h in beta_hits)

                r_demo = client.get(
                    "/search",
                    params={"q": "cobalt_beta_protocol_5519", "mode": mode, "k": 5},
                )
                assert r_demo.status_code == 200
                assert all(h["collection"] == "demo" for h in r_demo.json()["results"])
                assert not any(
                    "cobalt_beta_protocol_5519" in h["text"] for h in r_demo.json()["results"]
                )

            # 5. Safety checks against live server
            demo_reject = client.post(
                "/collections/demo/documents",
                files={"files": ("bad.txt", b"cannot touch demo", "text/plain")},
            )
            assert demo_reject.status_code == 403

            ssrf_reject = client.post(
                f"/collections/{alpha}/documents",
                json={"url": "http://169.254.169.254/latest/meta-data/"},
            )
            assert ssrf_reject.status_code == 400

            ssrf_local = client.post(
                f"/collections/{alpha}/documents",
                json={"url": f"{API_URL}/health"},
            )
            assert ssrf_local.status_code == 400

            type_reject = client.post(
                f"/collections/{alpha}/documents",
                files={"files": ("fake.txt", b"\x89PNG\r\n\x1a\n\x00\x00", "text/plain")},
            )
            assert type_reject.status_code == 415
        finally:
            client.delete(f"/collections/{alpha}")
            client.delete(f"/collections/{beta}")
            cols = client.get("/collections").json()["collections"]
            names = {c["name"] for c in cols}
            assert alpha not in names
            assert beta not in names
