"""Unit tests for the landing page, static assets, favicon, and mobile-friendly /docs."""

from __future__ import annotations

import re
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"


def _extract_first_md_table_lines(path: Path) -> list[str]:
    table_lines: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line.startswith("|") and line.endswith("|"):
            table_lines.append(line)
        elif table_lines:
            break
    return table_lines


def _split_md_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def parse_md_table(path: Path) -> list[list[str]]:
    """Return stripped data rows (skipping header + separator) of the first markdown table."""
    table_lines = _extract_first_md_table_lines(path)
    return [_split_md_row(line) for line in table_lines[2:]]


def _parse_md_table_header(path: Path) -> list[str]:
    table_lines = _extract_first_md_table_lines(path)
    assert len(table_lines) >= 2, f"No markdown table found in {path}"
    return _split_md_row(table_lines[0])


def _make_client() -> TestClient:
    app = create_app(settings=Settings(_env_file=None), init_resources=False)
    return TestClient(app)


def test_root_serves_landing_html() -> None:
    with _make_client() as client:
        resp = client.get("/")
        head_resp = client.head("/")

    assert resp.status_code == 200
    assert head_resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    body = resp.text
    for expected in (
        "rag-eval-service",
        "/docs",
        "https://github.com/gershee/rag-eval-service",
        "https://gershlabs.dev/work/rag-eval-service/",
        "~30 s",
        "Gersh - Daniel Gerstenhaber",
    ):
        assert expected in body


def test_landing_metrics_match_results_files() -> None:
    with _make_client() as client:
        html = client.get("/").text

    matches = re.findall(r'data-metric="([^"]+)"[^>]*>([^<]+)<', html)
    assert len(matches) >= 20

    for key, displayed in matches:
        parts = key.split("|")
        assert len(parts) >= 3, f"Unexpected data-metric key: {key}"
        result_file = RESULTS / parts[0]
        column = parts[-1]
        rowkeys = parts[1:-1]

        headers = _parse_md_table_header(result_file)
        assert column in headers, f"Column {column!r} not in {result_file}"
        col_idx = headers.index(column)

        rows = parse_md_table(result_file)
        matching_rows = [row for row in rows if row[: len(rowkeys)] == rowkeys]
        assert len(matching_rows) == 1, f"Expected unique row for {rowkeys} in {result_file}"
        assert displayed == matching_rows[0][col_idx], f"Mismatch for {key}"

    eval_text = (RESULTS / "eval_results.md").read_text(encoding="utf-8")
    counts_match = re.search(r"(\d+) queries, (\d+) ingested docs", eval_text)
    assert counts_match is not None
    expected_questions, expected_docs = counts_match.groups()
    assert f"{expected_questions}-question eval set" in html
    assert f"{expected_docs} public NYC health-department documents" in html


def test_landing_has_provenance_comment() -> None:
    with _make_client() as client:
        html = client.get("/").text

    comments = re.findall(r"<!--(.*?)-->", html, flags=re.DOTALL)
    assert any("results/eval_results.md" in c and "2026-12-04" in c for c in comments)


def test_favicon() -> None:
    with _make_client() as client:
        ico = client.get("/favicon.ico")
        svg = client.get("/static/favicon.svg")

    assert ico.status_code == 200
    content_type = ico.headers["content-type"].split(";")[0].strip()
    assert content_type in {"image/x-icon", "image/vnd.microsoft.icon"}
    assert ico.content.startswith(b"\x00\x00\x01\x00")

    assert svg.status_code == 200
    assert "<svg" in svg.text


def test_docs_mobile_viewport() -> None:
    with _make_client() as client:
        docs = client.get("/docs")
        openapi = client.get("/openapi.json")

    assert docs.status_code == 200
    assert docs.headers["content-type"].startswith("text/html")
    for expected in (
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "swagger-ui",
        "/openapi.json",
        'href="/"',
    ):
        assert expected in docs.text

    assert openapi.status_code == 200
    schema = openapi.json()
    assert "/search" in schema["paths"]
    assert "/ask" in schema["paths"]
    assert "/" not in schema["paths"]
    assert "Recall@k" in schema["info"]["description"]


def test_landing_js_and_css_served() -> None:
    with _make_client() as client:
        js = client.get("/static/landing.js")
        css = client.get("/static/landing.css")

    assert js.status_code == 200
    assert "/search" in js.text
    assert "textContent" in js.text
    assert "innerHTML" not in js.text

    assert css.status_code == 200


def test_front_door_does_not_need_db() -> None:
    app = create_app(settings=Settings(_env_file=None), init_resources=False)
    app.state.pool = None
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/docs").status_code == 200
        assert client.get("/favicon.ico").status_code == 200
        assert client.get("/health").status_code == 503
