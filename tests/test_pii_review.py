"""Reviewer-written PII checks: uvicorn access logs and cases not in the eval fixtures."""

from __future__ import annotations

import logging

import pytest
from uvicorn.logging import AccessFormatter

from app.pii import PIILogFilter, PIIScrubber


def _access_record(full_path: str) -> logging.LogRecord:
    # Mirrors uvicorn.protocols.http: access_logger.info(fmt, client, method, path, ver, status)
    return logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg='%s - "%s %s HTTP/%s" %d',
        args=("127.0.0.1:5555", "GET", full_path, "1.1", 200),
        exc_info=None,
    )


def test_uvicorn_access_log_query_string_is_scrubbed_and_formatter_still_works() -> None:
    flt = PIILogFilter(PIIScrubber())
    record = _access_record("/search?q=email+jane.doe%40example.com+or+212-555-0187&k=5")
    assert flt.filter(record) is True
    line = AccessFormatter(fmt="%(client_addr)s - %(request_line)s %(status_code)s").format(record)
    assert "jane.doe" not in line
    assert "%40example" not in line
    assert "555-0187" not in line
    assert "[EMAIL]" in line and "[PHONE]" in line
    assert "GET /search?q=" in line


def test_access_log_without_pii_is_left_alone() -> None:
    flt = PIILogFilter(PIIScrubber())
    path = "/search?q=cold+holding+41+degrees&k=5"
    record = _access_record(path)
    flt.filter(record)
    assert record.args[2] == path


def test_pii_split_across_msg_and_args_is_scrubbed() -> None:
    flt = PIILogFilter(PIIScrubber())
    record = logging.LogRecord(
        "app.x", logging.INFO, __file__, 1, "contact %s@%s", ("jo", "x.org"), None
    )
    flt.filter(record)
    assert "jo@x.org" not in record.getMessage()


@pytest.mark.parametrize(
    "text",
    [
        "Hold at 135 degrees F, cool to 70 F within 2 hours and to 41 F within 4 more hours.",
        "See 21 CFR 117.3 and Article 81.09(a)(2); scores of 0-13 points earn an A.",
        "Effective 2025-12-01; fees range $280 to $1,000; ZIP 10013.",
        "Permit no. 50012345678 issued under section 17-307.",
        "Call 311 for complaints.",
    ],
)
def test_regulation_text_negatives_not_in_fixture_file(text: str) -> None:
    assert PIIScrubber().find_matches(text) == []


@pytest.mark.parametrize(
    ("text", "entity"),
    [
        ("reach me at First.Last+tag@sub.example.co.uk today", "email"),
        ("cell +1 (917) 555-0143 after 5pm", "phone"),
        ("ssn 078 05 1121 on file", "ssn"),
        ("card 4111-1111-1111-1111 exp 12/29", "credit_card"),
    ],
)
def test_positive_cases_not_in_fixture_file(text: str, entity: str) -> None:
    assert [m.entity for m in PIIScrubber().find_matches(text)] == [entity]
