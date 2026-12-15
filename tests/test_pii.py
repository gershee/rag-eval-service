"""Unit tests for configurable PII scrubber and logging filter."""

from __future__ import annotations

import logging

import pytest

from app.config import Settings
from app.pii import PIIScrubber, build_scrubber, install_log_scrubbing


def test_email_and_phone_positives() -> None:
    scrubber = PIIScrubber()
    text = (
        "Email alice.smith+ops@nyc.gov or bob@sub.example.co.uk. "
        "Phones: (212) 555-0187, 212-555-0188, 212.555.0189, "
        "+1 212 555 0190, and +44 20 7946 0958."
    )
    res = scrubber.scrub(text)
    assert "alice.smith+ops@nyc.gov" not in res.text
    assert "bob@sub.example.co.uk" not in res.text
    assert "555-0187" not in res.text
    assert "555-0188" not in res.text
    assert "555.0189" not in res.text
    assert "555 0190" not in res.text
    assert "7946 0958" not in res.text
    assert res.counts["email"] == 2
    assert res.counts["phone"] == 5
    assert "[EMAIL]" in res.text
    assert "[PHONE]" in res.text


def test_regulation_negatives_not_scrubbed() -> None:
    scrubber = PIIScrubber()
    samples = [
        "Cold food must be held at 41 degrees Fahrenheit or below.",
        "See 21 CFR 117.3 and Section 81.09 for full details.",
        "Published on 2025-12-01 with effective year 2026.",
        "Restaurants scoring 0 to 13 points earn an A grade.",
        "Toll-free prefix 1-800 alone is not a complete phone number.",
        "Tracking identifier 98765432101234567890 without separators.",
        "ZIP code 10013 and fine of $1,000 or $200.",
    ]
    for text in samples:
        res = scrubber.scrub(text)
        assert res.text == text, f"Unexpected redaction in {text!r} -> {res.text!r}"
        assert res.counts == {}


def test_ssn_valid_and_invalid_and_precedence_over_phone() -> None:
    scrubber = PIIScrubber()
    res = scrubber.scrub("Valid SSNs: 123-45-6789 and 234 56 7890.")
    assert res.text == "Valid SSNs: [SSN] and [SSN]."
    assert res.counts == {"ssn": 2}

    invalid = "Invalid SSNs: 000-12-3456, 666-12-3456, 901-12-3456, 123-00-4567, 123-45-0000."
    res_invalid = scrubber.scrub(invalid)
    assert res_invalid.text == invalid
    assert res_invalid.counts == {}


def test_credit_card_luhn_check_and_precedence() -> None:
    scrubber = PIIScrubber()
    # 4111-1111-1111-1111 and 3782 822463 10005 are Luhn-valid test numbers.
    valid_text = "Cards: 4111-1111-1111-1111 and 3782 822463 10005."
    res = scrubber.scrub(valid_text)
    assert res.text == "Cards: [CARD] and [CARD]."
    assert res.counts == {"credit_card": 2}

    # Flip last digit so Luhn fails -> must NOT be scrubbed as card or phone.
    invalid_text = "Not cards: 4111-1111-1111-1112 and 0000-0000-0000-0000."
    res_inv = scrubber.scrub(invalid_text)
    assert res_inv.text == invalid_text
    assert res_inv.counts == {}


def test_custom_terms_and_patterns_and_bad_regex() -> None:
    scrubber = PIIScrubber(
        entities=(),
        custom_terms=("Project Nightingale", "Nightingale"),
        custom_patterns=(r"\bEMP-\d{5}\b",),
    )
    res = scrubber.scrub("Employee EMP-12345 leads project nightingale and NightingaleOps.")
    # Longest term matched first; whole-word avoids matching NightingaleOps.
    assert res.text == "Employee [REDACTED] leads [REDACTED] and NightingaleOps."
    assert res.counts == {"custom_term": 1, "custom_pattern": 1}

    with pytest.raises(ValueError, match="Invalid custom PII regex"):
        PIIScrubber(custom_patterns=("[unclosed",))

    with pytest.raises(ValueError, match="Unknown PII entity"):
        PIIScrubber(entities=("unknown_entity",))


def test_build_scrubber_from_settings() -> None:
    disabled = Settings(_env_file=None, pii_scrub_enabled=False)
    assert build_scrubber(disabled) is None

    enabled = Settings(
        _env_file=None,
        pii_scrub_enabled=True,
        pii_entities="email,ssn",
        pii_custom_terms="SecretCorp",
        pii_custom_patterns=r"\bCASE-\d{2,4}\b||\bACCT-\d{3}\b",
    )
    scrubber = build_scrubber(enabled)
    assert scrubber is not None
    res = scrubber.scrub("SecretCorp CASE-42 ACCT-999 a@b.com (212) 555-0187")
    assert res.text == "[REDACTED] [REDACTED] [REDACTED] [EMAIL] (212) 555-0187"


def test_log_filter_scrubs_logged_messages(caplog: pytest.LogCaptureFixture) -> None:
    scrubber = PIIScrubber()
    install_log_scrubbing(scrubber)
    # Installing twice is idempotent (does not duplicate filters).
    install_log_scrubbing(scrubber)

    app_logger = logging.getLogger("app.test_pii_check")
    with caplog.at_level(logging.INFO, logger="app.test_pii_check"):
        app_logger.info(
            "Caller %s with SSN %s called %s", "jane@acme.org", "123-45-6789", "(212) 555-0187"
        )

    assert len(caplog.records) == 1
    msg = caplog.records[0].getMessage()
    assert "jane@acme.org" not in msg
    assert "123-45-6789" not in msg
    assert "555-0187" not in msg
    assert "[EMAIL]" in msg
    assert "[SSN]" in msg
    assert "[PHONE]" in msg


def test_security_eval_span_prf_helpers() -> None:
    import json
    from pathlib import Path

    from evals.run_security_eval import compute_span_prf, evaluate_pii_fixtures

    gold = [("email", 0, 10), ("phone", 15, 29), ("ssn", 35, 46)]
    pred = [("email", 0, 10), ("phone", 15, 29), ("phone", 50, 62)]
    res = compute_span_prf(gold, pred)
    assert res["email"]["precision"] == 1.0
    assert res["email"]["recall"] == 1.0
    assert res["phone"]["tp"] == 1
    assert res["phone"]["fp"] == 1
    assert res["phone"]["precision"] == 0.5
    assert res["phone"]["recall"] == 1.0
    assert res["ssn"]["fn"] == 1
    assert res["ssn"]["recall"] == 0.0
    assert res["overall"]["tp"] == 2
    assert res["overall"]["fp"] == 1
    assert res["overall"]["fn"] == 1

    # Verify every span in evals/pii_fixtures.jsonl aligns verbatim with text
    fixtures_path = Path("evals/pii_fixtures.jsonl")
    fixtures = [
        json.loads(line)
        for line in fixtures_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(fixtures) >= 40
    for item in fixtures:
        for sp in item["spans"]:
            assert item["text"][sp["start"] : sp["end"]] == sp["text"]
    scored = evaluate_pii_fixtures(fixtures, PIIScrubber())
    assert scored["by_entity"]["overall"]["f1"] >= 0.95
