"""Configurable regex + validator PII scrubber and logging filter."""

from __future__ import annotations

import logging
import re
import urllib.parse
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.config import Settings

SUPPORTED_ENTITIES: tuple[str, ...] = ("email", "phone", "ssn", "credit_card")

_ENTITY_TOKENS: dict[str, str] = {
    "email": "[EMAIL]",
    "phone": "[PHONE]",
    "ssn": "[SSN]",
    "credit_card": "[CARD]",
    "custom_term": "[REDACTED]",
    "custom_pattern": "[REDACTED]",
}

# Email: standard local@domain.tld; avoid eating trailing sentence punctuation.
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9_%+-])"
    r"[A-Za-z0-9][A-Za-z0-9._%+-]*@"
    r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,24}\b"
)

# SSN: 3-2-4 with consistent '-' or ' ' separator; validated for area/group/serial rules.
_SSN_RE = re.compile(
    r"(?<!\d)(?<!\d-)(?P<area>\d{3})([- ])(?P<group>\d{2})\2(?P<serial>\d{4})(?!\d)(?!-\d)"
)

# Credit card: 13-19 continuous digits or 3-6 digit groups with consistent space/dash separator.
_CARD_RE = re.compile(
    r"(?<!\d)(?<!\d-)"
    r"(?:\d{13,19}|\d{4}([- ])\d{3,6}\1\d{3,6}(?:\1\d{1,6}){0,2})"
    r"(?!\d)(?!-\d)"
)

# Phone: US/NANP with separators or parens, or international with leading '+'.
_PHONE_US_RE = re.compile(
    r"(?<!\d)(?<!\d-)(?<!\d\.)"
    r"(?:\+?1[ .-])?"
    r"(?:"
    r"\([2-9]\d{2}\)[ .-]?\d{3}[ .-]\d{4}"
    r"|[2-9]\d{2}([- .])\d{3}\1\d{4}"
    r"|[2-9]\d{2} \d{3}-\d{4}"
    r")"
    r"(?!\d)(?!-\d)(?!\.\d)"
)

_PHONE_INTL_RE = re.compile(
    r"(?<![A-Za-z0-9+])"
    r"\+[1-9]\d{0,2}(?:[ .-]+(?:\(\d{1,4}\)|\d{1,5})){2,5}"
    r"(?!\d)(?!-\d)(?!\.\d)"
)


@dataclass(frozen=True)
class PIIMatch:
    """A single detected PII span in original text coordinates."""

    entity: str
    start: int
    end: int
    text: str
    replacement: str


@dataclass(frozen=True)
class ScrubResult:
    """Result of scrubbing text, with per-entity redaction counts."""

    text: str
    counts: dict[str, int]


def _is_valid_ssn(area: str, group: str, serial: str) -> bool:
    area_num = int(area)
    if area_num == 0 or area_num == 666 or area_num >= 900:
        return False
    if group == "00" or serial == "0000":
        return False
    return True


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    if digits[0] == "0":
        return False
    total = 0
    parity = len(digits) % 2
    for idx, ch in enumerate(digits):
        d = ord(ch) - 48
        if idx % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _overlaps(start: int, end: int, occupied: list[tuple[int, int]]) -> bool:
    for o_start, o_end in occupied:
        if start < o_end and end > o_start:
            return True
    return False


class PIIScrubber:
    """Configurable regex and validator-backed PII redactor."""

    def __init__(
        self,
        entities: Iterable[str] = ("email", "phone", "ssn", "credit_card"),
        custom_terms: Iterable[str] = (),
        custom_patterns: Iterable[str] = (),
    ) -> None:
        entity_set: set[str] = set()
        for raw in entities:
            name = raw.strip().lower()
            if not name:
                continue
            if name not in SUPPORTED_ENTITIES:
                raise ValueError(
                    f"Unknown PII entity {raw!r}; expected one of {SUPPORTED_ENTITIES}"
                )
            entity_set.add(name)
        self.entities: frozenset[str] = frozenset(entity_set)

        cleaned_terms = sorted(
            {t.strip() for t in custom_terms if t and t.strip()},
            key=len,
            reverse=True,
        )
        self._custom_term_res: list[re.Pattern[str]] = [
            re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE) for term in cleaned_terms
        ]

        compiled_patterns: list[re.Pattern[str]] = []
        for raw_pat in custom_patterns:
            pat = raw_pat.strip()
            if not pat:
                continue
            try:
                compiled_patterns.append(re.compile(pat))
            except re.error as exc:
                raise ValueError(f"Invalid custom PII regex {pat!r}: {exc}") from exc
        self._custom_pattern_res = compiled_patterns

    def find_matches(self, text: str) -> list[PIIMatch]:
        """Return non-overlapping PII matches in priority order, sorted by start offset."""
        if not text:
            return []

        matches: list[PIIMatch] = []
        occupied: list[tuple[int, int]] = []

        def _add(entity: str, start: int, end: int) -> None:
            if start >= end or _overlaps(start, end, occupied):
                return
            occupied.append((start, end))
            matches.append(
                PIIMatch(
                    entity=entity,
                    start=start,
                    end=end,
                    text=text[start:end],
                    replacement=_ENTITY_TOKENS[entity],
                )
            )

        # Priority: ssn and credit_card before phone so SSNs/cards are not eaten as phones.
        if "ssn" in self.entities:
            for m in _SSN_RE.finditer(text):
                if _is_valid_ssn(m.group("area"), m.group("group"), m.group("serial")):
                    _add("ssn", m.start(), m.end())

        if "credit_card" in self.entities:
            for m in _CARD_RE.finditer(text):
                digits = "".join(ch for ch in m.group(0) if ch.isdigit())
                if _luhn_valid(digits):
                    _add("credit_card", m.start(), m.end())

        if "email" in self.entities:
            for m in _EMAIL_RE.finditer(text):
                _add("email", m.start(), m.end())

        if "phone" in self.entities:
            for m in _PHONE_INTL_RE.finditer(text):
                digits = "".join(ch for ch in m.group(0) if ch.isdigit())
                if 10 <= len(digits) <= 15:
                    _add("phone", m.start(), m.end())
            for m in _PHONE_US_RE.finditer(text):
                _add("phone", m.start(), m.end())

        for term_re in self._custom_term_res:
            for m in term_re.finditer(text):
                _add("custom_term", m.start(), m.end())

        for pat_re in self._custom_pattern_res:
            for m in pat_re.finditer(text):
                _add("custom_pattern", m.start(), m.end())

        matches.sort(key=lambda item: item.start)
        return matches

    def scrub(self, text: str) -> ScrubResult:
        """Scrub PII from text and return the redacted text and per-entity counts."""
        matches = self.find_matches(text)
        if not matches:
            return ScrubResult(text=text, counts={})

        out: list[str] = []
        counts: dict[str, int] = {}
        cursor = 0
        for m in matches:
            out.append(text[cursor : m.start])
            out.append(m.replacement)
            counts[m.entity] = counts.get(m.entity, 0) + 1
            cursor = m.end
        out.append(text[cursor:])
        return ScrubResult(text="".join(out), counts=counts)

    def scrub_text(self, text: str) -> str:
        """Scrub PII from text and return only the redacted string."""
        return self.scrub(text).text


class PIILogFilter(logging.Filter):
    """Logging filter that formats and scrubs PII from every LogRecord message."""

    def __init__(self, scrubber: PIIScrubber) -> None:
        super().__init__()
        self.scrubber = scrubber

    def _scrub_value(self, value: object) -> object:
        if not isinstance(value, str):
            return value
        # Request paths arrive percent-encoded (john%40example.com); check the decoded form.
        if "%" in value or "+" in value:
            decoded = urllib.parse.unquote_plus(value)
            if decoded != value and self.scrubber.find_matches(decoded):
                return self.scrubber.scrub_text(decoded)
        return self.scrubber.scrub_text(value)

    def filter(self, record: logging.LogRecord) -> bool:
        # Scrub args in place first so formatters that unpack record.args (uvicorn's
        # AccessFormatter expects a 5-tuple) keep working.
        if isinstance(record.args, tuple):
            record.args = tuple(self._scrub_value(a) for a in record.args)
        elif isinstance(record.args, Mapping):
            record.args = {k: self._scrub_value(v) for k, v in record.args.items()}
        if isinstance(record.msg, str):
            record.msg = self.scrubber.scrub_text(record.msg)
        # PII can still straddle msg/arg boundaries; collapse to a scrubbed string when safe.
        if record.args and not record.name.startswith("uvicorn.access"):
            try:
                rendered = record.getMessage()
            except (TypeError, ValueError):
                rendered = None
            if rendered is not None and self.scrubber.find_matches(rendered):
                record.msg = self.scrubber.scrub_text(rendered)
                record.args = None
        if record.exc_text:
            record.exc_text = self.scrubber.scrub_text(record.exc_text)
        return True


def _attach_filter_idempotent(target: logging.Logger | logging.Handler, flt: PIILogFilter) -> None:
    for existing in list(target.filters):
        if isinstance(existing, PIILogFilter):
            target.removeFilter(existing)
    target.addFilter(flt)


def install_log_scrubbing(scrubber: PIIScrubber) -> PIILogFilter:
    """Attach a PIILogFilter idempotently to root logger handlers and the app logger."""
    flt = PIILogFilter(scrubber)
    root = logging.getLogger()
    _attach_filter_idempotent(root, flt)
    for handler in root.handlers:
        _attach_filter_idempotent(handler, flt)

    # uvicorn's loggers have their own handlers and do not propagate to root, and the
    # access log carries the full request path including ?q=... query strings.
    for name in ("app", "uvicorn", "uvicorn.access", "uvicorn.error"):
        named = logging.getLogger(name)
        _attach_filter_idempotent(named, flt)
        for handler in named.handlers:
            _attach_filter_idempotent(handler, flt)

    for name, obj in list(logging.root.manager.loggerDict.items()):
        if isinstance(obj, logging.Logger) and (name == "app" or name.startswith("app.")):
            _attach_filter_idempotent(obj, flt)
            for handler in obj.handlers:
                _attach_filter_idempotent(handler, flt)

    return flt


def build_scrubber(settings: Settings) -> PIIScrubber | None:
    """Build a configured PIIScrubber from application settings, or None if disabled."""
    if not settings.pii_scrub_enabled:
        return None
    entities = [e.strip() for e in settings.pii_entities.split(",") if e.strip()]
    custom_terms = [t.strip() for t in settings.pii_custom_terms.split(",") if t.strip()]
    custom_patterns = [p.strip() for p in settings.pii_custom_patterns.split("||") if p.strip()]
    return PIIScrubber(
        entities=entities,
        custom_terms=custom_terms,
        custom_patterns=custom_patterns,
    )
