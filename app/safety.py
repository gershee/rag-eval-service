"""Collection validation and safety helpers."""

from __future__ import annotations

import re

DEFAULT_COLLECTION = "demo"
COLLECTION_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$")


def validate_collection_name(name: str) -> str:
    """Validate that a collection name is a lowercase slug up to 63 characters."""
    if not isinstance(name, str) or not COLLECTION_NAME_RE.match(name):
        raise ValueError(
            f"Invalid collection name {name!r}: must match {COLLECTION_NAME_RE.pattern}"
        )
    return name
