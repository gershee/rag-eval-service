"""Document text extraction and normalization for PDF and HTML sources."""

from __future__ import annotations

import re
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader


def normalize_text(text: str) -> str:
    """Normalize line endings, Unicode whitespace, and excessive blank lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    # Collapse horizontal whitespace while preserving newlines
    text = re.sub(r"[ \t]+", " ", text)
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_text(path: Path) -> str:
    """Extract normalized plain text from a PDF file using pypdf."""
    reader = PdfReader(str(path))
    pages: list[str] = []
    for page in reader.pages:
        raw_page = page.extract_text() or ""
        cleaned = normalize_text(raw_page)
        if cleaned:
            pages.append(cleaned)
    return normalize_text("\n\n".join(pages))


def extract_html_text(raw_html: str) -> str:
    """Extract structured plain text from HTML, stripping chrome and marking headings."""
    try:
        soup = BeautifulSoup(raw_html, "lxml")
    except Exception:
        soup = BeautifulSoup(raw_html, "html.parser")

    for tag in soup(
        ["script", "style", "noscript", "nav", "header", "footer", "aside", "form", "iframe", "svg"]
    ):
        tag.decompose()

    container = (
        soup.select_one("main")
        or soup.select_one("article")
        or soup.select_one("#main-content")
        or soup.select_one(".main-content")
        or soup.select_one(".about-description")
        or soup.body
        or soup
    )

    for heading in container.find_all(["h1", "h2", "h3", "h4"]):
        heading.insert_before("\n\n## ")
        heading.insert_after("\n\n")

    for block in container.find_all(["p", "div", "section", "blockquote", "table"]):
        block.insert_before("\n\n")
        block.insert_after("\n\n")

    for item in container.find_all(["li", "tr", "br"]):
        item.insert_before("\n")
        item.insert_after("\n")

    return normalize_text(container.get_text())


def extract_document_text(path: Path, fmt: str) -> str:
    """Extract normalized text from a raw corpus file based on its format."""
    fmt_lower = fmt.lower()
    if fmt_lower == "pdf":
        return extract_pdf_text(path)
    if fmt_lower in {"html", "htm"}:
        return extract_html_text(path.read_text(encoding="utf-8", errors="replace"))
    raise ValueError(f"Unsupported document format: {fmt}")
