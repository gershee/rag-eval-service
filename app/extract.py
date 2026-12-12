"""Document text extraction and normalization for PDF, HTML, Markdown, text, and DOCX."""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

_WORD_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_ATX_HEADING_RE = re.compile(r"^[ \t]{0,3}(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$", re.MULTILINE)
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_HR_RE = re.compile(r"^[ \t]{0,3}(?:[-*_][ \t]*){3,}$", re.MULTILINE)


class ExtractionError(ValueError):
    """Raised when a document cannot be parsed or yields unreadable content."""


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


def extract_pdf_bytes(data: bytes) -> str:
    """Extract normalized plain text from PDF bytes using pypdf."""
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        pages: list[str] = []
        for page in reader.pages:
            raw_page = page.extract_text() or ""
            cleaned = normalize_text(raw_page)
            if cleaned:
                pages.append(cleaned)
    except Exception as exc:
        raise ExtractionError(f"Failed to parse PDF: {exc}") from exc
    return normalize_text("\n\n".join(pages))


def extract_pdf_text(path: Path) -> str:
    """Extract normalized plain text from a PDF file using pypdf."""
    return extract_pdf_bytes(path.read_bytes())


def extract_html_text(raw_html: str) -> str:
    """Extract structured plain text from HTML, stripping chrome and marking headings."""
    from bs4 import BeautifulSoup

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


def extract_html_title(raw_html: str) -> str | None:
    """Return the HTML <title> text if present and non-empty."""
    from bs4 import BeautifulSoup

    try:
        soup = BeautifulSoup(raw_html, "lxml")
    except Exception:
        soup = BeautifulSoup(raw_html, "html.parser")

    if soup.title and soup.title.string:
        title = normalize_text(soup.title.string)
        if title:
            return title
    h1 = soup.find("h1")
    if h1:
        title = normalize_text(h1.get_text())
        if title:
            return title
    return None


def extract_markdown_text(raw_md: str) -> str:
    """Extract normalized text from Markdown, preserving headings for structure chunking."""
    text = raw_md.replace("\r\n", "\n").replace("\r", "\n")
    text = _ATX_HEADING_RE.sub(lambda m: f"\n\n## {m.group(2).strip()}\n\n", text)
    text = _MD_IMAGE_RE.sub(lambda m: m.group(1), text)
    text = _MD_LINK_RE.sub(lambda m: m.group(1), text)
    text = _MD_HR_RE.sub("\n", text)
    return normalize_text(text)


def extract_markdown_title(raw_md: str) -> str | None:
    """Return the first ATX heading in a Markdown document if present."""
    match = _ATX_HEADING_RE.search(raw_md.replace("\r\n", "\n"))
    if match:
        title = normalize_text(match.group(2))
        if title:
            return title
    return None


def extract_plain_text(raw_text: str) -> str:
    """Normalize plain text input."""
    return normalize_text(raw_text)


def extract_docx_bytes(data: bytes, max_decompressed_bytes: int = 50 * 1024 * 1024) -> str:
    """Extract normalized text from a .docx archive using stdlib zipfile + ElementTree."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise ExtractionError(f"Invalid DOCX zip archive: {exc}") from exc

    with zf:
        try:
            info = zf.getinfo("word/document.xml")
        except KeyError as exc:
            raise ExtractionError("Missing word/document.xml in DOCX archive") from exc

        if info.file_size > max_decompressed_bytes:
            raise ExtractionError(
                f"DOCX document.xml uncompressed size ({info.file_size} bytes) exceeds limit"
            )
        if info.compress_size > 0 and (info.file_size / info.compress_size) > 100:
            raise ExtractionError("DOCX compression ratio exceeds safety threshold")

        with zf.open(info) as fh:
            raw_xml = fh.read(max_decompressed_bytes + 1)
        if len(raw_xml) > max_decompressed_bytes:
            raise ExtractionError("DOCX document.xml exceeds decompressed byte limit")

    upper_head = raw_xml[:4096].upper()
    if b"<!DOCTYPE" in upper_head or b"<!ENTITY" in upper_head:
        raise ExtractionError("DOCX XML contains disallowed DOCTYPE/ENTITY declaration")

    try:
        root = ET.fromstring(raw_xml)
    except ET.ParseError as exc:
        raise ExtractionError(f"Failed to parse DOCX XML: {exc}") from exc

    paragraphs: list[str] = []
    p_tag = f"{{{_WORD_NS}}}p"
    ppr_tag = f"{{{_WORD_NS}}}pPr"
    pstyle_tag = f"{{{_WORD_NS}}}pStyle"
    val_attr = f"{{{_WORD_NS}}}val"
    t_tag = f"{{{_WORD_NS}}}t"
    tab_tag = f"{{{_WORD_NS}}}tab"
    br_tag = f"{{{_WORD_NS}}}br"
    cr_tag = f"{{{_WORD_NS}}}cr"

    for p_el in root.iter(p_tag):
        is_heading = False
        ppr = p_el.find(ppr_tag)
        if ppr is not None:
            pstyle = ppr.find(pstyle_tag)
            if pstyle is not None:
                style_val = (pstyle.attrib.get(val_attr) or pstyle.attrib.get("val") or "").lower()
                if style_val.startswith(("heading", "title")):
                    is_heading = True

        parts: list[str] = []
        for elem in p_el.iter():
            if elem.tag == t_tag and elem.text:
                parts.append(elem.text)
            elif elem.tag == tab_tag:
                parts.append(" ")
            elif elem.tag in (br_tag, cr_tag):
                parts.append("\n")

        text = normalize_text("".join(parts))
        if text:
            paragraphs.append(f"## {text}" if is_heading else text)

    return normalize_text("\n\n".join(paragraphs))


def extract_docx_text(path: Path) -> str:
    """Extract normalized plain text from a .docx file."""
    return extract_docx_bytes(path.read_bytes())


def extract_document_bytes(data: bytes, fmt: str) -> str:
    """Extract normalized text from raw document bytes based on its format."""
    fmt_lower = fmt.lower()
    if fmt_lower == "pdf":
        return extract_pdf_bytes(data)
    if fmt_lower in {"html", "htm"}:
        return extract_html_text(data.decode("utf-8", errors="replace"))
    if fmt_lower in {"md", "markdown"}:
        return extract_markdown_text(data.decode("utf-8", errors="replace"))
    if fmt_lower in {"txt", "text"}:
        return extract_plain_text(data.decode("utf-8", errors="replace"))
    if fmt_lower == "docx":
        return extract_docx_bytes(data)
    raise ValueError(f"Unsupported document format: {fmt}")


def extract_document_text(path: Path, fmt: str) -> str:
    """Extract normalized text from a raw corpus file based on its format."""
    return extract_document_bytes(path.read_bytes(), fmt)
