"""Unit tests for PDF, HTML, Markdown, plain text, and DOCX extraction + sniffing."""

from __future__ import annotations

import io
import zipfile

import pytest

from app.extract import (
    ExtractionError,
    extract_document_bytes,
    extract_docx_bytes,
    extract_html_text,
    extract_html_title,
    extract_markdown_text,
    extract_markdown_title,
    extract_pdf_bytes,
    extract_plain_text,
    normalize_text,
)
from app.safety import UnsupportedFileTypeError, sniff_document_format


def make_minimal_pdf(text: str) -> bytes:
    """Build a valid single-page PDF containing `text` that pypdf can extract."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        (
            f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream\nendobj\n"
        ),
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets:
        buf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n" f"startxref\n{xref_pos}\n%%EOF\n"
    )
    buf.extend(trailer.encode("latin-1"))
    return bytes(buf)


def make_minimal_docx(heading: str, paragraph: str, table_cell: str = "") -> bytes:
    """Build a minimal valid .docx archive in memory."""
    ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    table_xml = (
        f"<w:tbl><w:tr><w:tc><w:p><w:r><w:t>{table_cell}</w:t></w:r></w:p></w:tc></w:tr></w:tbl>"
        if table_cell
        else ""
    )
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{ns}">'
        "<w:body>"
        '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr>'
        f"<w:r><w:t>{heading}</w:t></w:r></w:p>"
        f"<w:p><w:r><w:t>{paragraph}</w:t></w:r></w:p>"
        f"{table_xml}"
        "</w:body></w:document>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="xml" ContentType="application/xml"/>'
        "</Types>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("word/document.xml", doc_xml)
    return buf.getvalue()


def test_normalize_text() -> None:
    raw = "Line one\r\n\r\n\r\nLine\u00a0two\t\t  here\u200b  \n"
    assert normalize_text(raw) == "Line one\n\nLine two here"


def test_extract_html_strips_chrome_and_marks_headings() -> None:
    html = """
    <html>
      <head><title>Ignored</title><script>var x = 1;</script></head>
      <body>
        <nav>Menu Home Contact</nav>
        <main>
          <h1>Food Safety Rules</h1>
          <p>Keep cold food at 41 F or below.</p>
          <h2>Handwashing</h2>
          <ul><li>Use warm water and soap.</li></ul>
        </main>
        <footer>Copyright NYC</footer>
      </body>
    </html>
    """
    extracted = extract_html_text(html)
    assert "Menu Home Contact" not in extracted
    assert "Copyright NYC" not in extracted
    assert "var x = 1" not in extracted
    assert "## Food Safety Rules" in extracted
    assert "Keep cold food at 41 F or below." in extracted
    assert "## Handwashing" in extracted
    assert "Use warm water and soap." in extracted
    assert extract_html_title(html) == "Ignored"


def test_extract_pdf_markdown_plain_and_docx() -> None:
    pdf_bytes = make_minimal_pdf("Cold holding limit is 41 degrees Fahrenheit.")
    assert sniff_document_format(pdf_bytes, filename="guide.pdf") == "pdf"
    assert "41 degrees Fahrenheit" in extract_pdf_bytes(pdf_bytes)

    md_bytes = b"# Safety Guide\n\nSee [official rules](https://example.com) and ![logo](a.png).\n"
    assert sniff_document_format(md_bytes, filename="guide.md") == "md"
    assert extract_markdown_title(md_bytes.decode()) == "Safety Guide"
    md_text = extract_markdown_text(md_bytes.decode())
    assert "## Safety Guide" in md_text
    assert "official rules" in md_text
    assert "https://example.com" not in md_text

    txt_bytes = b"Plain text notes\r\nwith two lines."
    assert sniff_document_format(txt_bytes, filename="notes.txt") == "txt"
    assert extract_plain_text(txt_bytes.decode()) == "Plain text notes\nwith two lines."

    docx_bytes = make_minimal_docx("Overview", "Keep records for 90 days.", "Table Note")
    assert sniff_document_format(docx_bytes, filename="policy.docx") == "docx"
    docx_text = extract_docx_bytes(docx_bytes)
    assert "## Overview" in docx_text
    assert "Keep records for 90 days." in docx_text
    assert "Table Note" in docx_text

    assert "Overview" in extract_document_bytes(docx_bytes, "docx")


def test_extract_docx_rejects_doctype_and_bad_zip() -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("word/document.xml", "<!DOCTYPE foo><w:document/>")
    with pytest.raises(ExtractionError):
        extract_docx_bytes(buf.getvalue())

    with pytest.raises(ExtractionError):
        extract_docx_bytes(b"not a zip")


def test_content_sniffing_rejects_spoofed_and_disallowed_files() -> None:
    png_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
    with pytest.raises(UnsupportedFileTypeError):
        sniff_document_format(png_bytes, filename="notes.txt")

    with pytest.raises(UnsupportedFileTypeError):
        sniff_document_format(b"\x7fELF\x02\x01\x01\x00", filename="readme.md")

    plain_zip = io.BytesIO()
    with zipfile.ZipFile(plain_zip, "w") as zf:
        zf.writestr("hello.txt", "world")
    with pytest.raises(UnsupportedFileTypeError):
        sniff_document_format(plain_zip.getvalue(), filename="fake.docx")

    with pytest.raises(UnsupportedFileTypeError):
        sniff_document_format(b"Not really a PDF", filename="fake.pdf")

    with pytest.raises(UnsupportedFileTypeError):
        sniff_document_format(b"hello\x00world", filename="bad.txt")

    with pytest.raises(UnsupportedFileTypeError):
        sniff_document_format(b"<svg xmlns='http://www.w3.org/2000/svg'></svg>", filename="x.html")

    with pytest.raises(UnsupportedFileTypeError):
        sniff_document_format(b"print('hi')", filename="script.py")
