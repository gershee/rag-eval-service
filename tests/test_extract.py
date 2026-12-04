"""Unit tests for HTML and text extraction helpers."""

from __future__ import annotations

from app.extract import extract_html_text, normalize_text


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
