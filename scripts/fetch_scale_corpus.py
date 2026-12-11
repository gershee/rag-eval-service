"""Fetch the scale corpus: US eCFR Title 21 food-safety parts (public domain).

Reproducible, point-in-time ingest source for scale benchmarks. Each CFR part is downloaded
from the eCFR versioner API as XML for a fixed date (default 2025-12-01), converted
deterministically to simple HTML (one <h2> per subpart, one <h3> per section, one <p> per
paragraph) so the existing `app.extract` + `app.chunking` pipeline applies unchanged, and
recorded in `corpus_scale/MANIFEST.json` with SHA-256 of both the source XML and the HTML.

License: text of the Code of Federal Regulations is a work of the US federal government and
is not subject to copyright in the US (17 U.S.C. 105). eCFR is an editorial compilation
maintained by the Office of the Federal Register / GPO; it is not an official legal edition.

Usage:
    python scripts/fetch_scale_corpus.py                 # default parts and date
    python scripts/fetch_scale_corpus.py --parts 117 101 --date 2025-12-01
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from xml.etree import ElementTree as ET

import httpx

API = "https://www.ecfr.gov/api/versioner/v1/full/{date}/title-21.xml?part={part}"
VIEW = "https://www.ecfr.gov/on/{date}/title-21/part-{part}"
USER_AGENT = "rag-eval-service-scale-corpus/1.0 (+https://github.com/gershee)"
LICENSE_NOTE = (
    "US federal government work (Code of Federal Regulations, Title 21); not subject to "
    "copyright in the US under 17 U.S.C. 105. Retrieved from the eCFR (an editorial "
    "compilation by the Office of the Federal Register/GPO, not an official legal edition)."
)

# FDA food-safety and food-labeling parts of 21 CFR (Chapter I, Subchapters A-B).
DEFAULT_PARTS: tuple[int, ...] = (
    1, 7, 101, 102, 104, 105, 106, 107, 108, 110, 111, 112, 113, 114, 115, 117, 118,
    120, 121, 123, 129, 130, 131, 133, 172,
)  # fmt: skip

PARA_TAGS = {"P", "FP", "NOTE", "EXTRACT", "CITA", "AUTH", "SOURCE", "EDNOTE"}


def _text(el: ET.Element) -> str:
    return " ".join("".join(el.itertext()).split())


def xml_to_html(xml_bytes: bytes) -> tuple[str, str]:
    """Convert one eCFR part XML document into (title, simple HTML)."""
    root = ET.fromstring(xml_bytes)
    head = root.find("HEAD")
    title = _text(head) if head is not None else f"21 CFR Part {root.get('N')}"
    out: list[str] = [
        "<!DOCTYPE html>",
        '<html><head><meta charset="utf-8">',
        f"<title>{html.escape(title)}</title></head><body><main>",
        f"<h1>{html.escape(title)}</h1>",
    ]

    def walk(el: ET.Element) -> None:
        for child in el:
            tag = child.tag
            if tag == "HEAD":
                continue
            if tag.startswith("DIV"):
                h = child.find("HEAD")
                if h is not None:
                    level = "h3" if child.get("TYPE") == "SECTION" else "h2"
                    out.append(f"<{level}>{html.escape(_text(h))}</{level}>")
                walk(child)
            elif tag in PARA_TAGS:
                txt = _text(child)
                if txt:
                    out.append(f"<p>{html.escape(txt)}</p>")
            elif tag in {"GPOTABLE", "TABLE"}:
                for row in child.iter():
                    if row.tag in {"ROW", "TR"}:
                        cells = [_text(c) for c in row if _text(c)]
                        if cells:
                            out.append(f"<p>{html.escape(' | '.join(cells))}</p>")
            else:
                walk(child)

    walk(root)
    out.append("</main></body></html>")
    return title, "\n".join(out) + "\n"


def fetch_part(
    client: httpx.Client, part: int, date: str, cache_dir: Path, retries: int = 6
) -> bytes | None:
    """Download one part's XML, caching it so re-runs are idempotent and offline-friendly."""
    cached = cache_dir / f"title-21-part-{part}-{date}.xml"
    if cached.exists():
        return cached.read_bytes()
    url = API.format(date=date, part=part)
    for attempt in range(1, retries + 1):
        resp = client.get(url)
        if resp.status_code == 200:
            cached.write_bytes(resp.content)
            return resp.content
        if resp.status_code == 404:
            return None  # reserved/removed part on that date
        time.sleep(10 * attempt)  # eCFR returns 503 under bursty load; back off
    resp.raise_for_status()
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("corpus_scale"))
    parser.add_argument("--date", default="2025-12-01", help="eCFR point-in-time date")
    parser.add_argument("--parts", type=int, nargs="*", default=list(DEFAULT_PARTS))
    parser.add_argument("--sleep", type=float, default=1.0, help="politeness delay (s)")
    args = parser.parse_args()

    raw_dir = args.out / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out / ".xml_cache"  # gitignored
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"}
    with httpx.Client(headers=headers, timeout=120, follow_redirects=True) as client:
        for part in args.parts:
            xml_bytes = fetch_part(client, part, args.date, cache_dir)
            if not xml_bytes:
                print(f"part {part}: not available on {args.date}, skipped")
                continue
            title, page = xml_to_html(xml_bytes)
            filename = f"21cfr-part-{part}.html"
            data = page.encode("utf-8")
            (raw_dir / filename).write_bytes(data)
            manifest.append(
                {
                    "doc_id": f"21cfr-part-{part}",
                    "title": f"21 CFR {title}",
                    "url": VIEW.format(date=args.date, part=part),
                    "format": "html",
                    "filename": filename,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "source_xml_sha256": hashlib.sha256(xml_bytes).hexdigest(),
                    "bytes": len(data),
                    "fetched_at": datetime.now(UTC).isoformat(),
                    "ecfr_date": args.date,
                    "license_note": LICENSE_NOTE,
                }
            )
            print(f"part {part}: {len(xml_bytes):,} B xml -> {len(data):,} B html  {title[:60]}")
            time.sleep(args.sleep)

    (args.out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    total = sum(m["bytes"] for m in manifest)
    print(f"wrote {len(manifest)} docs, {total / 1e6:.2f} MB to {args.out}")


if __name__ == "__main__":
    main()
