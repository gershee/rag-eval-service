#!/usr/bin/env python3
"""Idempotent downloader for public NYC DOHMH restaurant regulation documents.

Reads URLs from corpus/MANIFEST.json when present (or initializes it from the
verified NYC.gov DOHMH seed catalog with --init / first run), skips files that
already exist with matching sha256 (unless --force is set), and records file
metadata (url, title, format, sha256, bytes, fetched_at, license_note).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_CORPUS_DIR = Path("corpus")
MANIFEST_FILENAME = "MANIFEST.json"
RAW_DIRNAME = "raw"

LICENSE_NOTE_NYC_GOV = (
    "Public NYC DOHMH regulatory/guidance document hosted on nyc.gov; "
    "subject to NYC.gov Terms of Use (no explicit open-source license stated)."
)

# Verified working public NYC DOHMH URLs (PDF + HTML).
# First 5 entries are the core regulatory/grading/training subset used by CI (CORPUS_LIMIT=5).
SEED_DOCUMENTS: list[dict[str, str]] = [
    {
        "doc_id": "health-code-article81",
        "title": "NYC Health Code Article 81 - Food Preparation and Food Establishments",
        "url": "https://www.nyc.gov/assets/doh/downloads/pdf/about/healthcode/health-code-article81.pdf",
        "format": "pdf",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "article81-book",
        "title": "NYC Health Code Article 81 Reference Book",
        "url": "https://www.nyc.gov/assets/doh/downloads/pdf/rii/article81-book.pdf",
        "format": "pdf",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "fpc-manual",
        "title": "NYC DOHMH Food Protection Course Training Manual",
        "url": "https://www.nyc.gov/assets/doh/downloads/pdf/rii/fpc-manual.pdf",
        "format": "pdf",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "restaurant-grading-faq",
        "title": "Restaurant Grading in NYC - Frequently Asked Questions",
        "url": "https://www.nyc.gov/assets/doh/downloads/pdf/rii/restaurant-grading-faq.pdf",
        "format": "pdf",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "operating-a-restaurant",
        "title": "Operating a Restaurant - NYC DOHMH Food Operators Guide",
        "url": "https://www.nyc.gov/site/doh/business/food-operators/operating-a-restaurant.page",
        "format": "html",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "health-code-chapter23",
        "title": "NYC Rules Chapter 23 - Food Service Establishment Inspection Scoring",
        "url": "https://www.nyc.gov/assets/doh/downloads/pdf/about/healthcode/health-code-chapter23.pdf",
        "format": "pdf",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "article81-factsheet",
        "title": "Health Code Article 81 Summary Fact Sheet",
        "url": "https://www.nyc.gov/assets/doh/downloads/pdf/rii/article81-factsheet.pdf",
        "format": "pdf",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "inspection-cycle-and-letter-grading",
        "title": "Restaurant Inspection Cycle and Letter Grading",
        "url": "https://www.nyc.gov/assets/doh/downloads/pdf/rii/inspection-cycle-and-letter-grading.pdf",
        "format": "pdf",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "rii-grade-posting-faq",
        "title": "Restaurant Letter Grade Posting FAQ",
        "url": "https://www.nyc.gov/assets/doh/downloads/pdf/rii/rii-grade-posting-faq.pdf",
        "format": "pdf",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "common-violations",
        "title": "Common Restaurant Inspection Violations and How to Prevent Them",
        "url": "https://www.nyc.gov/assets/doh/downloads/pdf/rii/common-violations.pdf",
        "format": "pdf",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "haccp-plan-checklist",
        "title": "HACCP Plan Submission Checklist for Food Establishments",
        "url": "https://www.nyc.gov/assets/doh/downloads/pdf/rii/haccp-plan-checklist.pdf",
        "format": "pdf",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "thermo-calibration-guide",
        "title": "Thermometer Calibration Guide for Food Service Operators",
        "url": "https://www.nyc.gov/assets/doh/downloads/pdf/rii/thermo-calibration-guide.pdf",
        "format": "pdf",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "adulterated-foods",
        "title": "Preventing Adulterated and Unapproved Foods",
        "url": "https://www.nyc.gov/assets/doh/downloads/pdf/rii/adulterated-foods.pdf",
        "format": "pdf",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "keep-pests-out",
        "title": "Keep Pests Out of Food Establishments",
        "url": "https://www.nyc.gov/assets/doh/downloads/pdf/rii/keep-pests-out-of-food-establishments.pdf",
        "format": "pdf",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "rat-guidance-outdoor-dining",
        "title": "Preventing Rats at Outdoor Dining Setups",
        "url": "https://www.nyc.gov/assets/doh/downloads/pdf/rii/rat-guidance-outdoor-dining.pdf",
        "format": "pdf",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "dog-dining-factsheet",
        "title": "Dogs in Outdoor Dining Areas Fact Sheet",
        "url": "https://www.nyc.gov/assets/doh/downloads/pdf/rii/dog-dining-factsheet.pdf",
        "format": "pdf",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "pet-cafes",
        "title": "Companion Animals in Food Establishments (Pet Cafes) Guidance",
        "url": "https://www.nyc.gov/assets/doh/downloads/pdf/rii/pet-cafes.pdf",
        "format": "pdf",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "childrens-meal-faq",
        "title": "Healthy Kids Meals Beverage Default Law FAQ",
        "url": "https://www.nyc.gov/assets/doh/downloads/pdf/rii/childrens-meal-faq.pdf",
        "format": "pdf",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "added-sugars-warning-rule",
        "title": "Sweet Truth Act - Added Sugars Warning Rule",
        "url": "https://www.nyc.gov/assets/doh/downloads/pdf/cdp/added-sugars-warning-rule.pdf",
        "format": "pdf",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "cal-label-faq",
        "title": "Calorie Labeling Requirements for Chain Food Establishments FAQ",
        "url": "https://www.nyc.gov/assets/doh/downloads/pdf/permit/cal-label-faq.pdf",
        "format": "pdf",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "consultative-inspections",
        "title": "Consultative Inspections for Food Service Establishments",
        "url": "https://www.nyc.gov/assets/doh/downloads/pdf/permit/consultative-inspections.pdf",
        "format": "pdf",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "business-owner-bill-of-rights",
        "title": "NYC Business Owner's Bill of Rights During Inspections",
        "url": "https://www.nyc.gov/assets/doh/downloads/pdf/permit/business-owner-bill-of-rights.pdf",
        "format": "pdf",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "identify-a-health-inspector",
        "title": "How to Identify a NYC Health Inspector",
        "url": "https://www.nyc.gov/assets/doh/downloads/pdf/permit/identify-a-health-inspector.pdf",
        "format": "pdf",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "opening-a-restaurant",
        "title": "Opening a Restaurant - NYC DOHMH Permit Requirements",
        "url": "https://www.nyc.gov/site/doh/business/food-operators/opening-a-restaurant.page",
        "format": "html",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "the-inspection-process",
        "title": "The Restaurant Inspection Process - NYC DOHMH",
        "url": "https://www.nyc.gov/site/doh/business/food-operators/the-inspection-process.page",
        "format": "html",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "letter-grading-for-restaurants",
        "title": "Letter Grading for Restaurants - NYC DOHMH",
        "url": "https://www.nyc.gov/site/doh/business/food-operators/letter-grading-for-restaurants.page",
        "format": "html",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "food-operator-training",
        "title": "Food Protection Training and Certification - NYC DOHMH",
        "url": "https://www.nyc.gov/site/doh/business/food-operators/training.page",
        "format": "html",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "required-signs",
        "title": "Required Signs for NYC Food Service Establishments",
        "url": "https://www.nyc.gov/site/doh/business/food-operators/required-signs.page",
        "format": "html",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "smoking-legislation",
        "title": "Smoke-Free Air Act Compliance for Food Establishments",
        "url": "https://www.nyc.gov/site/doh/business/food-operators/smoking-legislation.page",
        "format": "html",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "temporary-food-service",
        "title": "Temporary Food Service Establishment Permits - NYC DOHMH",
        "url": "https://www.nyc.gov/site/doh/business/food-operators/temporary-food-service-establishments.page",
        "format": "html",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "mobile-and-temporary-vendors",
        "title": "Mobile and Temporary Food Vendors - NYC DOHMH",
        "url": "https://www.nyc.gov/site/doh/business/food-operators/mobile-and-temporary-food-vendors.page",
        "format": "html",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "ombuds-office",
        "title": "Food Service Establishment Ombuds Office - NYC DOHMH",
        "url": "https://www.nyc.gov/site/doh/business/food-operators/food-service-establishment-ombuds-office.page",
        "format": "html",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
    {
        "doc_id": "restaurant-grades-public",
        "title": "Restaurant Grades Public Information - NYC DOHMH",
        "url": "https://www.nyc.gov/site/doh/services/restaurant-grades.page",
        "format": "html",
        "license_note": LICENSE_NOTE_NYC_GOV,
    },
]

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/pdf,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download_url(url: str, retries: int = 3, timeout: int = 30) -> bytes:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=REQUEST_HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(0.6 * attempt)
    raise RuntimeError(
        f"Failed to download {url} after {retries} attempts: {last_err}"
    ) from last_err


def _raw_filename(doc_id: str, fmt: str) -> str:
    ext = "pdf" if fmt.lower() == "pdf" else "html"
    return f"{doc_id}.{ext}"


def fetch_corpus(
    corpus_dir: Path, init: bool = False, force: bool = False
) -> list[dict[str, object]]:
    raw_dir = corpus_dir / RAW_DIRNAME
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = corpus_dir / MANIFEST_FILENAME

    if manifest_path.exists() and not init:
        seed_entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        seed_entries = [dict(item) for item in SEED_DOCUMENTS]

    updated_entries: list[dict[str, object]] = []
    seen_hashes: dict[str, str] = {}

    for entry in seed_entries:
        doc_id = str(entry["doc_id"])
        fmt = str(entry["format"])
        url = str(entry["url"])
        filename = str(entry.get("filename") or _raw_filename(doc_id, fmt))
        file_path = raw_dir / filename
        expected_sha = entry.get("sha256")

        if file_path.exists() and not force:
            existing_bytes = file_path.read_bytes()
            actual_sha = sha256_bytes(existing_bytes)
            if not expected_sha or actual_sha == expected_sha:
                if actual_sha in seen_hashes:
                    print(f"[SKIP-DUP] {doc_id} matches {seen_hashes[actual_sha]}")
                    continue
                seen_hashes[actual_sha] = doc_id
                updated = {
                    "doc_id": doc_id,
                    "title": entry["title"],
                    "url": url,
                    "format": fmt,
                    "filename": filename,
                    "sha256": actual_sha,
                    "bytes": len(existing_bytes),
                    "fetched_at": entry.get("fetched_at") or datetime.now(UTC).isoformat(),
                    "license_note": entry.get("license_note") or LICENSE_NOTE_NYC_GOV,
                }
                updated_entries.append(updated)
                print(f"[CACHED]   {doc_id} ({len(existing_bytes)} bytes)")
                continue

        data = download_url(url)
        actual_sha = sha256_bytes(data)
        if actual_sha in seen_hashes:
            print(f"[SKIP-DUP] {doc_id} duplicates {seen_hashes[actual_sha]}")
            continue
        seen_hashes[actual_sha] = doc_id

        file_path.write_bytes(data)
        updated = {
            "doc_id": doc_id,
            "title": entry["title"],
            "url": url,
            "format": fmt,
            "filename": filename,
            "sha256": actual_sha,
            "bytes": len(data),
            "fetched_at": datetime.now(UTC).isoformat(),
            "license_note": entry.get("license_note") or LICENSE_NOTE_NYC_GOV,
        }
        updated_entries.append(updated)
        print(f"[FETCHED]  {doc_id} ({len(data)} bytes)")

    manifest_path.write_text(json.dumps(updated_entries, indent=2) + "\n", encoding="utf-8")
    total_bytes = sum(int(item["bytes"]) for item in updated_entries)
    print(
        f"Manifest written to {manifest_path} "
        f"({len(updated_entries)} docs, {total_bytes / (1024 * 1024):.2f} MB)"
    )
    return updated_entries


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch NYC DOHMH corpus into corpus/raw/.")
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--init", action="store_true", help="Reset seed list from built-in URLs.")
    parser.add_argument("--force", action="store_true", help="Re-download even if cached locally.")
    args = parser.parse_args()
    fetch_corpus(args.corpus_dir, init=args.init, force=args.force)


if __name__ == "__main__":
    main()
