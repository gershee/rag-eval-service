# NYC DOHMH Restaurant Regulation Corpus

## Overview

This directory holds a real public corpus of New York City Department of Health and Mental Hygiene (DOHMH) restaurant and food-service regulatory documents fetched from `nyc.gov`.

- **Documents:** 33 total (23 PDFs, 10 HTML pages)
- **Raw size:** 21.24 MB in `corpus/raw/` (under the 60 MB repository target)
- **Chunk counts (verified via `app.extract` + `app.chunking`):**
  - `fixed` (256 tokens, 48 overlap): **663 chunks**
  - `structure` (heading/paragraph-aware, 250–1,400 chars): **865 chunks**
- **Manifest:** [MANIFEST.json](MANIFEST.json) records `doc_id`, `title`, `url`, `format`, `filename`, `sha256`, `bytes`, `fetched_at`, and `license_note` for every document.

## Re-fetching

Downloading is idempotent via [scripts/fetch_corpus.py](../scripts/fetch_corpus.py):

```bash
python scripts/fetch_corpus.py
```

By default, it reads URLs from `corpus/MANIFEST.json` and skips any file in `corpus/raw/` whose SHA-256 matches. Pass `--force` to re-download or `--init` to reset from the built-in seed catalog.

## Licensing & Terms (Honest Assessment)

- **Source:** All 33 documents are official public publications of the New York City Department of Health and Mental Hygiene (DOHMH) hosted on `https://www.nyc.gov/`.
- **NYC Open Data vs. nyc.gov Guidance Pages:**
  - Under NYC's Open Data Law (NYC Administrative Code § 23-502(d)), public datasets published on NYC Open Data are open by default without license fees or registration requirements, though NYC retains trademark/logo rights and disclaims warranties.
  - However, the documents in this corpus are regulatory texts, manuals, FAQs, and HTML guidance pages downloaded directly from `nyc.gov` (`assets/doh/downloads/pdf/...` and `site/doh/...`), rather than tabular datasets from `data.cityofnewyork.us`.
  - **No explicit open-source or Creative Commons license (such as CC0 or CC-BY) is stated** on these `nyc.gov` PDFs or web pages; general `nyc.gov` Terms of Use restrict misrepresentation of City affiliation, trademark misuse, and abusive scraping.
- **Usage in this repository:** Raw files are preserved unmodified with full source URLs, fetch timestamps, and SHA-256 checksums strictly as public regulatory reference material for an educational/portfolio RAG retrieval-evaluation benchmark. If you redistribute or deploy commercially, verify current permissions under `nyc.gov` Terms of Use.
