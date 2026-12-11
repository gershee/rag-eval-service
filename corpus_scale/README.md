# Scale corpus: 21 CFR food-safety parts (eCFR)

A second, larger public corpus used to test the service at about 5x the original chunk count.

- **Documents:** 25 parts of Title 21 of the Code of Federal Regulations (FDA food
  enforcement, labeling, CGMP, produce safety, low-acid canning, juice and seafood HACCP,
  standards of identity, direct food additives), as published on the eCFR for the point-in-time
  date **2025-12-01**.
- **Chunks (verified by ingest):** 2,318 `fixed` + 4,168 `structure` = 6,486.
- **Size:** 3.13 MB of generated HTML in `raw/`.
- **Manifest:** [MANIFEST.json](MANIFEST.json) records `doc_id`, `title`, point-in-time `url`,
  `sha256` of the generated HTML, `source_xml_sha256` of the downloaded XML, `ecfr_date`,
  `fetched_at` and `license_note`.

## Re-fetching

```bash
python scripts/fetch_scale_corpus.py                       # all default parts, 2025-12-01
python scripts/fetch_scale_corpus.py --parts 117 --date 2025-12-01
```

The script calls `https://www.ecfr.gov/api/versioner/v1/full/<date>/title-21.xml?part=<n>`
with a 1 s pause between parts and exponential back-off on HTTP 503, caches the XML in
`corpus_scale/.xml_cache/` (gitignored), and converts it deterministically to HTML.

## License

The text of the Code of Federal Regulations is a work of the United States government and is
not subject to copyright in the US (17 U.S.C. 105). The eCFR is an editorial compilation
maintained by the Office of the Federal Register and the Government Publishing Office; it is
authoritative but not an official legal edition of the CFR. This corpus is for retrieval
benchmarking, not legal advice.
