"""CLI ingestion pipeline: extract -> chunk -> embed -> upsert into Postgres + pgvector."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from app.chunking import chunk_text
from app.config import Settings, get_settings
from app.db import create_pool, ensure_schema
from app.embeddings import EmbeddingModel, build_embedder
from app.extract import extract_document_text
from app.safety import DEFAULT_COLLECTION, validate_collection_name

logger = logging.getLogger(__name__)


def load_manifest(corpus_dir: Path, limit: int | None = None) -> list[dict]:
    """Load corpus/MANIFEST.json, optionally slicing to the first `limit` documents."""
    manifest_path = corpus_dir / "MANIFEST.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}. Run scripts/fetch_corpus.py first.")
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    if limit is not None:
        return entries[:limit]
    return entries


def ingest_corpus(
    *,
    strategies: list[str],
    settings: Settings | None = None,
    corpus_dir: Path | None = None,
    limit: int | None = None,
    embedder: EmbeddingModel | None = None,
    collection: str = DEFAULT_COLLECTION,
) -> dict[str, int]:
    """Ingest documents from MANIFEST.json for each requested strategy idempotently."""
    cfg = settings or get_settings()
    col = validate_collection_name(collection)
    resolved_dir = corpus_dir or Path(cfg.corpus_dir)
    resolved_limit = limit if limit is not None else cfg.corpus_limit
    entries = load_manifest(resolved_dir, limit=resolved_limit)
    model = embedder or build_embedder(cfg.embedding_model, cfg.embedding_backend)

    counts: dict[str, int] = {s: 0 for s in strategies}
    ensure_schema(cfg.database_url)
    pool = create_pool(cfg.database_url, min_size=1, max_size=4)
    try:
        with pool.connection() as conn:
            for entry in entries:
                doc_id = str(entry["doc_id"])
                raw_path = resolved_dir / "raw" / str(entry["filename"])
                text = extract_document_text(raw_path, str(entry["format"]))
                if not text:
                    logger.warning("Skipping empty extracted document: %s", doc_id)
                    continue

                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO documents (
                            collection, doc_id, title, url, format, sha256, bytes,
                            fetched_at, license_note, raw_text_chars
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (collection, doc_id) DO UPDATE SET
                            title = EXCLUDED.title,
                            url = EXCLUDED.url,
                            format = EXCLUDED.format,
                            sha256 = EXCLUDED.sha256,
                            bytes = EXCLUDED.bytes,
                            fetched_at = EXCLUDED.fetched_at,
                            license_note = EXCLUDED.license_note,
                            raw_text_chars = EXCLUDED.raw_text_chars;
                        """,
                        (
                            col,
                            doc_id,
                            entry["title"],
                            entry["url"],
                            entry["format"],
                            entry["sha256"],
                            int(entry["bytes"]),
                            entry["fetched_at"],
                            entry["license_note"],
                            len(text),
                        ),
                    )
                conn.commit()

                for strategy in strategies:
                    chunks = chunk_text(text, strategy=strategy, settings=cfg)
                    if not chunks:
                        continue
                    vectors = model.embed_documents([c.text for c in chunks], batch_size=32)

                    with conn.cursor() as cur:
                        cur.execute(
                            "DELETE FROM chunks "
                            "WHERE collection = %s AND doc_id = %s AND strategy = %s;",
                            (col, doc_id, strategy),
                        )
                        rows = [
                            (
                                col,
                                doc_id,
                                strategy,
                                chunk.ordinal,
                                chunk.text,
                                chunk.char_start,
                                chunk.char_end,
                                vec,
                            )
                            for chunk, vec in zip(chunks, vectors, strict=True)
                        ]
                        cur.executemany(
                            """
                            INSERT INTO chunks (
                                collection, doc_id, strategy, ordinal,
                                text, char_start, char_end, embedding
                            )
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
                            """,
                            rows,
                        )
                    conn.commit()
                    counts[strategy] += len(chunks)
                    logger.info(
                        "Ingested %s/%s [%s]: %d chunks", col, doc_id, strategy, len(chunks)
                    )
    finally:
        pool.close()

    return counts


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Ingest corpus into Postgres + pgvector.")
    parser.add_argument(
        "--strategy",
        choices=["fixed", "structure", "all"],
        default="all",
        help="Chunking strategy to ingest (default: all).",
    )
    parser.add_argument("--corpus-dir", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Max docs to ingest.")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION, help="Target collection.")
    args = parser.parse_args()

    strategies = ["fixed", "structure"] if args.strategy == "all" else [args.strategy]
    counts = ingest_corpus(
        strategies=strategies,
        corpus_dir=args.corpus_dir,
        limit=args.limit,
        collection=args.collection,
    )
    logger.info("Ingestion complete: %s", counts)


if __name__ == "__main__":
    main()
