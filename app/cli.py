"""Unified CLI (`rag`) for ingesting any document or URL into a collection."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from app.config import Settings, get_settings
from app.db import create_pool, ensure_schema
from app.embeddings import build_embedder
from app.safety import (
    SafetyError,
    UnsupportedFileTypeError,
    fetch_url_safely,
    require_local_database_url,
    validate_collection_name,
)
from app.uploads import UploadedItem, ingest_single_document

logger = logging.getLogger(__name__)


def _collect_items(targets: list[str], settings: Settings) -> list[tuple[UploadedItem, bool]]:
    items: list[tuple[UploadedItem, bool]] = []
    for target in targets:
        if target.startswith(("http://", "https://")):
            data, final_url, ctype = fetch_url_safely(
                target,
                timeout_seconds=settings.url_fetch_timeout_seconds,
                max_bytes=settings.max_upload_bytes,
            )
            items.append(
                (
                    UploadedItem(
                        filename=None,
                        content_type=ctype,
                        data=data,
                        source_url=final_url,
                    ),
                    False,
                )
            )
            continue

        path = Path(target)
        if not path.exists():
            raise FileNotFoundError(f"Path not found: {target}")
        if path.is_file():
            size = path.stat().st_size
            if size > settings.max_upload_bytes:
                raise SafetyError(
                    f"File {path} ({size} bytes) exceeds max_upload_bytes "
                    f"({settings.max_upload_bytes} bytes)."
                )
            items.append(
                (
                    UploadedItem(
                        filename=path.name,
                        content_type="",
                        data=path.read_bytes(),
                    ),
                    False,
                )
            )
        elif path.is_dir():
            for child in sorted(p for p in path.rglob("*") if p.is_file()):
                if any(part.startswith(".") for part in child.relative_to(path).parts):
                    continue
                if len(items) >= settings.max_collection_files:
                    raise SafetyError(
                        f"Directory exceeds max_collection_files ({settings.max_collection_files})."
                    )
                size = child.stat().st_size
                if size > settings.max_upload_bytes:
                    logger.warning("Skipping oversized file %s (%d bytes)", child, size)
                    continue
                items.append(
                    (
                        UploadedItem(
                            filename=child.name,
                            content_type="",
                            data=child.read_bytes(),
                        ),
                        True,
                    )
                )
        else:
            raise ValueError(f"Unsupported path type: {target}")

    if len(items) > settings.max_collection_files:
        raise SafetyError(
            f"Target count ({len(items)}) exceeds max_collection_files "
            f"({settings.max_collection_files})."
        )
    return items


def run_ingest(
    targets: list[str],
    *,
    collection: str,
    strategies: list[str],
    title: str | None = None,
    settings: Settings | None = None,
    embedder=None,
) -> list[dict[str, object]]:
    """Ingest local files, directories, or HTTP(S) URLs into a local DB collection."""
    cfg = settings or get_settings()
    col = validate_collection_name(collection)
    require_local_database_url(cfg.database_url)

    items = _collect_items(targets, cfg)
    if not items:
        raise ValueError("No files or URLs found to ingest.")

    model = embedder or build_embedder(cfg.embedding_model, cfg.embedding_backend)
    ensure_schema(cfg.database_url)
    pool = create_pool(cfg.database_url, min_size=1, max_size=4)
    results: list[dict[str, object]] = []
    try:
        with pool.connection() as conn:
            for item, skip_unsupported in items:
                try:
                    summary = ingest_single_document(
                        conn,
                        collection=col,
                        data=item.data,
                        embedder=model,
                        settings=cfg,
                        filename=item.filename,
                        content_type=item.content_type,
                        source_url=item.source_url,
                        explicit_title=title if len(items) == 1 else None,
                        strategies=strategies,
                    )
                except UnsupportedFileTypeError as exc:
                    if skip_unsupported:
                        logger.warning("Skipping unsupported file %s: %s", item.filename, exc)
                        continue
                    raise
                results.append(summary)
    finally:
        pool.close()
    return results


def run_list_collections(*, settings: Settings | None = None) -> list[dict[str, object]]:
    """List collections and document/chunk counts in the local database."""
    cfg = settings or get_settings()
    require_local_database_url(cfg.database_url)
    ensure_schema(cfg.database_url)
    pool = create_pool(cfg.database_url, min_size=1, max_size=2)
    try:
        with pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT collection, COUNT(*) FROM documents "
                "GROUP BY collection ORDER BY collection;"
            )
            doc_counts = {str(r[0]): int(r[1]) for r in cur.fetchall()}
            cur.execute(
                "SELECT collection, strategy, COUNT(*) FROM chunks GROUP BY collection, strategy;"
            )
            chunk_counts: dict[str, dict[str, int]] = {}
            for col_name, strat, cnt in cur.fetchall():
                chunk_counts.setdefault(str(col_name), {"fixed": 0, "structure": 0})[str(strat)] = (
                    int(cnt)
                )
    finally:
        pool.close()

    return [
        {
            "collection": col_name,
            "doc_count": doc_counts[col_name],
            "chunk_counts": chunk_counts.get(col_name, {"fixed": 0, "structure": 0}),
        }
        for col_name in sorted(doc_counts)
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag", description="RAG document ingestion CLI.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_p = subparsers.add_parser(
        "ingest",
        help="Ingest PDF, HTML/URL, Markdown, text, or DOCX into a collection.",
    )
    ingest_p.add_argument("targets", nargs="+", help="File paths, directories, or HTTP(S) URLs.")
    ingest_p.add_argument(
        "--collection",
        required=True,
        help="Target collection namespace (lowercase slug, e.g. 'my-docs').",
    )
    ingest_p.add_argument(
        "--strategy",
        choices=["fixed", "structure", "all"],
        default="all",
        help="Chunking strategy to index (default: all).",
    )
    ingest_p.add_argument("--title", default=None, help="Optional title override (single target).")

    subparsers.add_parser("collections", help="List collections in the local Postgres database.")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "ingest":
            strategies = ["fixed", "structure"] if args.strategy == "all" else [args.strategy]
            results = run_ingest(
                args.targets,
                collection=args.collection,
                strategies=strategies,
                title=args.title,
            )
            print(json.dumps({"collection": args.collection, "ingested": results}, indent=2))
            return 0
        if args.command == "collections":
            rows = run_list_collections()
            print(json.dumps({"collections": rows}, indent=2))
            return 0
    except (SafetyError, ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
