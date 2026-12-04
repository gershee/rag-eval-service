"""PostgreSQL + pgvector schema management and connection pool helpers."""

from __future__ import annotations

import psycopg
from pgvector.psycopg import register_vector
from psycopg import Connection
from psycopg_pool import ConnectionPool

_CHECK_CONNECTION = ConnectionPool.check_connection

SCHEMA_STATEMENTS: tuple[str, ...] = (
    "CREATE EXTENSION IF NOT EXISTS vector;",
    """
    CREATE TABLE IF NOT EXISTS documents (
        doc_id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        url TEXT NOT NULL,
        format TEXT NOT NULL,
        sha256 TEXT NOT NULL,
        bytes INTEGER NOT NULL,
        fetched_at TEXT NOT NULL,
        license_note TEXT NOT NULL,
        raw_text_chars INTEGER NOT NULL DEFAULT 0,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS chunks (
        id BIGSERIAL PRIMARY KEY,
        doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
        strategy TEXT NOT NULL CHECK (strategy IN ('fixed', 'structure')),
        ordinal INTEGER NOT NULL,
        text TEXT NOT NULL,
        char_start INTEGER NOT NULL,
        char_end INTEGER NOT NULL,
        embedding vector(384) NOT NULL,
        tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
        UNIQUE (doc_id, strategy, ordinal)
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_chunks_strategy_doc ON chunks (strategy, doc_id, ordinal);",
    "CREATE INDEX IF NOT EXISTS idx_chunks_tsv_gin ON chunks USING GIN (tsv);",
    # Partial HNSW indexes per strategy prevent post-filtering recall loss.
    """
    CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw_fixed
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WHERE strategy = 'fixed';
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw_structure
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WHERE strategy = 'structure';
    """,
)


def ensure_schema(database_url: str) -> None:
    """Open a plain connection and idempotently initialize extension, tables, and indexes."""
    with psycopg.connect(database_url) as conn:
        init_schema(conn)


def create_pool(database_url: str, min_size: int = 1, max_size: int = 8) -> ConnectionPool:
    """Create a psycopg connection pool with pgvector registered on every connection."""
    return ConnectionPool(
        conninfo=database_url,
        min_size=min_size,
        max_size=max_size,
        configure=register_vector,
        check=_CHECK_CONNECTION,  # discard connections dropped by DB autosuspend
        open=True,
    )


def init_schema(conn: Connection) -> None:
    """Idempotently create pgvector extension, tables, and indexes."""
    with conn.cursor() as cur:
        for stmt in SCHEMA_STATEMENTS:
            cur.execute(stmt)
    conn.commit()
