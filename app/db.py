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
        collection TEXT NOT NULL DEFAULT 'demo',
        doc_id TEXT NOT NULL,
        title TEXT NOT NULL,
        url TEXT NOT NULL,
        format TEXT NOT NULL,
        sha256 TEXT NOT NULL,
        bytes INTEGER NOT NULL,
        fetched_at TEXT NOT NULL,
        license_note TEXT NOT NULL,
        raw_text_chars INTEGER NOT NULL DEFAULT 0,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        PRIMARY KEY (collection, doc_id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS chunks (
        id BIGSERIAL PRIMARY KEY,
        collection TEXT NOT NULL DEFAULT 'demo',
        doc_id TEXT NOT NULL,
        strategy TEXT NOT NULL CHECK (strategy IN ('fixed', 'structure')),
        ordinal INTEGER NOT NULL,
        text TEXT NOT NULL,
        char_start INTEGER NOT NULL,
        char_end INTEGER NOT NULL,
        embedding vector(384) NOT NULL,
        tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
        FOREIGN KEY (collection, doc_id)
            REFERENCES documents(collection, doc_id) ON DELETE CASCADE,
        UNIQUE (collection, doc_id, strategy, ordinal)
    );
    """,
    "ALTER TABLE documents ADD COLUMN IF NOT EXISTS collection TEXT NOT NULL DEFAULT 'demo';",
    "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS collection TEXT NOT NULL DEFAULT 'demo';",
    """
    DO $$
    DECLARE
        has_collection_pk BOOLEAN;
    BEGIN
        SELECT EXISTS (
            SELECT 1
            FROM pg_constraint c
            JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = ANY(c.conkey)
            WHERE c.conrelid = 'documents'::regclass
              AND c.contype = 'p'
              AND a.attname = 'collection'
        ) INTO has_collection_pk;

        IF NOT has_collection_pk THEN
            ALTER TABLE chunks DROP CONSTRAINT IF EXISTS chunks_doc_id_fkey;
            ALTER TABLE chunks DROP CONSTRAINT IF EXISTS chunks_doc_id_strategy_ordinal_key;
            ALTER TABLE documents DROP CONSTRAINT IF EXISTS documents_pkey;
            ALTER TABLE documents ADD PRIMARY KEY (collection, doc_id);
            ALTER TABLE chunks
                ADD CONSTRAINT chunks_collection_doc_id_fkey
                FOREIGN KEY (collection, doc_id)
                REFERENCES documents(collection, doc_id) ON DELETE CASCADE;
            ALTER TABLE chunks
                ADD CONSTRAINT chunks_collection_doc_id_strategy_ordinal_key
                UNIQUE (collection, doc_id, strategy, ordinal);
        END IF;
    END $$;
    """,
    "CREATE INDEX IF NOT EXISTS idx_documents_collection ON documents (collection, doc_id);",
    (
        "CREATE INDEX IF NOT EXISTS idx_chunks_collection_strategy_doc "
        "ON chunks (collection, strategy, doc_id, ordinal);"
    ),
    "CREATE INDEX IF NOT EXISTS idx_chunks_tsv_gin ON chunks USING GIN (tsv);",
    "DROP INDEX IF EXISTS idx_chunks_embedding_hnsw_fixed;",
    "DROP INDEX IF EXISTS idx_chunks_embedding_hnsw_structure;",
    # Partial HNSW indexes scoped to 'demo' prevent cross-collection post-filtering recall loss.
    """
    CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw_demo_fixed
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WHERE strategy = 'fixed' AND collection = 'demo';
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw_demo_structure
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WHERE strategy = 'structure' AND collection = 'demo';
    """,
    """
    CREATE TABLE IF NOT EXISTS audit_log (
        id BIGSERIAL PRIMARY KEY,
        request_id TEXT NOT NULL UNIQUE,
        tenant_id TEXT NOT NULL,
        key_id TEXT,
        action TEXT NOT NULL,
        method TEXT NOT NULL,
        path TEXT NOT NULL,
        collection TEXT,
        query_sha256 TEXT,
        query_preview TEXT,
        retrieved_doc_ids TEXT[] NOT NULL DEFAULT '{}',
        latency_ms DOUBLE PRECISION NOT NULL,
        status INTEGER NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        prev_hash TEXT NOT NULL,
        row_hash TEXT NOT NULL UNIQUE
    );
    """,
    (
        "CREATE INDEX IF NOT EXISTS idx_audit_log_tenant_created "
        "ON audit_log (tenant_id, created_at DESC);"
    ),
    "CREATE INDEX IF NOT EXISTS idx_audit_log_collection ON audit_log (collection);",
    """
    CREATE OR REPLACE FUNCTION audit_log_block_mutation()
    RETURNS trigger
    LANGUAGE plpgsql
    AS $$
    BEGIN
        RAISE EXCEPTION 'audit_log is append-only';
    END;
    $$;
    """,
    "DROP TRIGGER IF EXISTS trg_audit_log_no_update_delete ON audit_log;",
    """
    CREATE TRIGGER trg_audit_log_no_update_delete
    BEFORE UPDATE OR DELETE ON audit_log
    FOR EACH ROW EXECUTE FUNCTION audit_log_block_mutation();
    """,
    "DROP TRIGGER IF EXISTS trg_audit_log_no_truncate ON audit_log;",
    """
    CREATE TRIGGER trg_audit_log_no_truncate
    BEFORE TRUNCATE ON audit_log
    FOR EACH STATEMENT EXECUTE FUNCTION audit_log_block_mutation();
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
