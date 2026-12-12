"""Retrieval queries (pgvector cosine, PostgreSQL ts_rank_cd full-text, and Python RRF hybrid)."""

from __future__ import annotations

from typing import Literal

from psycopg import Connection, sql

from app.fusion import fuse_search_hits
from app.safety import DEFAULT_COLLECTION, validate_collection_name

Strategy = Literal["fixed", "structure"]
SearchMode = Literal["vector", "bm25", "hybrid"]

_VALID_STRATEGIES = ("fixed", "structure")


def _validate_strategy(strategy: str) -> str:
    if strategy not in _VALID_STRATEGIES:
        raise ValueError(f"Unsupported strategy: {strategy!r}")
    return strategy


def _row_to_hit(
    row: tuple,
    *,
    score: float,
    vector_score: float | None = None,
    bm25_score: float | None = None,
) -> dict:
    (
        chunk_id,
        collection,
        doc_id,
        strategy,
        ordinal,
        text,
        char_start,
        char_end,
        title,
        url,
        fmt,
    ) = row[:11]
    return {
        "chunk_id": int(chunk_id),
        "collection": collection,
        "doc_id": doc_id,
        "strategy": strategy,
        "ordinal": int(ordinal),
        "text": text,
        "char_start": int(char_start),
        "char_end": int(char_end),
        "title": title,
        "url": url,
        "format": fmt,
        "score": float(score),
        "vector_score": float(vector_score) if vector_score is not None else None,
        "bm25_score": float(bm25_score) if bm25_score is not None else None,
    }


def search_vector(
    conn: Connection,
    query_embedding: list[float],
    strategy: str,
    k: int = 10,
    collection: str = DEFAULT_COLLECTION,
) -> list[dict]:
    """Retrieve top-k chunks by cosine similarity scoped to a collection."""
    strat = _validate_strategy(strategy)
    col = validate_collection_name(collection)
    strategy_lit = sql.Literal(strat)
    collection_lit = sql.Literal(col)
    query = sql.SQL(
        """
        SELECT
            c.id,
            c.collection,
            c.doc_id,
            c.strategy,
            c.ordinal,
            c.text,
            c.char_start,
            c.char_end,
            d.title,
            d.url,
            d.format,
            1.0 - (c.embedding <=> %s::vector) AS cosine_sim
        FROM chunks c
        JOIN documents d ON d.collection = c.collection AND d.doc_id = c.doc_id
        WHERE c.strategy = {strategy}
          AND c.collection = {collection}
        ORDER BY c.embedding <=> %s::vector ASC
        LIMIT %s
        """
    ).format(strategy=strategy_lit, collection=collection_lit)

    with conn.cursor() as cur:
        cur.execute("SET LOCAL hnsw.ef_search = 80;")
        cur.execute(query, (query_embedding, query_embedding, k))
        rows = cur.fetchall()

    return [_row_to_hit(row, score=row[11], vector_score=row[11]) for row in rows]


def search_bm25(
    conn: Connection,
    query_text: str,
    strategy: str,
    k: int = 10,
    collection: str = DEFAULT_COLLECTION,
) -> list[dict]:
    """Retrieve top-k chunks via PostgreSQL English tsvector + ts_rank_cd.

    Converts plainto_tsquery's '&' conjunction into '|' disjunction so multi-word
    natural-language or paraphrased queries still match partial keyword overlap.
    """
    strat = _validate_strategy(strategy)
    col = validate_collection_name(collection)
    if not query_text or not query_text.strip():
        return []

    query = """
        WITH q AS (
            SELECT
                CASE
                    WHEN plainto_tsquery('english', %s)::text = '' THEN NULL::tsquery
                    ELSE replace(plainto_tsquery('english', %s)::text, ' & ', ' | ')::tsquery
                END AS tsq
        )
        SELECT
            c.id,
            c.collection,
            c.doc_id,
            c.strategy,
            c.ordinal,
            c.text,
            c.char_start,
            c.char_end,
            d.title,
            d.url,
            d.format,
            ts_rank_cd(c.tsv, q.tsq, 1) AS fts_score
        FROM chunks c
        JOIN documents d ON d.collection = c.collection AND d.doc_id = c.doc_id
        CROSS JOIN q
        WHERE c.strategy = %s
          AND c.collection = %s
          AND q.tsq IS NOT NULL
          AND c.tsv @@ q.tsq
        ORDER BY fts_score DESC, c.id ASC
        LIMIT %s
    """
    with conn.cursor() as cur:
        cur.execute(query, (query_text, query_text, strat, col, k))
        rows = cur.fetchall()

    return [_row_to_hit(row, score=row[11], bm25_score=row[11]) for row in rows]


def search_hybrid(
    conn: Connection,
    query_text: str,
    query_embedding: list[float],
    strategy: str,
    k: int = 10,
    rrf_k: int = 60,
    candidate_pool: int = 50,
    collection: str = DEFAULT_COLLECTION,
) -> list[dict]:
    """Run vector + full-text retrieval and fuse them in Python with RRF (k=60)."""
    col = validate_collection_name(collection)
    pool_k = max(k * 5, candidate_pool)
    vector_hits = search_vector(conn, query_embedding, strategy, k=pool_k, collection=col)
    bm25_hits = search_bm25(conn, query_text, strategy, k=pool_k, collection=col)
    return fuse_search_hits(vector_hits, bm25_hits, rrf_k=rrf_k, top_k=k)
