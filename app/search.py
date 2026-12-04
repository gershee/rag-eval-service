"""Retrieval queries (pgvector cosine, PostgreSQL ts_rank_cd full-text, and Python RRF hybrid)."""

from __future__ import annotations

from typing import Literal

from psycopg import Connection, sql

from app.fusion import fuse_search_hits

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
    chunk_id, doc_id, strategy, ordinal, text, char_start, char_end, title, url, fmt = row[:10]
    return {
        "chunk_id": int(chunk_id),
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
) -> list[dict]:
    """Retrieve top-k chunks by cosine similarity using the strategy's partial HNSW index."""
    strat = _validate_strategy(strategy)
    strategy_lit = sql.Literal(strat)
    query = sql.SQL(
        """
        SELECT
            c.id,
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
        JOIN documents d ON d.doc_id = c.doc_id
        WHERE c.strategy = {strategy}
        ORDER BY c.embedding <=> %s::vector ASC
        LIMIT %s
        """
    ).format(strategy=strategy_lit)

    with conn.cursor() as cur:
        cur.execute("SET LOCAL hnsw.ef_search = 80;")
        cur.execute(query, (query_embedding, query_embedding, k))
        rows = cur.fetchall()

    return [_row_to_hit(row, score=row[10], vector_score=row[10]) for row in rows]


def search_bm25(
    conn: Connection,
    query_text: str,
    strategy: str,
    k: int = 10,
) -> list[dict]:
    """Retrieve top-k chunks via PostgreSQL English tsvector + ts_rank_cd.

    Converts plainto_tsquery's '&' conjunction into '|' disjunction so multi-word
    natural-language or paraphrased queries still match partial keyword overlap.
    """
    strat = _validate_strategy(strategy)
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
        JOIN documents d ON d.doc_id = c.doc_id
        CROSS JOIN q
        WHERE c.strategy = %s
          AND q.tsq IS NOT NULL
          AND c.tsv @@ q.tsq
        ORDER BY fts_score DESC, c.id ASC
        LIMIT %s
    """
    with conn.cursor() as cur:
        cur.execute(query, (query_text, query_text, strat, k))
        rows = cur.fetchall()

    return [_row_to_hit(row, score=row[10], bm25_score=row[10]) for row in rows]


def search_hybrid(
    conn: Connection,
    query_text: str,
    query_embedding: list[float],
    strategy: str,
    k: int = 10,
    rrf_k: int = 60,
    candidate_pool: int = 50,
) -> list[dict]:
    """Run vector + full-text retrieval and fuse them in Python with RRF (k=60)."""
    pool_k = max(k * 5, candidate_pool)
    vector_hits = search_vector(conn, query_embedding, strategy, k=pool_k)
    bm25_hits = search_bm25(conn, query_text, strategy, k=pool_k)
    return fuse_search_hits(vector_hits, bm25_hits, rrf_k=rrf_k, top_k=k)
