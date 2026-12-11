"""Benchmark pgvector HNSW vs exact search at several corpus sizes (LOCAL database only).

For each size N (first N chunk embeddings by id from the `chunks` table, so the NYC DOHMH
corpus comes first and the eCFR scale corpus after it):

  1. copy the N embeddings into a scratch table `bench_vec_<N>`;
  2. time `CREATE INDEX ... USING hnsw (embedding vector_cosine_ops)` (pgvector defaults
     m=16, ef_construction=64) and record the index size;
  3. compute exact top-10 neighbours for every query with NumPy (embeddings are unit-norm, so
     cosine == dot product) and cross-check a sample against Postgres exact search
     (index scans disabled);
  4. for ef_search in {10, 40 (pgvector default), 80 (what the service uses), 200}, force the
     HNSW index (enable_seqscan=off; at small sizes the planner otherwise picks a seq scan,
     which is recorded as `planner_uses_hnsw`) and run every
     query `--repeats` times through the HNSW index, recording client-side wall latency
     (execute + fetch, psycopg over the Colima port-forward) and Recall@10 vs exact;
  5. time exact (sequential-scan) search in Postgres for the same queries.

Queries: the 66 evaluation questions from evals/qa.jsonl plus section headings sampled
(seed 13) from the eCFR scale corpus, embedded once with the same bge-small model
(fastembed/ONNX). Results: results/bench_pgvector.json and results/bench_pgvector.md.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # allow `python scripts/bench_pgvector.py` from repo root
EF_SEARCH = (10, 40, 80, 200)


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile (pct in 0-100)."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("empty")
    rank = max(1, int(np.ceil(pct / 100 * len(ordered))))
    return ordered[rank - 1]


def recall_at_k(approx: list[int], exact: list[int], k: int = 10) -> float:
    return len(set(approx[:k]) & set(exact[:k])) / k


def load_queries(n_headings: int, seed: int = 13) -> list[str]:
    qa = [
        json.loads(line)["question"]
        for line in (ROOT / "evals/qa.jsonl").read_text().splitlines()
        if line.strip()
    ]
    heads: list[str] = []
    for path in sorted((ROOT / "corpus_scale/raw").glob("*.html")):
        for m in re.finditer(r"<h3>(.*?)</h3>", path.read_text(encoding="utf-8")):
            text = re.sub(r"^&#?\w+;|^§", "", m.group(1)).strip()
            text = re.sub(r"^[\d.]+\s*", "", text.lstrip("§ ").strip()).rstrip(".")
            if len(text.split()) >= 3 and "[Reserved]" not in text:
                heads.append(text)
    rng = random.Random(seed)
    return qa + rng.sample(heads, min(n_headings, len(heads)))


def hardware() -> dict:
    def sh(cmd: list[str]) -> str:
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:  # noqa: BLE001
            return "n/a"

    info = {
        "host_cpu": sh(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "host_cores": f"{sh(['sysctl', '-n', 'hw.physicalcpu'])} physical / "
        f"{sh(['sysctl', '-n', 'hw.logicalcpu'])} logical",
        "host_ram_gib": round(int(sh(["sysctl", "-n", "hw.memsize"]) or 0) / 2**30, 2),
        "host_os": f"macOS {platform.mac_ver()[0]} ({platform.machine()})",
        "docker_vm": sh(["docker", "info", "--format", "{{.NCPU}} CPUs, {{.MemTotal}} bytes"]),
    }
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="pgvector HNSW vs exact benchmark")
    parser.add_argument("--sizes", type=int, nargs="+", required=True)
    parser.add_argument("--headings", type=int, default=134)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    url = os.environ.get("DATABASE_URL", "postgresql://rag:rag@127.0.0.1:5432/rag")
    if "@127.0.0.1:" not in url and "@localhost:" not in url:
        raise SystemExit(f"Refusing non-local DATABASE_URL: {url}")

    from fastembed import TextEmbedding

    from app.embeddings import BGE_QUERY_PREFIX

    queries = load_queries(args.headings)
    model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    list(model.embed(["warmup"]))
    embed_ms: list[float] = []
    qvecs = []
    for q in queries:
        t0 = time.perf_counter()
        qvecs.append(next(iter(model.embed([BGE_QUERY_PREFIX + q]))))
        embed_ms.append((time.perf_counter() - t0) * 1000)
    Q = np.asarray(qvecs, dtype=np.float32)

    # prepare_threshold=None: server-side prepared statements would cache a generic plan
    # (e.g. the seq-scan plan from the exact phase) and silently ignore later SET changes.
    conn = psycopg.connect(url, autocommit=True, prepare_threshold=None)
    register_vector(conn)
    with conn.cursor() as cur:
        cur.execute(
            "SELECT version(), (SELECT extversion FROM pg_extension WHERE extname='vector')"
        )
        pg_version, pgvector_version = cur.fetchone()
        cur.execute("SHOW maintenance_work_mem")
        mwm = cur.fetchone()[0]
        cur.execute("SELECT id, embedding FROM chunks ORDER BY id")
        rows = cur.fetchall()
    ids_all = np.array([r[0] for r in rows])
    X_all = np.asarray([r[1] for r in rows], dtype=np.float32)
    print(f"{len(rows)} chunk embeddings, {len(queries)} queries")

    results = []
    for size in args.sizes:
        n = len(rows) if size == 0 else min(size, len(rows))
        table = f"bench_vec_{n}"
        X, ids = X_all[:n], ids_all[:n]
        exact = [[int(ids[j]) for j in np.argsort(-(X @ q))[:10]] for q in Q]

        with conn.cursor() as cur:
            cur.execute(f"DROP TABLE IF EXISTS {table}")
            cur.execute(f"CREATE TABLE {table} (id bigint PRIMARY KEY, embedding vector(384))")
            with cur.copy(f"COPY {table} (id, embedding) FROM STDIN") as cp:
                for i in range(n):
                    cp.write_row((int(ids[i]), X[i]))
            cur.execute(f"VACUUM ANALYZE {table}")
            t0 = time.perf_counter()
            cur.execute(
                f"CREATE INDEX {table}_hnsw ON {table} USING hnsw (embedding vector_cosine_ops)"
            )
            build_s = time.perf_counter() - t0
            cur.execute(f"SELECT pg_relation_size('{table}_hnsw')")
            index_bytes = cur.fetchone()[0]
            cur.execute(
                f"EXPLAIN SELECT id FROM {table} ORDER BY embedding <=> %s LIMIT 10", (Q[0],)
            )
            plan = " ".join(r[0] for r in cur.fetchall())
            # Force the index for the HNSW runs (small tables otherwise get a seq scan).
            cur.execute("SET enable_seqscan = off")
            cur.execute(
                f"EXPLAIN SELECT id FROM {table} ORDER BY embedding <=> %s LIMIT 10", (Q[0],)
            )
            forced_plan = " ".join(r[0] for r in cur.fetchall())
            cur.execute("SET enable_seqscan = on")
        uses_index = "_hnsw" in plan
        if "_hnsw" not in forced_plan:
            raise SystemExit(f"HNSW index not used even with enable_seqscan=off: {forced_plan}")
        sql = f"SELECT id FROM {table} ORDER BY embedding <=> %s LIMIT 10"

        # Exact search in Postgres (seq scan) and agreement with NumPy ground truth.
        exact_ms, agree = [], []
        with conn.cursor() as cur:
            cur.execute("SET enable_indexscan = off")
            for qi, q in enumerate(Q):
                t0 = time.perf_counter()
                cur.execute(sql, (q,))
                got = [r[0] for r in cur.fetchall()]
                exact_ms.append((time.perf_counter() - t0) * 1000)
                agree.append(recall_at_k(got, exact[qi]))
            cur.execute("SET enable_indexscan = on")

        per_ef = []
        for ef in EF_SEARCH:
            lat, rec = [], []
            with conn.cursor() as cur:
                cur.execute("SET enable_seqscan = off")
                cur.execute(f"SET hnsw.ef_search = {ef}")
                for q in Q[:20]:  # warmup
                    cur.execute(sql, (q,))
                    cur.fetchall()
                for _ in range(args.repeats):
                    for qi, q in enumerate(Q):
                        t0 = time.perf_counter()
                        cur.execute(sql, (q,))
                        got = [r[0] for r in cur.fetchall()]
                        lat.append((time.perf_counter() - t0) * 1000)
                        rec.append(recall_at_k(got, exact[qi]))
            per_ef.append(
                {
                    "ef_search": ef,
                    "recall_at_10": round(statistics.fmean(rec), 4),
                    "min_query_recall": round(min(rec), 2),
                    "n_samples": len(lat),
                    "p50_ms": round(percentile(lat, 50), 2),
                    "p95_ms": round(percentile(lat, 95), 2),
                    "p99_ms": round(percentile(lat, 99), 2),
                }
            )
        row = {
            "n_vectors": n,
            "hnsw_build_s": round(build_s, 3),
            "hnsw_index_mb": round(index_bytes / 1e6, 2),
            "planner_uses_hnsw": uses_index,
            "pg_exact_vs_numpy_recall": round(statistics.fmean(agree), 4),
            "exact_p50_ms": round(percentile(exact_ms, 50), 2),
            "exact_p95_ms": round(percentile(exact_ms, 95), 2),
            "exact_p99_ms": round(percentile(exact_ms, 99), 2),
            "hnsw": per_ef,
        }
        results.append(row)
        print(json.dumps(row))
        with conn.cursor() as cur:
            cur.execute(f"DROP TABLE IF EXISTS {table}")

    meta = {
        "run_at": datetime.now(UTC).isoformat(),
        "postgres": pg_version.split(",")[0],
        "pgvector": pgvector_version,
        "maintenance_work_mem": mwm,
        "hnsw_params": "m=16, ef_construction=64 (pgvector defaults)",
        "n_queries": len(queries),
        "n_qa_queries": 66,
        "repeats": args.repeats,
        "query_embed_ms_p50": round(percentile(embed_ms, 50), 2),
        "query_embed_ms_p95": round(percentile(embed_ms, 95), 2),
        "embedding": "BAAI/bge-small-en-v1.5 via fastembed (qdrant ONNX export), 384-d",
        "hardware": hardware(),
    }
    args.out.mkdir(exist_ok=True)
    (args.out / "bench_pgvector.json").write_text(
        json.dumps({"meta": meta, "results": results}, indent=2) + "\n"
    )
    (args.out / "bench_pgvector.md").write_text(render_md(meta, results))
    print(render_md(meta, results))


def render_md(meta: dict, results: list[dict]) -> str:
    hw = meta["hardware"]
    lines = [
        f"pgvector benchmark, run at {meta['run_at']} ({meta['postgres']}, pgvector "
        f"{meta['pgvector']}, HNSW {meta['hnsw_params']}, maintenance_work_mem "
        f"{meta['maintenance_work_mem']}).",
        "",
        f"Hardware: {hw['host_cpu']} ({hw['host_cores']}), {hw['host_ram_gib']} GiB RAM, "
        f"{hw['host_os']}; Postgres in Docker (Colima VM: {hw['docker_vm']}). Latency is "
        "client wall time (execute + fetch over the VM port-forward), excludes query "
        f"embedding. {meta['n_queries']} queries x {meta['repeats']} repeats per cell.",
        "",
        "| Vectors | HNSW build (s) | Index (MB) | Planner uses HNSW by default | ef_search | "
        "Recall@10 vs exact | p50 (ms) | p95 (ms) | p99 (ms) | Exact p50 / p95 / p99 (ms) |",
        "| ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        for h in r["hnsw"]:
            lines.append(
                f"| {r['n_vectors']:,} | {r['hnsw_build_s']} | {r['hnsw_index_mb']} | "
                f"{'yes' if r['planner_uses_hnsw'] else 'no (seq scan)'} | "
                f"{h['ef_search']} | {h['recall_at_10']:.4f} | {h['p50_ms']} | {h['p95_ms']} | "
                f"{h['p99_ms']} | {r['exact_p50_ms']} / {r['exact_p95_ms']} / "
                f"{r['exact_p99_ms']} |"
            )
    lines += [
        "",
        f"Query embedding on the host (fastembed ONNX, 1 query at a time): p50 "
        f"{meta['query_embed_ms_p50']} ms, p95 {meta['query_embed_ms_p95']} ms.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
