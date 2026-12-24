#!/usr/bin/env python3
"""Evaluate retrieval strategies and modes against the running API server.

Calls GET /search for every question in evals/qa.jsonl across all 6 combinations of
strategy in {fixed, structure} and mode in {vector, bm25, hybrid}, computes
Recall@5, Recall@10, MRR@10, nDCG@10, and mean query latency, and writes
results/eval_results.json and results/eval_results.md.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.metrics import is_chunk_relevant, mrr_at_k, ndcg_at_k, recall_at_k
from evals.grounded_metrics import wilson_ci

STRATEGIES: tuple[str, ...] = ("fixed", "structure")
MODES: tuple[str, ...] = ("vector", "bm25", "hybrid")


def load_qa(qa_path: Path, allowed_doc_ids: set[str] | None = None) -> list[dict]:
    records: list[dict] = []
    with qa_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if allowed_doc_ids is not None and item["doc_id"] not in allowed_doc_ids:
                continue
            records.append(item)
    return records


def fetch_health(api_url: str, timeout: float = 10.0) -> dict:
    url = f"{api_url.rstrip('/')}/health"
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def query_search_api(
    api_url: str,
    *,
    query: str,
    strategy: str,
    mode: str,
    k: int = 10,
    collection: str = "demo",
    timeout: float = 30.0,
) -> tuple[list[dict], float]:
    params = urllib.parse.urlencode(
        {"q": query, "k": k, "mode": mode, "strategy": strategy, "collection": collection}
    )
    url = f"{api_url.rstrip('/')}/search?{params}"
    t0 = time.perf_counter()
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    client_ms = (time.perf_counter() - t0) * 1000.0
    server_ms = float(payload.get("latency_ms", client_ms))
    return list(payload.get("results", [])), server_ms


def evaluate_condition(
    api_url: str,
    qa_records: list[dict],
    *,
    strategy: str,
    mode: str,
    k: int = 10,
    collection: str = "demo",
    per_question_out: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    recall5_scores: list[float] = []
    recall10_scores: list[float] = []
    mrr10_scores: list[float] = []
    ndcg10_scores: list[float] = []
    latencies_ms: list[float] = []

    for qa in qa_records:
        hits, latency_ms = query_search_api(
            api_url,
            query=qa["question"],
            strategy=strategy,
            mode=mode,
            k=k,
            collection=collection,
        )
        latencies_ms.append(latency_ms)

        # Binary relevance with deduplication per gold span: once the first matching
        # chunk appears, subsequent overlapping chunks from the same window do not
        # artificially inflate nDCG or Recall above 1.0.
        relevances: list[int] = []
        found_gold = False
        first_rank: int | None = None
        for rank, hit in enumerate(hits, start=1):
            matched = is_chunk_relevant(
                chunk_doc_id=hit["doc_id"],
                chunk_char_start=int(hit["char_start"]),
                chunk_char_end=int(hit["char_end"]),
                chunk_text=hit["text"],
                gold_doc_id=qa["doc_id"],
                gold_char_start=int(qa["char_start"]),
                gold_char_end=int(qa["char_end"]),
                gold_evidence=qa["evidence_text"],
            )
            if matched and not found_gold:
                relevances.append(1)
                found_gold = True
                first_rank = rank
            else:
                relevances.append(0)

        if per_question_out is not None:
            per_question_out.append(
                {
                    "qid": qa["qid"],
                    "strategy": strategy,
                    "mode": mode,
                    "first_relevant_rank": first_rank,
                    "latency_ms": round(latency_ms, 3),
                }
            )

        recall5_scores.append(recall_at_k(relevances, total_relevant=1, k=5))
        recall10_scores.append(recall_at_k(relevances, total_relevant=1, k=10))
        mrr10_scores.append(mrr_at_k(relevances, k=10))
        ndcg10_scores.append(ndcg_at_k(relevances, total_relevant=1, k=10))

    n = len(qa_records)
    hits5 = sum(1 for s in recall5_scores if s > 0)
    hits10 = sum(1 for s in recall10_scores if s > 0)

    return {
        "strategy": strategy,
        "mode": mode,
        "num_queries": n,
        "recall_at_5": round(statistics.mean(recall5_scores), 4),
        "recall_at_5_ci95": list(wilson_ci(hits5, n)),
        "recall_at_10": round(statistics.mean(recall10_scores), 4),
        "recall_at_10_ci95": list(wilson_ci(hits10, n)),
        "mrr_at_10": round(statistics.mean(mrr10_scores), 4),
        "ndcg_at_10": round(statistics.mean(ndcg10_scores), 4),
        "mean_latency_ms": round(statistics.mean(latencies_ms), 2),
    }


def render_markdown_table(summary: dict) -> str:
    lines = [
        f"Evaluated against `{summary['api_url']}` via `GET /search` "
        f"({summary['num_queries']} queries, {summary['num_docs']} ingested docs, "
        f"run at {summary['timestamp_utc']}).",
        "",
        "| Strategy | Mode | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Mean Latency (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["results"]:
        lines.append(
            f"| {row['strategy']} | {row['mode']} | "
            f"{row['recall_at_5']:.4f} | {row['recall_at_10']:.4f} | "
            f"{row['mrr_at_10']:.4f} | {row['ndcg_at_10']:.4f} | "
            f"{row['mean_latency_ms']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run retrieval evaluation against live API.")
    parser.add_argument("--api-url", default=os.environ.get("API_URL", "http://localhost:8000"))
    parser.add_argument("--qa-path", type=Path, default=Path("evals/qa.jsonl"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("corpus"))
    parser.add_argument("--corpus-limit", type=int, default=None)
    parser.add_argument("--out-json", type=Path, default=Path("results/eval_results.json"))
    parser.add_argument("--out-md", type=Path, default=Path("results/eval_results.md"))
    parser.add_argument(
        "--out-per-question", type=Path, default=Path("results/eval_per_question.jsonl")
    )
    parser.add_argument("--min-recall10", type=float, default=None)
    parser.add_argument("--collection", default="demo")
    args = parser.parse_args()

    limit = args.corpus_limit
    if limit is None and os.environ.get("CORPUS_LIMIT"):
        limit = int(os.environ["CORPUS_LIMIT"])

    health = fetch_health(args.api_url)
    ingested_ids = set(health.get("ingested_doc_ids") or [])

    if limit is not None:
        manifest = json.loads((args.corpus_dir / "MANIFEST.json").read_text(encoding="utf-8"))
        allowed_ids = {entry["doc_id"] for entry in manifest[:limit]}
        if ingested_ids:
            allowed_ids &= ingested_ids
    else:
        allowed_ids = ingested_ids if ingested_ids else None

    qa_records = load_qa(args.qa_path, allowed_doc_ids=allowed_ids)
    if not qa_records:
        raise RuntimeError(
            f"No QA records match ingested documents ({allowed_ids}). Did you run ingest?"
        )

    rows = []
    per_question_rows: list[dict[str, object]] = []
    for strategy in STRATEGIES:
        for mode in MODES:
            res = evaluate_condition(
                args.api_url,
                qa_records,
                strategy=strategy,
                mode=mode,
                k=10,
                collection=args.collection,
                per_question_out=per_question_rows,
            )
            rows.append(res)
            print(
                f"[{strategy:9s} | {mode:6s}] "
                f"R@5={res['recall_at_5']:.4f} R@10={res['recall_at_10']:.4f} "
                f"MRR@10={res['mrr_at_10']:.4f} nDCG@10={res['ndcg_at_10']:.4f} "
                f"lat={res['mean_latency_ms']:.2f}ms"
            )

    summary = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "api_url": args.api_url,
        "evaluation_target": "GET /search (API)",
        "num_queries": len(qa_records),
        "num_docs": len(allowed_ids)
        if allowed_ids is not None
        else len({q["doc_id"] for q in qa_records}),
        "chunk_counts": health.get("chunk_counts", {}),
        "results": rows,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(render_markdown_table(summary), encoding="utf-8")
    args.out_per_question.parent.mkdir(parents=True, exist_ok=True)
    args.out_per_question.write_text(
        "".join(json.dumps(row) + "\n" for row in per_question_rows),
        encoding="utf-8",
    )
    print(f"Wrote {args.out_json}, {args.out_md}, and {args.out_per_question}")

    if args.min_recall10 is not None:
        hybrid_r10 = max(float(r["recall_at_10"]) for r in rows if r["mode"] == "hybrid")
        if hybrid_r10 < args.min_recall10:
            raise SystemExit(
                f"Eval threshold failed: best hybrid Recall@10 {hybrid_r10:.4f} "
                f"< {args.min_recall10:.4f}"
            )


if __name__ == "__main__":
    main()
