"""Offline end-to-end grounded-generation eval (retrieve -> generate -> score).

Three resumable stages, each writing JSONL under results/grounded/:

  retrieve  query a LOCAL Postgres with the service's own hybrid search (app.search) and save
            the top-k contexts per question (contexts.jsonl).
  generate  build the service's own prompt (app.generation.build_rag_prompt) and generate with
            either a local Ollama model (no paid API; temperature 0, fixed seed) or a
            deterministic `mock` generator used for tests and as a harness sanity check.
  score     evals.grounded_metrics: citation precision/recall, lexical faithfulness,
            refusal accuracy -> results/grounded_eval_<run>.json / .md

Usage:
  python -m evals.run_grounded_eval retrieve --k 5 --strategy structure
  python -m evals.run_grounded_eval generate --generator ollama --model qwen2.5:1.5b
  python -m evals.run_grounded_eval score --run ollama-qwen2.5-1.5b
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

from app.generation import build_rag_prompt
from evals.grounded_metrics import REFUSAL_TEXT, aggregate, content_tokens, score_item

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/grounded"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def stage_retrieve(k: int, strategy: str, mode: str) -> None:
    import psycopg
    from fastembed import TextEmbedding
    from pgvector.psycopg import register_vector

    from app.embeddings import BGE_QUERY_PREFIX
    from app.search import search_bm25, search_hybrid, search_vector

    url = os.environ.get("DATABASE_URL", "postgresql://rag:rag@127.0.0.1:5432/rag")
    if "@127.0.0.1:" not in url and "@localhost:" not in url:
        raise SystemExit(f"Refusing non-local DATABASE_URL: {url}")
    model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    rows = []
    with psycopg.connect(url) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(
                "SELECT count(*), count(DISTINCT doc_id) FROM chunks WHERE strategy=%s", (strategy,)
            )
            n_chunks, n_docs = cur.fetchone()
        for item in read_jsonl(ROOT / "evals/grounded_set.jsonl"):
            vec = next(iter(model.embed([BGE_QUERY_PREFIX + item["question"]]))).tolist()
            if mode == "hybrid":
                hits = search_hybrid(conn, item["question"], vec, strategy, k=k)
            elif mode == "vector":
                hits = search_vector(conn, vec, strategy, k=k)
            else:
                hits = search_bm25(conn, item["question"], strategy, k=k)
            conn.commit()
            keep = ("doc_id", "title", "char_start", "char_end", "text", "score")
            rows.append({**item, "contexts": [{f: h[f] for f in keep} for h in hits]})
    write_jsonl(OUT / "contexts.jsonl", rows)
    meta = {"k": k, "strategy": strategy, "mode": mode, "n_chunks": n_chunks, "n_docs": n_docs}
    (OUT / "contexts_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"retrieved {len(rows)} questions; index: {meta}")


def mock_generate(question: str, contexts: list[dict]) -> str:
    """Deterministic extractive baseline: copy the best-overlapping sentence and cite it.

    Refuses when no context sentence shares at least half of the question's content tokens.
    This is a harness check, NOT a model result.
    """
    q = set(content_tokens(question))
    best, best_i, best_cov = "", 0, 0.0
    for i, ctx in enumerate(contexts, start=1):
        for sent in re.split(r"(?<=[.!?])\s+|\n+", ctx["text"]):
            toks = set(content_tokens(sent))
            cov = len(q & toks) / len(q) if q else 0.0
            if cov > best_cov and len(toks) >= 4:
                best, best_i, best_cov = sent.strip(), i, cov
    if best_cov < 0.5:
        return REFUSAL_TEXT
    return f"{best} [{best_i}]"


def ollama_generate(messages: list[dict], model: str, base: str) -> str:
    resp = httpx.post(
        f"{base}/api/chat",
        json={
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0, "seed": 0, "num_ctx": 4096, "num_predict": 300},
        },
        timeout=600,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()


def select_subset(rows: list[dict], every: int) -> list[dict]:
    """Deterministic balanced subset: every Nth answerable and every Nth unanswerable row."""
    if every <= 1:
        return rows
    ans = [r for r in rows if r["answerable"]][::every]
    una = [r for r in rows if not r["answerable"]][::every]
    return ans + una


def stage_generate(generator: str, model: str, base: str, run: str, every: int = 1) -> None:
    rows = select_subset(read_jsonl(OUT / "contexts.jsonl"), every)
    out_path = OUT / f"answers_{run}.jsonl"
    done = {r["qid"]: r for r in read_jsonl(out_path)} if out_path.exists() else {}
    for idx, item in enumerate(rows, start=1):
        if item["qid"] in done:
            continue
        t0 = time.perf_counter()
        if generator == "mock":
            answer = mock_generate(item["question"], item["contexts"])
        else:
            answer = ollama_generate(
                build_rag_prompt(item["question"], item["contexts"]), model, base
            )
        done[item["qid"]] = {
            "qid": item["qid"],
            "answer": answer,
            "gen_seconds": round(time.perf_counter() - t0, 2),
        }
        write_jsonl(out_path, list(done.values()))  # checkpoint after every answer
        print(f"[{idx}/{len(rows)}] {item['qid']} {done[item['qid']]['gen_seconds']}s")


def stage_score(run: str, generator_label: str, every: int = 1) -> dict:
    ctx = {r["qid"]: r for r in read_jsonl(OUT / "contexts.jsonl")}
    keep = {r["qid"] for r in select_subset(list(ctx.values()), every)}
    answers = [a for a in read_jsonl(OUT / f"answers_{run}.jsonl") if a["qid"] in keep]
    scored = [score_item({**ctx[a["qid"]], "answer": a["answer"]}) for a in answers]
    summary = aggregate(scored)
    gen_s = sorted(a["gen_seconds"] for a in answers)
    meta = json.loads((OUT / "contexts_meta.json").read_text())
    report = {
        "run": run,
        "generator": generator_label,
        "retrieval": meta,
        "scored_at": datetime.now(UTC).isoformat(),
        "gen_seconds_median": gen_s[len(gen_s) // 2] if gen_s else None,
        "summary": summary,
        "items": scored,
    }
    (ROOT / f"results/grounded_eval_{run}.json").write_text(json.dumps(report, indent=2) + "\n")
    (ROOT / f"results/grounded_eval_{run}.md").write_text(render_md(report))
    print(render_md(report))
    return report


def _fmt(summary: dict, key: str) -> str:
    val = summary.get(key)
    if val is None:
        return "n/a"
    ci = summary.get(f"{key}_ci")
    return f"{val:.4f} ({ci[0]:.2f}-{ci[1]:.2f})" if ci else f"{val:.4f}"


def render_md(report: dict) -> str:
    s, m = report["summary"], report["retrieval"]
    rows = [
        ("Refusal accuracy (all questions)", "refusal_accuracy"),
        ("Refusal recall (unanswerable correctly declined)", "refusal_recall"),
        ("False refusal rate (answerable declined)", "false_refusal_rate"),
        ("Gold passage in the k contexts (retrieval)", "gold_in_context_rate"),
        ("Answers with >= 1 valid citation", "citation_rate"),
        ("Citation precision (cited chunks that hold the gold span)", "citation_precision"),
        ("Citation recall (answers citing the gold chunk)", "citation_recall"),
        ("Citation recall when gold was retrieved", "citation_recall_given_gold"),
        ("Sentence support rate (lexical, cited chunks)", "sentence_support_rate"),
        ("Fully faithful answers (all sentences + numbers supported)", "faithful_answer_rate"),
        ("Answers with every number found in cited text", "number_support_rate"),
    ]
    lines = [
        f"Grounded-generation eval `{report['run']}` ({report['generator']}), scored "
        f"{report['scored_at']}.",
        "",
        f"{s['n_total']} questions ({s['n_answerable']} answerable, {s['n_unanswerable']} "
        f"unanswerable); retrieval: {m['mode']}/{m['strategy']}, k={m['k']}, over "
        f"{m['n_chunks']:,} `{m['strategy']}` chunks from {m['n_docs']} docs. Median "
        f"generation time {report['gen_seconds_median']} s/question.",
        "",
        "| Metric | Value (95% Wilson CI) |",
        "| --- | ---: |",
    ]
    lines += [f"| {label} | {_fmt(s, key)} |" for label, key in rows]
    lines += [
        f"| Mean sentence-level faithfulness | {s['faithfulness_mean']} |",
        f"| Out-of-range citations (total) | {s['invalid_citation_count']} |",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    r = sub.add_parser("retrieve")
    r.add_argument("--k", type=int, default=5)
    r.add_argument("--strategy", default="structure", choices=["fixed", "structure"])
    r.add_argument("--mode", default="hybrid", choices=["hybrid", "vector", "bm25"])
    g = sub.add_parser("generate")
    g.add_argument("--generator", choices=["ollama", "mock"], required=True)
    g.add_argument("--model", default="qwen2.5:1.5b")
    g.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    g.add_argument("--run", default=None)
    g.add_argument("--every", type=int, default=1, help="balanced subset: every Nth question")
    s = sub.add_parser("score")
    s.add_argument("--run", required=True)
    s.add_argument("--label", default=None)
    s.add_argument("--every", type=int, default=1)
    args = parser.parse_args()

    if args.stage == "retrieve":
        stage_retrieve(args.k, args.strategy, args.mode)
    elif args.stage == "generate":
        run = args.run or ("mock" if args.generator == "mock" else f"ollama-{args.model}")
        stage_generate(
            args.generator, args.model, args.ollama_url, run.replace(":", "-"), args.every
        )
    else:
        stage_score(args.run, args.label or args.run, args.every)


if __name__ == "__main__":
    main()
