"""Low-rate latency probe of the LIVE public demo, GET endpoints only.

Sends one request at a time with a pause between requests (default 1 s), never POST, a few
hundred requests at most. The first request is timed separately because Render Free spins the
service down after 15 minutes idle; whether it was a cold start is inferred from its latency
and reported as such, not assumed.

Usage: python scripts/bench_live_get.py --n-search 150 --n-health 50
"""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://rag-eval-service.onrender.com"


def pct(values: list[float], p: float) -> float:
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * p // 100))
    return round(ordered[int(rank) - 1], 1)


def summarize(name: str, ms: list[float], server_ms: list[float]) -> dict:
    row = {"endpoint": name, "n": len(ms), "p50_ms": pct(ms, 50), "p95_ms": pct(ms, 95)}
    row |= {"p99_ms": pct(ms, 99), "max_ms": round(max(ms), 1)}
    if server_ms:
        row |= {"server_p50_ms": pct(server_ms, 50), "server_p95_ms": pct(server_ms, 95)}
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-search", type=int, default=150)
    parser.add_argument("--n-health", type=int, default=50)
    parser.add_argument("--pause", type=float, default=1.0)
    args = parser.parse_args()
    if args.n_search + args.n_health > 400:
        raise SystemExit("Keep it low-rate: at most 400 requests.")

    questions = [
        json.loads(x)["question"] for x in (ROOT / "evals/qa.jsonl").read_text().splitlines()
    ]
    rng = random.Random(3)
    plan = [("search", "hybrid")] * int(args.n_search * 0.6)
    plan += [("search", "vector")] * int(args.n_search * 0.2)
    plan += [("search", "bm25")] * (args.n_search - len(plan))
    plan += [("health", None)] * args.n_health
    rng.shuffle(plan)

    samples: dict[str, list[float]] = {}
    server: dict[str, list[float]] = {}
    errors = 0
    headers = {"User-Agent": "rag-eval-bench/1.0"}
    with httpx.Client(base_url=BASE, timeout=120, headers=headers) as c:
        t0 = time.perf_counter()
        first = c.get("/health")
        first_ms = (time.perf_counter() - t0) * 1000
        first_at = datetime.now(UTC).isoformat()
        for kind, mode in plan:
            time.sleep(args.pause)
            if kind == "health":
                url, params, key = "/health", None, "GET /health"
            else:
                q = rng.choice(questions)
                params = {"q": q, "k": 10, "mode": mode, "strategy": "structure"}
                url, key = "/search", f"GET /search mode={mode}"
            t0 = time.perf_counter()
            resp = c.get(url, params=params)
            ms = (time.perf_counter() - t0) * 1000
            if resp.status_code != 200:
                errors += 1
                continue
            samples.setdefault(key, []).append(ms)
            body = resp.json()
            if isinstance(body, dict) and isinstance(body.get("latency_ms"), int | float):
                server.setdefault(key, []).append(float(body["latency_ms"]))

    report = {
        "run_at": first_at,
        "base_url": BASE,
        "client": "single sequential httpx client (keep-alive), New York residential network",
        "pause_s": args.pause,
        "first_request": {
            "endpoint": "GET /health",
            "status": first.status_code,
            "ms": round(first_ms, 1),
        },  # fmt: skip
        "errors": errors,
        "rows": [summarize(k, v, server.get(k, [])) for k, v in sorted(samples.items())],
    }
    out = ROOT / "results/live_get_latency.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        f"Live GET latency probe at {report['run_at']} against {BASE} ({report['client']}, "
        f"{args.pause}s pause between requests, {errors} non-200 responses).",
        "",
        f"First request (GET /health) took {report['first_request']['ms']} ms.",
        "",
        "| Endpoint | n | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) | server p50 / p95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report["rows"]:
        srv = f"{r['server_p50_ms']} / {r['server_p95_ms']}" if "server_p50_ms" in r else "n/a"
        lines.append(
            f"| {r['endpoint']} | {r['n']} | {r['p50_ms']} | {r['p95_ms']} | {r['p99_ms']} | "
            f"{r['max_ms']} | {srv} |"
        )
    (ROOT / "results/live_get_latency.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
