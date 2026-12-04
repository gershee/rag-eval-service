#!/usr/bin/env python3
"""Aggregate k6 --summary-export JSON files into results/loadtest_results.{json,md}."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path


def _metric_values(metrics: dict, name: str) -> dict:
    entry = metrics.get(name, {})
    return entry.get("values", entry)


def summarize(levels: list[int], tmp_dir: Path, out_json: Path, out_md: Path) -> dict:
    rows = []
    for vus in levels:
        summary_path = tmp_dir / f"k6_vus_{vus}.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"Missing k6 summary export: {summary_path}")
        raw = json.loads(summary_path.read_text(encoding="utf-8"))
        metrics = raw.get("metrics", {})

        dur = _metric_values(metrics, "http_req_duration")
        reqs = _metric_values(metrics, "http_reqs")
        failed = _metric_values(metrics, "http_req_failed")

        # k6 summary-export uses "med" for p50 and "rate" for QPS/error rate
        qps = float(reqs.get("rate", 0.0))
        total_requests = int(reqs.get("count", 0))
        missing = [s for s in ("med", "p(95)", "p(99)") if s not in dur]
        if missing:
            # Never report a silent 0.0 for a percentile k6 did not export.
            raise KeyError(f"{summary_path}: http_req_duration lacks {missing}")
        p50 = float(dur["med"])
        p95 = float(dur["p(95)"])
        p99 = float(dur["p(99)"])
        error_rate = float(failed.get("rate", failed.get("value", 0.0)))

        rows.append(
            {
                "vus": vus,
                "total_requests": total_requests,
                "qps": round(qps, 2),
                "p50_ms": round(p50, 2),
                "p95_ms": round(p95, 2),
                "p99_ms": round(p99, 2),
                "error_rate_pct": round(error_rate * 100.0, 3),
            }
        )

    payload = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "endpoint": "GET /search?mode=hybrid&strategy=structure&k=10",
        "levels": rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"k6 load test against `GET /search` (`mode=hybrid`, `strategy=structure`, `k=10`, "
        f"10s warmup + 30s per VU level, run at {payload['timestamp_utc']}).",
        "",
        "| VUs | Requests | QPS | p50 (ms) | p95 (ms) | p99 (ms) | Error Rate |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['vus']} | {r['total_requests']} | {r['qps']:.2f} | "
            f"{r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['p99_ms']:.2f} | "
            f"{r['error_rate_pct']:.3f}% |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} and {out_md}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize k6 JSON exports.")
    parser.add_argument("--levels", nargs="+", type=int, default=[1, 4, 8])
    parser.add_argument("--tmp-dir", type=Path, default=Path("results/tmp"))
    parser.add_argument("--out-json", type=Path, default=Path("results/loadtest_results.json"))
    parser.add_argument("--out-md", type=Path, default=Path("results/loadtest_results.md"))
    args = parser.parse_args()
    summarize(args.levels, args.tmp_dir, args.out_json, args.out_md)


if __name__ == "__main__":
    main()
