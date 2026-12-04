import http from "k6/http";
import { check } from "k6";
import { SharedArray } from "k6/data";

const queries = new SharedArray("qa_queries", function () {
  const raw = open("/evals/qa.jsonl");
  return raw
    .trim()
    .split("\n")
    .filter((line) => line.length > 0)
    .map((line) => JSON.parse(line).question);
});

const API_URL = __ENV.API_URL || "http://api:8000";
const VUS = parseInt(__ENV.VUS || "1", 10);
const DURATION = __ENV.DURATION || "30s";
const MODE = __ENV.MODE || "hybrid";
const STRATEGY = __ENV.STRATEGY || "structure";
const TOP_K = __ENV.TOP_K || "10";

export const options = {
  vus: VUS,
  duration: DURATION,
  // Needed so --summary-export contains p(50)/p(99), not just the default p(90)/p(95).
  summaryTrendStats: ["avg", "min", "med", "max", "p(50)", "p(90)", "p(95)", "p(99)"],
};

export default function () {
  const q = queries[Math.floor(Math.random() * queries.length)];
  const url =
    `${API_URL}/search?q=${encodeURIComponent(q)}` +
    `&k=${TOP_K}&mode=${MODE}&strategy=${STRATEGY}`;
  const res = http.get(url, { timeout: "30s" });
  check(res, {
    "status is 200": (r) => r.status === 200,
    "has results array": (r) => {
      try {
        return Array.isArray(r.json("results"));
      } catch (_e) {
        return false;
      }
    },
  });
}
