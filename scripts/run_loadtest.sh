#!/usr/bin/env bash
set -euo pipefail

API_URL="${LOADTEST_API_URL:-http://api:8000}"
NETWORK="${DOCKER_NETWORK:-rag-eval-net}"
K6_IMAGE="${K6_IMAGE:-grafana/k6:0.54.0}"
WARMUP="${LOADTEST_WARMUP:-10s}"
DURATION="${LOADTEST_DURATION:-30s}"
CONCURRENCY_LEVELS="${LOADTEST_VUS:-1 4 8}"

mkdir -p results/tmp

for VUS in ${CONCURRENCY_LEVELS}; do
  echo "==> Warmup k6 run: VUs=${VUS}, duration=${WARMUP}"
  docker run --rm \
    --network "${NETWORK}" \
    -v "$(pwd)/loadtest:/loadtest:ro" \
    -v "$(pwd)/evals:/evals:ro" \
    -e "API_URL=${API_URL}" \
    -e "VUS=${VUS}" \
    -e "DURATION=${WARMUP}" \
    "${K6_IMAGE}" \
    run /loadtest/search.js >/dev/null

  echo "==> Measured k6 run: VUs=${VUS}, duration=${DURATION}"
  docker run --rm \
    --network "${NETWORK}" \
    -v "$(pwd)/loadtest:/loadtest:ro" \
    -v "$(pwd)/evals:/evals:ro" \
    -v "$(pwd)/results:/results" \
    -e "API_URL=${API_URL}" \
    -e "VUS=${VUS}" \
    -e "DURATION=${DURATION}" \
    "${K6_IMAGE}" \
    run --summary-trend-stats="avg,min,med,max,p(90),p(95),p(99)" --summary-export="/results/tmp/k6_vus_${VUS}.json" /loadtest/search.js
done

PYTHON_BIN="python3"
if [ -x ".venv/bin/python" ]; then
  PYTHON_BIN=".venv/bin/python"
fi

"${PYTHON_BIN}" scripts/summarize_loadtest.py --levels ${CONCURRENCY_LEVELS}
