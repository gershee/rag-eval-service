#!/usr/bin/env bash
# Ingest NYC DOHMH corpus + eCFR scale corpus into a LOCAL Postgres (docker compose `db`).
# Host-side ingest with the ONNX (fastembed) backend, same as the live Render instance.
# Refuses to run against a non-local DATABASE_URL so it can never touch the live Neon DB.
set -euo pipefail
cd "$(dirname "$0")/.."

export DATABASE_URL="${DATABASE_URL:-postgresql://rag:rag@127.0.0.1:5432/rag}"
case "$DATABASE_URL" in
  *@127.0.0.1:*|*@localhost:*) ;;
  *) echo "Refusing: DATABASE_URL is not local ($DATABASE_URL)" >&2; exit 2 ;;
esac
export EMBEDDING_BACKEND=fastembed
export EMBEDDING_MODEL="BAAI/bge-small-en-v1.5"
PY=.venv/bin/python

[ -f corpus_scale/MANIFEST.json ] || $PY scripts/fetch_scale_corpus.py

for dir in corpus corpus_scale; do
  start=$(date +%s)
  $PY -m app.ingest --strategy all --corpus-dir "$dir"
  echo "INGEST_SECONDS $dir $(( $(date +%s) - start ))"
done
