.PHONY: up down ingest eval loadtest test lint machine update-readme all \
	fetch-scale ingest-scale bench-pgvector grounded-set grounded-eval-mock grounded-eval-ollama \
	security-eval test-integration-local
.DEFAULT_GOAL := up

fetch-scale:
	$(PYTHON) scripts/fetch_scale_corpus.py

ingest-scale:
	bash scripts/ingest_scale.sh

bench-pgvector:
	$(PYTHON) scripts/bench_pgvector.py --sizes 1528 4000 0

grounded-set:
	$(PYTHON) -m evals.build_grounded_set

grounded-eval-mock:
	$(PYTHON) -m evals.run_grounded_eval retrieve --k 3 --strategy structure --mode hybrid
	$(PYTHON) -m evals.run_grounded_eval generate --generator mock
	$(PYTHON) -m evals.run_grounded_eval score --run mock --label "mock extractive baseline (harness check, not a model)"

grounded-eval-ollama:
	$(PYTHON) -m evals.run_grounded_eval generate --generator ollama --model qwen2.5:0.5b
	$(PYTHON) -m evals.run_grounded_eval score --run ollama-qwen2.5-0.5b --label "qwen2.5:0.5b (Ollama, local CPU)"

PYTHON := $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; elif command -v python3.11 >/dev/null 2>&1; then echo python3.11; else echo python3; fi)
PYTEST := $(shell if [ -x .venv/bin/pytest ]; then echo .venv/bin/pytest; else echo "$(PYTHON) -m pytest"; fi)
RUFF := $(shell if [ -x .venv/bin/ruff ]; then echo .venv/bin/ruff; else echo "$(PYTHON) -m ruff"; fi)
COMPOSE := docker compose

up:
	$(COMPOSE) up -d --build db api
	@echo "Waiting for API healthcheck..."
	@for i in $$(seq 1 30); do \
		if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then \
			echo "API is healthy."; \
			exit 0; \
		fi; \
		sleep 2; \
	done; \
	echo "API did not become healthy in time"; exit 1

down:
	$(COMPOSE) down

ingest:
	$(COMPOSE) --profile ingest run --rm ingest

eval:
	$(PYTHON) evals/run_eval.py --api-url http://127.0.0.1:8000

loadtest:
	bash scripts/run_loadtest.sh

test:
	$(PYTEST) -m "not integration" -v

test-integration-local:
	RBAC_PG_URL=$$($(PYTHON) scripts/local_pg.py start) $(PYTEST) -m integration tests/test_rbac_audit_pg.py -v

security-eval:
	$(PYTHON) -m evals.run_security_eval --database-url "$$($(PYTHON) scripts/local_pg.py start)" --out results/security_eval.json

lint:
	$(RUFF) check .
	$(RUFF) format --check .

machine:
	bash scripts/machine_info.sh

update-readme:
	$(PYTHON) scripts/update_readme.py

all: lint test up ingest eval loadtest machine update-readme
