# rag-eval-rbac: multi-tenant RBAC, audit log, PII scrubbing, grounded agent eval

Status: IN PROGRESS

Work copy: ~/sb-work/rag-eval-rbac (local clone of ~/rag-eval-service)
Branch: rbac-audit-pii, based on any-data @ c85469c
Nothing pushed or deployed.

## Baseline (before changes)
- Unit suite: 87 passed, 2 deselected (integration), on any-data @ c85469c
- No Docker daemon and no system Postgres on this machine. Integration runs use a
  throwaway local Postgres 16 + pgvector started from the `pgserver` wheel
  (scripts/local_pg.py), data in .pgdata/ (git-ignored, deleted at the end).
