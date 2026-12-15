"""Start a throwaway local Postgres (+pgvector) via the `pgserver` wheel for tests.

No Docker needed. Usage:
    python scripts/local_pg.py start   # prints DATABASE_URL
    python scripts/local_pg.py stop
Data lives in .pgdata/ (git-ignored) and is safe to delete.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PGDATA = ROOT / ".pgdata"


def main() -> int:
    import pgserver

    cmd = sys.argv[1] if len(sys.argv) > 1 else "start"
    if cmd == "destroy":
        # Stop the server and delete .pgdata/ entirely.
        pgserver.get_server(PGDATA, cleanup_mode="delete").cleanup()
        print("stopped and deleted", PGDATA)
        return 0
    srv = pgserver.get_server(PGDATA, cleanup_mode=None)
    if cmd == "start":
        srv.psql("CREATE EXTENSION IF NOT EXISTS vector;")
        print(srv.get_uri())
        return 0
    if cmd == "stop":
        srv.cleanup()
        print("stopped")
        return 0
    print(f"unknown command {cmd!r}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
