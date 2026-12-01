#!/usr/bin/env bash
# Start the UI server (default 0.0.0.0:3000; used by systemd and run_dev.sh).
# It serves the static UI and proxies /api/* to the backend on localhost.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/deploy/.env" ] && set -a && . "$ROOT/deploy/.env" && set +a
export JP_API_UPSTREAM="${JP_API_UPSTREAM:-http://127.0.0.1:${JP_API_PORT:-8000}}"
PY="$ROOT/backend/.venv/bin/python"
[ -x "$PY" ] || PY="$(command -v python3)"
exec "$PY" "$ROOT/frontend/serve.py" "$@"
