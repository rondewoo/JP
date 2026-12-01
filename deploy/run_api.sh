#!/usr/bin/env bash
# Start the FastAPI backend (default 0.0.0.0:8000; used by systemd and run_dev.sh).
# The browser reaches it through the UI server's /api proxy, so it never needs
# TLS itself. Behind Pangolin set JP_API_HOST=127.0.0.1 (install_lxc.sh --pangolin).
# Optional settings are read from deploy/.env (see deploy/env.example).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/deploy/.env" ] && set -a && . "$ROOT/deploy/.env" && set +a
cd "$ROOT/backend"
exec "$ROOT/backend/.venv/bin/python" -m uvicorn app.main:app \
  --host "${JP_API_HOST:-0.0.0.0}" --port "${JP_API_PORT:-8000}" \
  --proxy-headers --forwarded-allow-ips "127.0.0.1" "$@"
