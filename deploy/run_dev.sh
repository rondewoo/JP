#!/usr/bin/env bash
# Run API (:8000) and UI (:3000) together for local development. Ctrl-C stops both.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"$DIR/run_api.sh" --reload --reload-dir "$DIR/../backend/app" &
API=$!
"$DIR/run_ui.sh" &
UI=$!
trap 'kill $API $UI 2>/dev/null' INT TERM EXIT
echo "API → http://localhost:8000/api/health   UI → http://localhost:3000"
wait
