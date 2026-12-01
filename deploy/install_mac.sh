#!/usr/bin/env bash
# One-command developer setup on macOS.
#
#   deploy/install_mac.sh [--skip-model] [--test]
#
#   --skip-model   do not pre-download the Whisper ASR model (~1.5 GB);
#                  it is then downloaded on the first scoring request.
#   --test         run backend/test_scorer.py after installing.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND="$ROOT/backend"
VENV="$BACKEND/.venv"
SKIP_MODEL=0
RUN_TESTS=0
for arg in "$@"; do
  case "$arg" in
    --skip-model) SKIP_MODEL=1 ;;
    --test) RUN_TESTS=1 ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

say() { printf '\n\033[1;34m==>\033[0m %s\n' "$*"; }

# --- Homebrew + ffmpeg -------------------------------------------------------
say "Checking Homebrew"
if ! command -v brew >/dev/null 2>&1; then
  echo "Homebrew is required: https://brew.sh" >&2
  exit 1
fi

say "Checking ffmpeg"
if ! command -v ffmpeg >/dev/null 2>&1; then
  brew install ffmpeg
fi
ffmpeg -version | head -1

# --- Python (native wheels exist for 3.10–3.13) -----------------------------
say "Selecting a Python interpreter (3.10–3.13)"
PY=""
for cand in python3.12 python3.11 python3.13 python3.10 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    ver="$("$cand" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
    case "$ver" in 3.10|3.11|3.12|3.13) PY="$(command -v "$cand")"; break ;; esac
  fi
done
if [ -z "$PY" ]; then
  say "No suitable Python found, installing python@3.12 via Homebrew"
  brew install python@3.12
  PY="$(brew --prefix)/bin/python3.12"
fi
echo "Using $PY ($("$PY" --version))"

# --- Virtualenv + requirements ----------------------------------------------
if [ -x "$VENV/bin/python" ]; then
  venv_ver="$("$VENV/bin/python" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
  case "$venv_ver" in 3.10|3.11|3.12|3.13) ;; *)
    say "Existing venv uses Python $venv_ver (unsupported), recreating"
    rm -rf "$VENV" ;;
  esac
fi
if [ ! -x "$VENV/bin/python" ]; then
  say "Creating $VENV"
  "$PY" -m venv "$VENV"
fi
say "Installing backend requirements"
"$VENV/bin/python" -m pip install --upgrade pip wheel >/dev/null
"$VENV/bin/python" -m pip install -r "$BACKEND/requirements.txt"

# --- Frontend ---------------------------------------------------------------
# The UI is dependency-free vanilla JS served by frontend/serve.py.
if [ -f "$ROOT/frontend/package.json" ]; then
  say "Installing frontend dependencies"
  (cd "$ROOT/frontend" && npm install)
else
  say "Frontend has no npm dependencies (vanilla JS) — nothing to install"
fi

# --- ASR model --------------------------------------------------------------
if [ "$SKIP_MODEL" -eq 0 ]; then
  say "Pre-downloading the Whisper ASR model (kotoba-whisper-v2.0-faster, ~1.5 GB)"
  (cd "$BACKEND" && "$VENV/bin/python" -m app.asr --download)
fi

# --- Smoke check ------------------------------------------------------------
say "Import check"
(cd "$BACKEND" && "$VENV/bin/python" -c "import app.main; print('backend imports OK')")

if [ "$RUN_TESTS" -eq 1 ]; then
  say "Running backend/test_scorer.py"
  (cd "$BACKEND" && "$VENV/bin/python" -m pytest -q test_scorer.py)
fi

cat <<EOF

Done. Start both servers with:

  deploy/run_dev.sh

  API:  http://localhost:8000/api/health
  UI:   http://localhost:3000

Optional: start the VOICEVOX app/engine (http://127.0.0.1:50021) for
higher-quality reference voices; otherwise pyopenjtalk is used.
EOF
