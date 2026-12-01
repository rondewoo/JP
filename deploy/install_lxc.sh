#!/usr/bin/env bash
# One-command install on a Debian (12/13) x86_64 Proxmox LXC. Run as root
# from the cloned repository (e.g. /opt/jp-pronunciation-trainer):
#
#   sudo deploy/install_lxc.sh [--pangolin [--ui-host ADDR]] [--with-voicevox]
#                              [--tls] [--user NAME] [--skip-model]
#                              [--no-systemd] [--test]
#
#   --pangolin       run behind a Pangolin private HTTP resource (recommended):
#                    API on 127.0.0.1:8000 only, UI (+ /api proxy) on
#                    127.0.0.1:3000; Pangolin terminates TLS. Nothing is
#                    reachable on the LAN, so access is only via Pangolin.
#   --ui-host ADDR   bind address for the UI when Newt does NOT run on this
#                    host (e.g. this container's LAN IP). Default 127.0.0.1.
#
#   --with-voicevox  download the headless Linux VOICEVOX engine (CPU, ~1.9 GB)
#                    into ./voicevox_engine and install jp-voicevox.service
#                    (127.0.0.1:50021). Without it pyopenjtalk TTS is used.
#   --tls            direct LAN use without Pangolin: self-signed certificate
#                    in deploy/tls/, UI served over HTTPS (browsers require
#                    HTTPS for microphone access). Not needed with --pangolin.
#   --user NAME      service user (default: owner of the repository dir).
#   --skip-model     do not pre-download the Whisper ASR model (~1.5 GB).
#   --no-systemd     only install dependencies, do not install services.
#   --test           run backend/test_scorer.py after installing.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND="$ROOT/backend"
VENV="$BACKEND/.venv"
WITH_VV=0; TLS=0; SKIP_MODEL=0; SYSTEMD=1; RUN_TESTS=0; PANGOLIN=0; UI_HOST=""
SVC_USER="$(stat -c %U "$ROOT" 2>/dev/null || echo root)"

while [ $# -gt 0 ]; do
  case "$1" in
    --pangolin) PANGOLIN=1 ;;
    --ui-host) UI_HOST="$2"; shift ;;
    --with-voicevox) WITH_VV=1 ;;
    --tls) TLS=1 ;;
    --user) SVC_USER="$2"; shift ;;
    --skip-model) SKIP_MODEL=1 ;;
    --no-systemd) SYSTEMD=0 ;;
    --test) RUN_TESTS=1 ;;
    -h|--help) sed -n '2,29p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

say() { printf '\n\033[1;34m==>\033[0m %s\n' "$*"; }
as_user() { if [ "$SVC_USER" = "root" ]; then "$@"; else runuser -u "$SVC_USER" -- "$@"; fi; }

if [ "$PANGOLIN" -eq 1 ] && [ "$TLS" -eq 1 ]; then
  echo "Note: --tls is ignored with --pangolin (Pangolin terminates TLS)." >&2
  TLS=0
fi
if [ -n "$UI_HOST" ] && [ "$PANGOLIN" -eq 0 ]; then
  echo "--ui-host only applies together with --pangolin" >&2; exit 2
fi

if [ "$(id -u)" -ne 0 ]; then
  echo "Please run as root (sudo $0 $*)" >&2
  exit 1
fi
if [ "$(uname -m)" != "x86_64" ]; then
  echo "Warning: expected x86_64, found $(uname -m)" >&2
fi

# --- service user ------------------------------------------------------------
if ! id "$SVC_USER" >/dev/null 2>&1; then
  say "Creating system user $SVC_USER"
  useradd --system --home-dir "$ROOT" --shell /usr/sbin/nologin "$SVC_USER"
fi

# --- apt packages --------------------------------------------------------------
say "Installing Debian packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y --no-install-recommends \
  ffmpeg libsndfile1 build-essential python3 python3-venv python3-dev git \
  ca-certificates curl openssl
if [ "$WITH_VV" -eq 1 ]; then
  apt-get install -y --no-install-recommends 7zip 2>/dev/null \
    || apt-get install -y --no-install-recommends p7zip-full
fi

PY="$(command -v python3)"
PYVER="$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
case "$PYVER" in 3.10|3.11|3.12|3.13) ;; *)
  echo "Python $PYVER found; 3.10–3.13 is required for the prebuilt wheels." >&2; exit 1 ;;
esac
echo "Using $PY ($PYVER)"

# --- ownership + venv -----------------------------------------------------------
chown -R "$SVC_USER":"$SVC_USER" "$ROOT"
if [ ! -x "$VENV/bin/python" ]; then
  say "Creating $VENV"
  as_user "$PY" -m venv "$VENV"
fi
say "Installing backend requirements"
as_user "$VENV/bin/python" -m pip install --upgrade pip wheel
as_user "$VENV/bin/python" -m pip install -r "$BACKEND/requirements.txt"

# Frontend is vanilla JS (no npm step) — install deps only if one is added later.
if [ -f "$ROOT/frontend/package.json" ]; then
  apt-get install -y --no-install-recommends nodejs npm
  (cd "$ROOT/frontend" && as_user npm install)
fi

# --- ASR model ------------------------------------------------------------------
if [ "$SKIP_MODEL" -eq 0 ]; then
  say "Pre-downloading the Whisper ASR model (~1.5 GB)"
  (cd "$BACKEND" && as_user env HF_HUB_DISABLE_TELEMETRY=1 "$VENV/bin/python" -m app.asr --download)
fi

# --- VOICEVOX ---------------------------------------------------------------------
VV_DIR="$ROOT/voicevox_engine"
if [ "$WITH_VV" -eq 1 ]; then
  if [ -x "$(find "$VV_DIR" -maxdepth 3 -type f -name run 2>/dev/null | head -1)" ]; then
    say "VOICEVOX engine already present in $VV_DIR"
  else
    say "Downloading headless VOICEVOX engine (linux-cpu-x64)"
    mkdir -p "$VV_DIR/download"
    urls="$(curl -fsSL https://api.github.com/repos/VOICEVOX/voicevox_engine/releases/latest \
      | python3 -c 'import json,re,sys
d=json.load(sys.stdin)
pat=re.compile(r"linux-cpu(-x64)?(-[\d.]+)?\.7z\.\d{3}$")
print("\n".join(a["browser_download_url"] for a in d["assets"] if pat.search(a["name"])))')"
    if [ -z "$urls" ]; then echo "Could not find a linux-cpu VOICEVOX asset" >&2; exit 1; fi
    for u in $urls; do
      echo "  $u"
      curl -fL --retry 3 -o "$VV_DIR/download/$(basename "$u")" "$u"
    done
    first="$(ls "$VV_DIR"/download/*.7z.001 | head -1)"
    (cd "$VV_DIR" && 7z x -y "$first" >/dev/null)
    rm -rf "$VV_DIR/download"
  fi
  VV_RUN="$(find "$VV_DIR" -maxdepth 3 -type f -name run | head -1)"
  chmod +x "$VV_RUN"
  chown -R "$SVC_USER":"$SVC_USER" "$VV_DIR"
  echo "VOICEVOX binary: $VV_RUN"
fi

# --- TLS ------------------------------------------------------------------------------
ENV_FILE="$ROOT/deploy/.env"
touch "$ENV_FILE"
set_env() {  # set_env KEY VALUE: replace or append in deploy/.env
  if grep -q "^$1=" "$ENV_FILE"; then sed -i "s#^$1=.*#$1=$2#" "$ENV_FILE"; else echo "$1=$2" >> "$ENV_FILE"; fi
}
if [ "$PANGOLIN" -eq 1 ]; then
  say "Configuring for Pangolin (loopback-only API, TLS at Pangolin)"
  set_env JP_API_HOST 127.0.0.1
  set_env JP_UI_HOST "${UI_HOST:-127.0.0.1}"
  sed -i '/^JP_TLS_CERT=/d; /^JP_TLS_KEY=/d' "$ENV_FILE"
fi
if [ "$TLS" -eq 1 ]; then
  TLS_DIR="$ROOT/deploy/tls"
  if [ ! -f "$TLS_DIR/cert.pem" ]; then
    say "Generating self-signed TLS certificate"
    mkdir -p "$TLS_DIR"
    IPS="$(hostname -I 2>/dev/null | tr ' ' '\n' | grep -E '^[0-9.]+$' | sed 's/^/IP:/' | paste -sd, -)"
    SAN="DNS:localhost,DNS:$(hostname),DNS:$(hostname).local,IP:127.0.0.1${IPS:+,$IPS}"
    openssl req -x509 -newkey rsa:2048 -nodes -days 3650 \
      -keyout "$TLS_DIR/key.pem" -out "$TLS_DIR/cert.pem" \
      -subj "/CN=$(hostname)" -addext "subjectAltName=$SAN" >/dev/null 2>&1
    chmod 600 "$TLS_DIR/key.pem"
  fi
  grep -q '^JP_TLS_CERT=' "$ENV_FILE" || echo "JP_TLS_CERT=$TLS_DIR/cert.pem" >> "$ENV_FILE"
  grep -q '^JP_TLS_KEY=' "$ENV_FILE" || echo "JP_TLS_KEY=$TLS_DIR/key.pem" >> "$ENV_FILE"
fi
if [ "$SKIP_MODEL" -eq 0 ]; then
  grep -q '^HF_HUB_OFFLINE=' "$ENV_FILE" || echo "HF_HUB_OFFLINE=1" >> "$ENV_FILE"
fi
chown -R "$SVC_USER":"$SVC_USER" "$ROOT/deploy"

# --- tests ------------------------------------------------------------------------------
if [ "$RUN_TESTS" -eq 1 ]; then
  say "Running backend/test_scorer.py"
  (cd "$BACKEND" && as_user "$VENV/bin/python" -m pytest -q test_scorer.py)
fi

# --- systemd --------------------------------------------------------------------------
if [ "$SYSTEMD" -eq 1 ]; then
  say "Installing systemd services"
  for unit in jp-scorer-api jp-scorer-ui; do
    sed -e "s#__APP_DIR__#$ROOT#g" -e "s#__USER__#$SVC_USER#g" \
      "$ROOT/deploy/$unit.service" > "/etc/systemd/system/$unit.service"
  done
  if [ "$WITH_VV" -eq 1 ]; then
    THREADS="$(nproc)"
    cat > /etc/systemd/system/jp-voicevox.service <<EOF
[Unit]
Description=VOICEVOX engine (headless, CPU) for JP Pronunciation Trainer
After=network-online.target

[Service]
Type=simple
User=$SVC_USER
WorkingDirectory=$(dirname "$VV_RUN")
ExecStart=$VV_RUN --host 127.0.0.1 --port 50021 --cpu_num_threads $THREADS
Restart=on-failure
RestartSec=5
NoNewPrivileges=true

[Install]
WantedBy=multi-user.target
EOF
    sed -i 's/^After=network-online.target$/After=network-online.target jp-voicevox.service/' \
      /etc/systemd/system/jp-scorer-api.service
  fi
  systemctl daemon-reload
  units="jp-scorer-api jp-scorer-ui"
  [ "$WITH_VV" -eq 1 ] && units="jp-voicevox $units"
  systemctl enable $units
  systemctl restart $units
  sleep 2
  systemctl --no-pager --lines=0 status $units || true
fi

SCHEME=http; [ "$TLS" -eq 1 ] && SCHEME=https
IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
if [ "$PANGOLIN" -eq 1 ]; then
  DEST="${UI_HOST:-127.0.0.1}"
  cat <<EOF

Done. Local check:  curl http://$DEST:3000/api/health
Logs: journalctl -u jp-scorer-api -u jp-scorer-ui -f

Pangolin (dashboard -> Resources -> Add -> Private, HTTP):
  Site:         the Newt site running on / next to this server
  Hostname:     e.g. pitch.<your-domain>  (a real domain in Pangolin; enable SSL)
  Destination:  http://$DEST:3000         (one target; /api is proxied by the UI)
  Access:       grant your user(s) / role(s)
Connect the Pangolin client, then open https://pitch.<your-domain>.
EOF
  if [ "$DEST" = "127.0.0.1" ]; then
    echo "127.0.0.1 assumes Newt runs on this host. If Newt runs elsewhere, re-run with --ui-host <ip-newt-can-reach>."
  fi
elif [ "$TLS" -eq 1 ]; then
  cat <<EOF

Done.
  UI:   https://${IP:-<lxc-ip>}:3000   (self-signed: accept the certificate once)
  Logs: journalctl -u jp-scorer-api -u jp-scorer-ui -f
EOF
else
  cat <<EOF

Done.
  UI:   http://${IP:-<lxc-ip>}:3000
  Logs: journalctl -u jp-scorer-api -u jp-scorer-ui -f

Note: browsers only allow the microphone on https:// or localhost. Re-run with
--pangolin (recommended) or --tls for access from other devices.
EOF
fi
