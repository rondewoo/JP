"""Paths and runtime settings. Everything is relative to the repository so the
same code runs unchanged on macOS (dev) and the Debian LXC (deploy)."""

from __future__ import annotations

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = BACKEND_DIR.parent
DATA_DIR = REPO_DIR / "data"
MINIMAL_PAIRS_PATH = DATA_DIR / "minimal_pairs.json"

CACHE_DIR = Path(os.environ.get("JP_CACHE_DIR", BACKEND_DIR / "cache"))
TTS_CACHE_DIR = CACHE_DIR / "tts"
MODEL_CACHE_DIR = CACHE_DIR / "models"

# All scoring happens on 16 kHz mono 16-bit PCM.
SAMPLE_RATE = 16_000

VOICEVOX_URL = os.environ.get("VOICEVOX_URL", "http://127.0.0.1:50021").rstrip("/")
VOICEVOX_SPEAKER = int(os.environ.get("VOICEVOX_SPEAKER", "2"))  # 四国めたん (ノーマル)
VOICEVOX_TIMEOUT = float(os.environ.get("VOICEVOX_TIMEOUT", "20"))

ASR_MODEL = os.environ.get("JP_ASR_MODEL", "kotoba-tech/kotoba-whisper-v2.0-faster")
ASR_ENABLED = os.environ.get("JP_ASR_ENABLED", "1") != "0"
ASR_PRELOAD = os.environ.get("JP_ASR_PRELOAD", "1") != "0"


def _available_cpus() -> int:
    try:  # respects LXC/cgroup CPU pinning on Linux
        return len(os.sched_getaffinity(0))
    except AttributeError:  # macOS
        return os.cpu_count() or 4


ASR_THREADS = int(os.environ.get("JP_ASR_THREADS", "0")) or max(1, min(8, _available_cpus()))

# Whisper always encodes a fixed window; the stock 30 s means a 2 s clip pays
# for 28 s of silence. 15 s halves ASR time with equivalent transcripts in
# testing (10–12 s caused repetitions/misreads). 30 = stock behaviour.
ASR_WINDOW = min(30.0, max(10.0, float(os.environ.get("JP_ASR_WINDOW", "15"))))

MAX_UPLOAD_BYTES = int(os.environ.get("JP_MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))
MAX_AUDIO_SECONDS = float(os.environ.get("JP_MAX_AUDIO_SECONDS", "15"))

# Extra CORS origins (comma separated) in addition to :3000 and LAN origins.
EXTRA_CORS_ORIGINS = [o.strip() for o in os.environ.get("JP_CORS_ORIGINS", "").split(",") if o.strip()]

for _d in (TTS_CACHE_DIR, MODEL_CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)
