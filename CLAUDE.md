# Project: Local Japanese Pronunciation & Pitch-Accent Trainer

## 1. Workflow & Cross-Platform Rules (macOS Dev -> Debian LXC Deploy)

- **Develop on macOS, Deploy on Debian `x86_64` Proxmox LXC behind Pangolin:** The server is reached only as a Pangolin **private HTTP resource** (Newt site → VPS; Pangolin terminates TLS, access via the Pangolin client). One destination: the UI on `:3000`; in `--pangolin` mode both services bind to `127.0.0.1`.
- **OS-agnostic code:** All application code must be OS-agnostic (`pathlib.Path`, relative paths, no hardcoded `/Users/...` or `/root/...` paths).
- **Clean Git Repo:** Include a thorough `.gitignore` excluding `backend/.venv/`, `backend/cache/`, `__pycache__/`, `.DS_Store`, and `frontend/node_modules/`.
- **Two One-Command Installers in `deploy/`:**
  - `deploy/install_mac.sh`: Checks Homebrew (`ffmpeg`), creates `backend/.venv`, installs `requirements.txt`, and installs frontend dependencies if needed.
  - `deploy/install_lxc.sh`: Installs Debian `apt` packages (`ffmpeg`, `libsndfile1`, `build-essential`, `python3-venv`, `git`), creates `backend/.venv`, installs `requirements.txt`, optionally downloads/configures headless Linux `voicevox_engine`, and installs `systemd` services for ports `8000` and `3000`. `--pangolin [--ui-host ADDR]` configures the loopback-only Pangolin setup; `--tls` (self-signed) is only for direct LAN use without Pangolin.

## 2. Core Constraints

- **100% Local & Offline:** Zero cloud APIs and **zero local LLMs**. All scoring is deterministic acoustic and ASR math running locally on CPU.
- **Headless Server Ready:** Never require host audio output devices on the server. Return `.wav` bytes over HTTP to the browser.
- **Split Two-Port Architecture:**
  - `backend/` on `0.0.0.0:8000` (FastAPI with CORS enabled for `:3000` and LAN origins).
  - `frontend/` on `0.0.0.0:3000` (custom responsive web UI). `frontend/serve.py` reverse-proxies `/api/*` to `:8000`, so the browser uses a single origin.
- **No Database / No Auth:** Static JSON (`data/minimal_pairs.json`) + local disk cache (`backend/cache/`).

## 3. Backend Stack (`./backend` on Port 8000)

- **Reference TTS:** Connects to local VOICEVOX (`http://127.0.0.1:50021`) with disk caching (`backend/cache/tts/`), automatically falling back to `pyopenjtalk` waveform synthesis if VOICEVOX is not running so dev/testing works immediately on both Mac and LXC.
- **Audio Normalization:** Accept both `audio/webm` (Opus) and `audio/wav`. Convert all incoming audio in-memory via `ffmpeg` to **16 kHz, mono, 16-bit PCM WAV** before scoring.
- **Pitch & Mora Scoring:**
  - `pyopenjtalk` for target morae and Tokyo standard pitch-accent drop positions (attaching `が` for _odaka_ words where `accent_drop == mora_count`).
  - `praat-parselmouth` + `numpy` for user $F_0$ pitch contour extraction, semitone speaker normalization, and per-mora pitch scoring (0–100).
- **Kana & Duration Check:** `faster-whisper` using `kotoba-tech/kotoba-whisper-v2.0-faster` (`device="cpu"`, `compute_type="int8"`) to catch kana mismatches, shortened long vowels, or skipped `っ`.
- **Rule-Based Bilingual Feedback:** Deterministic EN and DE error callouts derived from the acoustic metrics.

## 4. Custom Frontend (`./frontend` on Port 3000)

- **Mobile & Desktop Web UI:** Clean layout with **EN / DE language toggle** and a configurable **Backend API URL** (defaulting to the page's own origin, i.e. the `/api` proxy; can be pointed at `http://host:8000` directly).
- **Low-Bandwidth Mic Capture:** Request `channelCount: 1`, `sampleRate: 16000`, `echoCancellation: true`, `noiseSuppression: true`. Include an **Audio Quality** toggle:
  1. `Data Saver (Opus 24 kbps)` — default (`audio/webm;codecs=opus` at `24000` bps, ~10 KB/clip).
  2. `Standard (16 kHz Mono WAV)` — downsampled in-browser (~32 KB/sec).
- **Pitch Visualization:** HTML `<canvas>` comparing **Target Pitch** (dashed) vs. **User Pitch** (solid green/red per mora).

## 5. Build & Verification Order on Mac

1. Inspect macOS environment (`python3`, `ffmpeg`, `cmake`/compilers for `pyopenjtalk` and `praat-parselmouth`).
2. Create `.gitignore`, `data/minimal_pairs.json`, `backend/`, `frontend/`, and `deploy/` (`install_mac.sh`, `install_lxc.sh`, `jp-scorer-api.service`, `jp-scorer-ui.service`).
3. Run `deploy/install_mac.sh` and verify `backend/test_scorer.py` passes locally before finishing.
