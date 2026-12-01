# Local Japanese Pronunciation & Pitch-Accent Trainer

Practice Tokyo-standard pitch accent and mora timing (long vowels, っ) against
minimal pairs such as 箸が / 橋が / 端が. Everything runs locally on CPU: no cloud
APIs, no LLMs. Scoring is deterministic acoustic math plus local ASR.

```
browser ──▶ UI (:3000, /api proxy) ──▶ FastAPI (:8000) ──▶ ffmpeg → 16 kHz mono PCM
  mic → Opus/WAV                │               Praat F0 → semitones → per-mora scores
  canvas pitch chart            │               faster-whisper (kotoba v2.0, int8) → kana check
                                └──▶ VOICEVOX (:50021, optional) / pyopenjtalk fallback TTS
```

## Quick start (macOS)

```bash
deploy/install_mac.sh --test   # ffmpeg, backend/.venv, ASR model (~1.5 GB), tests
deploy/run_dev.sh              # API :8000 + UI :3000
open http://localhost:3000
```

To use the higher-quality VOICEVOX voices, start the VOICEVOX app. Without
it, reference audio falls back to pyopenjtalk automatically.

## Deploy: Debian LXC behind Pangolin (private resource)

The server sits behind a VPS running [Pangolin](https://docs.pangolin.net).
The app is published as a **private HTTP resource**, which means:
- Only users connected with the Pangolin client who have been granted access can reach it.
- Pangolin terminates TLS with a valid certificate, so the browser gets a
  secure `https://` origin and the microphone works.

```
Pangolin client ──WireGuard──▶ VPS (Pangolin) ──tunnel──▶ Newt (site) ──http──▶ 127.0.0.1:3000  UI + /api proxy
                                                                                     └──▶ 127.0.0.1:8000  FastAPI
                                                                                     └──▶ 127.0.0.1:50021 VOICEVOX
```

```bash
git clone <repo> /opt/jp-pronunciation-trainer && cd /opt/jp-pronunciation-trainer
sudo deploy/install_lxc.sh --pangolin --with-voicevox
# If Newt runs on another host/container, bind the UI where Newt can reach it:
#   sudo deploy/install_lxc.sh --pangolin --ui-host 10.0.0.42 --with-voicevox
```

`--pangolin` binds the API to `127.0.0.1` and the UI to `127.0.0.1` (or
`--ui-host`). The UI server reverse-proxies `/api/*`, so the browser only ever
talks to a single origin. Nothing listens on the LAN, which means nobody can
bypass Pangolin's access control.

Then, in the Pangolin dashboard:

1. **Resources → Add → Private, HTTP** on the site whose Newt runs on or next to this server.
2. **Hostname:** a name on a real domain managed in Pangolin, such as `pitch.example.com`. Enable SSL. Pangolin needs the public DNS record to issue the certificate.
3. **Destination:** `http://127.0.0.1:3000` (or `http://<ui-host>:3000`). That's one target only; `/api` is handled by the UI server.
4. **Access:** grant your users or roles.
5. Connect the Pangolin client and open `https://pitch.example.com`.

Notes:
- Requires Pangolin ≥ 1.18 (HTTPS private resources). Without the client
  connected, the hostname resolves to the VPS and shows Pangolin's placeholder page.
- The app has no login of its own; access control is Pangolin's. (Pangolin
  also forwards `Remote-User`/`Remote-Email` headers, which are not used.)
- The only outbound traffic from the server happens at install time: apt, pip,
  the Whisper model, and VOICEVOX. After that, `HF_HUB_OFFLINE=1` keeps it fully offline.
- Health check for Pangolin/monitoring: `GET /api/health` (through the UI) or `GET /healthz`.

Services: `jp-scorer-api`, `jp-scorer-ui`, and optionally `jp-voicevox`.
Logs: `journalctl -u jp-scorer-api -u jp-scorer-ui -f`. Settings: `deploy/.env`
(see `deploy/env.example`).

**Without Pangolin** (direct LAN use): `sudo deploy/install_lxc.sh --tls`
serves the UI over HTTPS with a self-signed certificate, which the browser
needs before it allows microphone access.

## How scoring works

| Part | Method |
|---|---|
| Target | `pyopenjtalk` labels give the morae (long vowel, っ, ん, devoiced); the H/L pattern comes from the accent (the `minimal_pairs.json` value overrides the dictionary). Odaka words get `が`. Heiban/odaka pairs always get `が`. |
| Alignment | Reference mora boundaries (exact from VOICEVOX, isochronous for pyopenjtalk) are DTW-mapped onto the learner's MFCCs. |
| Pitch (0–100) | Praat F0 with octave-jump cleanup, converted to semitones relative to the speaker's median. Each mora's level is scored 60 % on transition (rise/fall/flat versus the previous mora) and 40 % on level (H above L). The accent-drop mora counts ×3. The best-fitting accent type is reported as "sounded like …". |
| Kana (0–100) | Whisper transcript → reading → mora-level edit alignment. Flags a missing/extra long vowel, a missing/extra っ, ん, a missing particle, and substitutions. |
| Length | Mora duration ratios (short ー or っ, stretched short morae). |
| Overall | 0.6 × pitch + 0.3 × kana + 0.1 × length |

**Latency:** the UI requests `mode=fast`. The pitch and length result comes
back immediately (~0.1 s), and the Whisper kana check follows via
`GET /api/score/{job}`. Whisper's encoder cost doesn't depend on the clip
length, so it runs on a 15 s window instead of the stock 30 s, which roughly
halves ASR time (`JP_ASR_WINDOW`, 30 = stock). The result footer shows the
server timings (decode / pitch / asr) and the total round trip.

Feedback is rule-based and returned in both EN and DE.

## API

- `GET /api/health`
- `GET /api/pairs`
- `GET /api/target?text=橋&accent=2&reading=はし&particle=auto|none|が`
- `GET /api/tts?…same…&speed=0.75` → `audio/wav`
- `POST /api/score` (multipart: `audio` as webm/wav, `text`, `accent`, `reading`, `particle`, `asr`)

## Tests

```bash
cd backend && .venv/bin/python -m pytest -q test_scorer.py
```

The tests simulate learners by re-pitching speech with Praat PSOLA to exact
H/L contours (male and female voices, varied tempo, WebM/Opus round trip).
They also cover the HTTP API and CORS. The ASR test runs when the model is
cached.
