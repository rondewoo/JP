"""FastAPI entry point (port 8000).

    uvicorn app.main:app --host 0.0.0.0 --port 8000   (run from backend/)
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from . import asr, tts
from .audio import AudioError, content_type_ok, ffmpeg_available, normalize_to_wav
from .config import (ASR_PRELOAD, EXTRA_CORS_ORIGINS, MAX_UPLOAD_BYTES, MINIMAL_PAIRS_PATH,
                     VOICEVOX_URL)
from .scorer import score_audio
from .target import build_target

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("jp-scorer")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if ASR_PRELOAD:
        asr.preload_in_background()
    yield


app = FastAPI(title="JP Pronunciation & Pitch-Accent Trainer API", version="1.0.0", lifespan=lifespan)

# :3000 on localhost and on private-LAN addresses / bare or .local hostnames.
LAN_ORIGIN_REGEX = (
    r"^https?://("
    r"localhost|127\.0\.0\.1|\[::1\]"
    r"|10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3}"
    r"|172\.(1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    r"|100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}"  # CGNAT / Tailscale
    r"|[A-Za-z0-9-]+(\.local|\.lan|\.home|\.internal|\.home\.arpa)?"
    r")(:\d+)?$"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", *EXTRA_CORS_ORIGINS],
    allow_origin_regex=LAN_ORIGIN_REGEX,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["X-TTS-Engine", "X-TTS-Cached", "X-Target-Reading"],
)


def _particle(p: str | None) -> str | None:
    """API value -> build_target value: "auto" (default), "none", or kana."""
    if p is None or p == "" or p == "auto":
        return "auto"
    return None if p == "none" else p


def _target_or_400(text: str, accent: int | None, reading: str | None, particle: str | None = "auto"):
    try:
        return build_target(text.strip(), accent, (reading or None) and reading.strip(), _particle(particle))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "ffmpeg": ffmpeg_available(),
        "voicevox": tts.voicevox_status(),
        "asr": asr.status(),
    }


@app.get("/api/pairs")
def pairs():
    try:
        return json.loads(MINIMAL_PAIRS_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise HTTPException(404, "data/minimal_pairs.json not found") from exc


@app.get("/api/target")
def target(text: str = Query(..., min_length=1, max_length=64),
           accent: int | None = Query(None, ge=0, le=20),
           reading: str | None = Query(None, max_length=64),
           particle: str | None = Query("auto", max_length=8,
                                        description='"auto" (が for odaka), "none", or kana to always attach'),):
    return _target_or_400(text, accent, reading, particle).to_dict()


@app.get("/api/tts")
def tts_endpoint(text: str = Query(..., min_length=1, max_length=64),
                 accent: int | None = Query(None, ge=0, le=20),
                 reading: str | None = Query(None, max_length=64),
                 particle: str | None = Query("auto", max_length=8),
                 speed: float = Query(1.0, ge=0.5, le=1.5),
                 speaker: int | None = Query(None, ge=0),
                 engine: str = Query("auto", pattern="^(auto|voicevox|pyopenjtalk)$")):
    t = _target_or_400(text, accent, reading, particle)
    res = tts.synthesize(t, speaker=speaker, speed=speed, engine=engine)
    return Response(res.wav, media_type="audio/wav", headers={
        "X-TTS-Engine": res.engine,
        "X-TTS-Cached": "1" if res.cached else "0",
        "X-Target-Reading": t.reading.encode("unicode_escape").decode("ascii"),
        "Cache-Control": "public, max-age=86400",
    })


@app.get("/api/speakers")
def speakers():
    if not tts.voicevox_status()["available"]:
        return []
    try:
        r = httpx.get(f"{VOICEVOX_URL}/speakers", timeout=5)
        r.raise_for_status()
        return [{"name": s["name"], "styles": s["styles"]} for s in r.json()]
    except Exception as exc:
        raise HTTPException(502, f"VOICEVOX error: {exc}") from exc


@app.post("/api/score")
def score(audio: UploadFile = File(...),
          text: str = Form(..., min_length=1, max_length=64),
          accent: int | None = Form(None),
          reading: str | None = Form(None),
          particle: str | None = Form("auto"),
          asr_enabled: bool = Form(True, alias="asr")):
    if not content_type_ok(audio.content_type):
        raise HTTPException(415, f"unsupported audio type {audio.content_type!r}; send audio/webm or audio/wav")
    data = audio.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "audio upload too large")
    _target_or_400(text, accent, reading, particle)
    try:
        wav = normalize_to_wav(data)
    except AudioError as exc:
        raise HTTPException(400, str(exc)) from exc
    result = score_audio(wav, text.strip(), accent, (reading or None) and reading.strip(), use_asr=asr_enabled, particle=_particle(particle))
    result["upload"] = {"bytes": len(data), "content_type": audio.content_type}
    return result
