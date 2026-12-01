"""Reference TTS: local VOICEVOX engine (preferred) with an automatic
pyopenjtalk fallback. Results are cached on disk as WAV + JSON metadata
(mora timings when known)."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from dataclasses import dataclass

import httpx
import numpy as np
import pyopenjtalk

from .audio import float_to_wav, resample
from .config import TTS_CACHE_DIR, VOICEVOX_SPEAKER, VOICEVOX_TIMEOUT, VOICEVOX_URL
from .target import Target

log = logging.getLogger(__name__)

FALLBACK_SR = 24_000
CACHE_VERSION = 2


@dataclass
class TTSResult:
    wav: bytes
    engine: str                       # "voicevox" | "pyopenjtalk"
    mora_bounds: list[float] | None   # len(morae)+1 boundaries in seconds, if known
    cached: bool = False


# --------------------------------------------------------------------------
# VOICEVOX
# --------------------------------------------------------------------------

_vv_state = {"ok": False, "checked": 0.0, "version": None}
_vv_lock = threading.Lock()


def voicevox_status(max_age: float = 10.0) -> dict:
    with _vv_lock:
        if time.monotonic() - _vv_state["checked"] > max_age:
            try:
                r = httpx.get(f"{VOICEVOX_URL}/version", timeout=0.7)
                _vv_state["ok"] = r.status_code == 200
                _vv_state["version"] = r.json() if r.status_code == 200 else None
            except Exception:
                _vv_state["ok"], _vv_state["version"] = False, None
            _vv_state["checked"] = time.monotonic()
        return {"available": _vv_state["ok"], "version": _vv_state["version"], "url": VOICEVOX_URL}


def aquestalk_kana(target: Target) -> str:
    """VOICEVOX "AquesTalk-like" notation: katakana with ' after the accent
    nucleus. Each phrase needs a nucleus; heiban is written with the mark on
    its last mora (equivalent within an isolated phrase)."""
    parts = []
    phrases = target.phrases
    for idx, ph in enumerate(phrases):
        start = ph["start"]
        end = start + ph["length"]
        if idx == len(phrases) - 1:
            end = len(target.morae)  # particle belongs to the last phrase
        kana = [m.kana for m in target.morae[start:end]]
        nucleus = ph["accent"] if ph["accent"] > 0 else len(kana)
        kana[nucleus - 1] += "'"
        parts.append("".join(kana))
    return "/".join(parts)


def _voicevox_synth(target: Target, speaker: int, speed: float) -> TTSResult:
    with httpx.Client(base_url=VOICEVOX_URL, timeout=VOICEVOX_TIMEOUT) as c:
        r = c.post("/accent_phrases", params={"text": aquestalk_kana(target), "speaker": speaker, "is_kana": "true"})
        r.raise_for_status()
        phrases = r.json()
        q = c.post("/audio_query", params={"text": target.reading, "speaker": speaker})
        q.raise_for_status()
        query = q.json()
        query["accent_phrases"] = phrases
        query["speedScale"] = speed
        query["prePhonemeLength"] = 0.15
        query["postPhonemeLength"] = 0.15
        query["outputSamplingRate"] = 24000
        query["outputStereo"] = False
        s = c.post("/synthesis", params={"speaker": speaker}, json=query)
        s.raise_for_status()
        wav = s.content

    # Mora timings from the query (seconds, before speed scaling).
    t = query["prePhonemeLength"]
    bounds = [t]
    for ph in phrases:
        for m in ph["moras"]:
            t += (m.get("consonant_length") or 0.0) + (m.get("vowel_length") or 0.0)
            bounds.append(t)
        if ph.get("pause_mora"):
            t += ph["pause_mora"].get("vowel_length") or 0.0
            bounds[-1] = t  # absorb the pause into the preceding mora
    bounds = [b / speed for b in bounds]
    if len(bounds) != len(target.morae) + 1:
        log.warning("VOICEVOX mora count %d != target %d", len(bounds) - 1, len(target.morae))
        bounds = None
    return TTSResult(wav=wav, engine="voicevox", mora_bounds=bounds)


# --------------------------------------------------------------------------
# pyopenjtalk fallback
# --------------------------------------------------------------------------

_F_RE = re.compile(r"/F:(\d+)_(\d+)")


def _pyopenjtalk_synth(target: Target, speed: float) -> TTSResult:
    if target.accent_source == "override" and len(target.phrases) == 1:
        # Force a single accent phrase with the requested accent.
        njd = pyopenjtalk.run_frontend(target.reading)
        for i, node in enumerate(njd):
            node["chain_flag"] = -1 if i == 0 else 1
        if njd:
            njd[0]["acc"] = target.accent
        labels = pyopenjtalk.make_label(njd)
        if target.accent == 0:
            labels = [_F_RE.sub(lambda m: f"/F:{m.group(1)}_0", lab) for lab in labels]
        x, sr = pyopenjtalk.synthesize(labels, speed=speed)
    else:
        x, sr = pyopenjtalk.tts(target.text, speed=speed)
    x = np.asarray(x, dtype=np.float64) / 32768.0
    x = resample(x, sr, FALLBACK_SR)
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 0:
        x = x * (0.9 / peak)
    pad = np.zeros(int(0.1 * FALLBACK_SR))
    x = np.concatenate([pad, x, pad])
    return TTSResult(wav=float_to_wav(x, FALLBACK_SR), engine="pyopenjtalk", mora_bounds=None)


# --------------------------------------------------------------------------
# Public API with disk cache
# --------------------------------------------------------------------------

def _cache_key(target: Target, engine: str, speaker: int, speed: float) -> str:
    spec = {
        "v": CACHE_VERSION, "engine": engine, "speaker": speaker if engine == "voicevox" else None,
        "speed": round(speed, 2), "text": target.text, "reading": target.reading,
        "phrases": target.phrases, "source": target.accent_source,
    }
    return hashlib.sha1(json.dumps(spec, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def synthesize(target: Target, speaker: int | None = None, speed: float = 1.0,
               engine: str = "auto") -> TTSResult:
    speaker = VOICEVOX_SPEAKER if speaker is None else int(speaker)
    speed = float(min(max(speed, 0.5), 1.5))
    use_vv = engine == "voicevox" or (engine == "auto" and voicevox_status()["available"])
    eng = "voicevox" if use_vv else "pyopenjtalk"

    key = _cache_key(target, eng, speaker, speed)
    wav_path = TTS_CACHE_DIR / f"{key}.wav"
    meta_path = TTS_CACHE_DIR / f"{key}.json"
    if wav_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        return TTSResult(wav=wav_path.read_bytes(), engine=meta["engine"],
                         mora_bounds=meta.get("mora_bounds"), cached=True)

    if use_vv:
        try:
            res = _voicevox_synth(target, speaker, speed)
        except Exception as exc:
            log.warning("VOICEVOX synthesis failed (%s); falling back to pyopenjtalk", exc)
            _vv_state["checked"] = 0.0
            res = _pyopenjtalk_synth(target, speed)
            key = _cache_key(target, res.engine, speaker, speed)
            wav_path = TTS_CACHE_DIR / f"{key}.wav"
            meta_path = TTS_CACHE_DIR / f"{key}.json"
    else:
        res = _pyopenjtalk_synth(target, speed)

    tmp = wav_path.with_suffix(".tmp")
    tmp.write_bytes(res.wav)
    tmp.replace(wav_path)
    meta_path.write_text(json.dumps({"engine": res.engine, "mora_bounds": res.mora_bounds,
                                     "text": target.text, "reading": target.reading}, ensure_ascii=False))
    return res
