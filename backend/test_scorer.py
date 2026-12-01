"""End-to-end and unit tests for the scorer.

    cd backend && .venv/bin/python -m pytest -q test_scorer.py
    (or simply: .venv/bin/python test_scorer.py)

Learner recordings are simulated deterministically: pyopenjtalk speech is
re-pitched with Praat PSOLA to an exact Tokyo H/L contour (at male/female
pitch and different tempos), so we know the "true" accent of every clip.
ASR tests run only when the Whisper model is already cached
(deploy/install_*.sh pre-downloads it) or JP_TEST_ASR=1 is set.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import parselmouth
import pyopenjtalk
import pytest
from parselmouth.praat import call

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import asr, tts  # noqa: E402
from app.audio import float_to_wav, normalize_to_wav, resample, wav_to_float  # noqa: E402
from app.config import MINIMAL_PAIRS_PATH, MODEL_CACHE_DIR  # noqa: E402
from app.pitch import extract_features  # noqa: E402
from app.scorer import score_audio  # noqa: E402
from app.target import (build_target, hl_pattern, normalize_long_vowels,  # noqa: E402
                        split_morae)

SR = 16000


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def learner_wav(reading: str, accent: int, particle: str | None = "auto", base_hz: float = 120.0,
                tempo: float = 1.0, step_st: float = 5.0) -> bytes:
    """Synthetic learner saying `reading` with an exact H/L pitch pattern."""
    t = build_target(reading, accent, reading, particle)
    x, sr = pyopenjtalk.tts(t.reading)
    x = resample(np.asarray(x, dtype=np.float64) / 32768.0, sr, SR)
    x = np.concatenate([np.zeros(4000), x, np.zeros(4000)])
    snd = parselmouth.Sound(x, SR)
    s, e = extract_features(x, SR).speech
    pat = t.pattern
    b = np.linspace(s, e, len(pat) + 1)
    manip = call(snd, "To Manipulation", 0.01, 60, 600)
    tier = call("Create PitchTier", "target", 0, snd.duration)
    for i, p in enumerate(pat):
        hz = base_hz * 2 ** ((step_st if p == "H" else 0.0) / 12) * 2 ** (-0.4 * i / 12)  # slight declination
        call(tier, "Add point", b[i] + 0.3 * (b[i + 1] - b[i]), hz)
        call(tier, "Add point", b[i] + 0.8 * (b[i + 1] - b[i]), hz)
    call([tier, manip], "Replace pitch tier")
    out = call(manip, "Get resynthesis (overlap-add)")
    if tempo != 1.0:
        out = call(out, "Lengthen (overlap-add)", 60, 600, tempo)
    y = out.values[0]
    return float_to_wav(0.8 * y / np.max(np.abs(y)), SR)


def to_webm(wav: bytes) -> bytes:
    """Encode like the browser's Data Saver mode (Opus 24 kbps in WebM)."""
    p = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-c:a", "libopus",
                        "-b:a", "24k", "-f", "webm", "pipe:1"], input=wav, capture_output=True, check=True)
    return p.stdout


def asr_model_cached() -> bool:
    return any(MODEL_CACHE_DIR.glob("models--*kotoba-whisper*/snapshots/*/model.bin"))


# ----------------------------------------------------------------------------
# target / kana
# ----------------------------------------------------------------------------

def test_hl_patterns():
    assert hl_pattern(2, 1, 1) == ["H", "L", "L"]   # 箸が atamadaka
    assert hl_pattern(2, 2, 1) == ["L", "H", "L"]   # 橋が odaka
    assert hl_pattern(2, 0, 1) == ["L", "H", "H"]   # 端が heiban
    assert hl_pattern(4, 2) == ["L", "H", "L", "L"]  # nakadaka


def test_build_target_odaka_gets_ga():
    t = build_target("橋", 2, "はし")
    assert t.text == "橋が" and t.particle == "が"
    assert t.pattern == ["L", "H", "L"] and t.accent_type == "odaka"
    t0 = build_target("端", 0, "はし")
    assert t0.particle is None and t0.pattern == ["L", "H"]
    t0p = build_target("端", 0, "はし", particle="が")
    assert t0p.pattern == ["L", "H", "H"]


def test_mora_kinds():
    t = build_target("おばあさん", 2)
    assert [m.kana for m in t.morae] == ["オ", "バ", "ー", "サ", "ン"]
    assert [m.kind for m in t.morae] == ["normal", "normal", "long", "normal", "nasal"]
    k = build_target("切手", 0, "きって")
    assert [m.kind for m in k.morae] == ["normal", "sokuon", "normal"]
    assert build_target("東京").word_morae == 4


def test_kana_utils():
    assert split_morae("きゃっきゅー") == ["キャ", "ッ", "キュ", "ー"]
    assert normalize_long_vowels(split_morae("おばあさん")) == ["オ", "バ", "ー", "サ", "ン"]
    assert normalize_long_vowels(split_morae("とうきょう")) == ["ト", "ー", "キョ", "ー"]


def test_spelling_words_for_romaji():
    assert build_target("東京に行きます").spelling == ["トウキョウ", "ニ", "イキマス"]
    assert build_target("先生").spelling == ["センセイ"]              # spelling, not センセー
    assert build_target("学生です").spelling == ["ガクセイ", "デス"]
    assert build_target("私は学校へ行った").spelling == ["ワタシ", "ワ", "ガッコウ", "エ", "イッタ"]
    assert build_target("橋", 2, "はし").spelling == ["ハシ", "ガ"]


def test_minimal_pairs_json_valid():
    data = json.loads(MINIMAL_PAIRS_PATH.read_text(encoding="utf-8"))
    n = 0
    for cat in data["categories"]:
        for pair in cat["pairs"]:
            part = {"auto": "auto", "none": None}.get(pair.get("particle", "auto"), pair.get("particle"))
            for w in pair["words"]:
                t = build_target(w["surface"], w["accent"], w["reading"], part)
                assert t.word_morae == len(split_morae(w["reading"])), w
                assert {"en", "de"} <= set(w["meaning"])
                n += 1
    assert n >= 30


def test_compare_kana_errors():
    tgt = [m.kana for m in build_target("おばあさん", 2).morae]
    r = asr.compare_kana(tgt, "おばさん")
    assert [e["type"] for e in r["errors"]] == ["long_vowel_missing"] and r["score"] == 80.0
    r = asr.compare_kana([m.kana for m in build_target("切手", 0, "きって").morae], "来て")
    assert [e["type"] for e in r["errors"]] == ["sokuon_missing"]
    assert asr.compare_kana(tgt, "おばあさん")["match"]
    # repetition artifact is collapsed only when that matches the target better
    assert asr.compare_kana(tgt, "おばあさんおばあさん")["match"]
    koko = [m.kana for m in build_target("ここ", 0).morae]
    assert asr.compare_kana(koko, "ここ")["match"]
    assert not asr.compare_kana([m.kana for m in build_target("こ", 1, "こ", None).morae], "ここ")["match"]


# ----------------------------------------------------------------------------
# audio
# ----------------------------------------------------------------------------

def test_normalize_webm_and_wav_to_16k_mono_pcm():
    sr = 44100
    tt = np.arange(int(0.5 * sr)) / sr
    stereo = np.stack([0.3 * np.sin(2 * np.pi * 220 * tt), 0.3 * np.sin(2 * np.pi * 330 * tt)], axis=1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(sr)
        wf.writeframes((stereo * 32767).astype("<i2").tobytes())
    for data in (buf.getvalue(), to_webm(buf.getvalue())):
        out = normalize_to_wav(data)
        with wave.open(io.BytesIO(out)) as wf:
            pass
        x, osr = wav_to_float(out)
        assert osr == 16000 and abs(len(x) / osr - 0.5) < 0.05
        assert out[22:24] == (1).to_bytes(2, "little")      # mono
        assert out[34:36] == (16).to_bytes(2, "little")     # 16-bit


def test_tts_fallback_and_cache():
    t = build_target("橋", 2, "はし")
    a = tts.synthesize(t, engine="pyopenjtalk")
    assert a.engine == "pyopenjtalk" and a.wav[:4] == b"RIFF"
    b = tts.synthesize(t, engine="pyopenjtalk")
    assert b.cached and b.wav == a.wav


# ----------------------------------------------------------------------------
# pitch scoring
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("base_hz,tempo", [(110.0, 1.0), (220.0, 1.25)])
def test_hashi_triple_detection(base_hz, tempo):
    """Each recording should score best against its own accent and be
    detected as that accent — for male/female voices and slower speech."""
    for true_acc in (1, 2, 0):
        wav = learner_wav("はし", true_acc, particle="が", base_hz=base_hz, tempo=tempo)
        scores = {}
        for tgt_acc in (1, 2, 0):
            r = score_audio(wav, "はし", tgt_acc, "はし", use_asr=False, particle="が")
            scores[tgt_acc] = r["scores"]["pitch"]
        assert r["detected"]["accent"] == true_acc, (true_acc, r["detected"])
        assert scores[true_acc] >= 85, scores
        assert all(scores[true_acc] - v >= 25 for a, v in scores.items() if a != true_acc), scores


@pytest.mark.parametrize("reading,accents", [("あめ", (1, 0)), ("おばあさん", (2, 0)), ("きって", (0, 1)), ("にほん", (1, 2))])
def test_other_words(reading, accents):
    for true_acc in accents:
        wav = learner_wav(reading, true_acc, particle="が")
        r = score_audio(wav, reading, true_acc, reading, use_asr=False, particle="が")
        assert r["detected"]["accent"] == true_acc, (reading, true_acc, r["detected"])
        assert r["scores"]["pitch"] >= 80


def test_full_response_shape_from_webm():
    wav = learner_wav("はし", 2, particle="auto")
    r = score_audio(normalize_to_wav(to_webm(wav)), "橋", 2, "はし", use_asr=False)
    assert r["target"]["text"] == "橋が"
    assert len(r["morae"]) == 3 and len(r["target_levels"]) == 3
    assert r["alignment"] in ("dtw", "isochronous")
    assert r["contour"] and all(0 <= p[0] <= 3 for p in r["contour"])
    assert r["scores"]["pitch"] >= 80 and r["scores"]["overall"] is not None
    for f in r["feedback"]:
        assert f["en"] and f["de"]


def test_wrong_accent_feedback_bilingual():
    wav = learner_wav("はし", 1, particle="が")                    # says 箸が
    r = score_audio(wav, "はし", 2, "はし", use_asr=False, particle="が")  # target 橋が
    codes = {f["code"] for f in r["feedback"]}
    assert "accent_mismatch" in codes
    fb = next(f for f in r["feedback"] if f["code"] == "accent_mismatch")
    assert "atamadaka" in fb["en"] and "Atamadaka" in fb["de"]


def test_silence_is_no_speech():
    r = score_audio(float_to_wav(np.random.default_rng(0).normal(0, 1e-4, SR), SR), "橋", 2, "はし", use_asr=False)
    assert r["audio"]["no_speech"] and r["feedback"][0]["code"] == "no_speech"
    assert r["scores"]["overall"] is None


# ----------------------------------------------------------------------------
# ASR (optional)
# ----------------------------------------------------------------------------

@pytest.mark.skipif(not (asr_model_cached() or os.environ.get("JP_TEST_ASR") == "1"),
                    reason="Whisper model not cached (run deploy/install_mac.sh)")
def test_asr_kana_check():
    x, sr = pyopenjtalk.tts("おばさん")
    wav = float_to_wav(resample(np.asarray(x) / 32768.0, sr, SR), SR)
    r = score_audio(wav, "おばあさん", 2, None, use_asr=True)
    assert r["kana"] is not None, r["asr_status"]
    assert "long_vowel_missing" in [e["type"] for e in r["kana"]["errors"]]
    assert any(f["code"] == "long_vowel_missing" for f in r["feedback"])


@pytest.mark.skipif(not (asr_model_cached() or os.environ.get("JP_TEST_ASR") == "1"),
                    reason="Whisper model not cached (run deploy/install_mac.sh)")
def test_api_fast_mode_two_phase():
    """mode=fast: pitch result first (kana pending), final result via job."""
    from fastapi.testclient import TestClient

    os.environ["JP_ASR_PRELOAD"] = "0"
    from app.main import app

    x, sr = pyopenjtalk.tts("おばさん")
    wav = float_to_wav(resample(np.asarray(x) / 32768.0, sr, SR), SR)
    with TestClient(app) as c:
        r = c.post("/api/score", files={"audio": ("r.wav", wav, "audio/wav")},
                   data={"text": "おばあさん", "accent": "2", "mode": "fast"})
        first = r.json()
        assert r.status_code == 200 and first["kana_pending"] and first["job"]
        assert first["scores"]["pitch"] is not None and first["scores"]["kana"] is None
        assert first["scores"]["overall"] is None
        assert not any(f["code"] in ("great", "good") for f in first["feedback"])
        assert "asr" not in first["timings"] and "decode" in first["timings"]

        final = c.get(f"/api/score/{first['job']}").json()
        assert not final["kana_pending"] and final["kana"] is not None
        assert "long_vowel_missing" in [e["type"] for e in final["kana"]["errors"]]
        assert final["scores"]["overall"] is not None and final["timings"]["asr"] > 0
        assert c.get(f"/api/score/{first['job']}").status_code == 200   # retry-safe
        assert c.get("/api/score/doesnotexist").status_code == 404

        # asr disabled -> nothing pending even in fast mode
        r = c.post("/api/score", files={"audio": ("r.wav", wav, "audio/wav")},
                   data={"text": "おばあさん", "accent": "2", "mode": "fast", "asr": "false"}).json()
        assert not r["kana_pending"] and "job" not in r


# ----------------------------------------------------------------------------
# HTTP API
# ----------------------------------------------------------------------------

def test_api_endpoints():
    from fastapi.testclient import TestClient

    os.environ["JP_ASR_PRELOAD"] = "0"
    from app.main import app

    with TestClient(app) as c:
        h = c.get("/api/health").json()
        assert h["status"] == "ok" and h["ffmpeg"] is True
        assert c.get("/api/pairs").json()["categories"]
        tj = c.get("/api/target", params={"text": "橋", "accent": 2, "reading": "はし"}).json()
        assert tj["pattern"] == ["L", "H", "L"]
        r = c.get("/api/tts", params={"text": "橋", "accent": 2, "reading": "はし", "engine": "pyopenjtalk"})
        assert r.status_code == 200 and r.headers["content-type"] == "audio/wav" and r.content[:4] == b"RIFF"

        webm = to_webm(learner_wav("はし", 2))
        r = c.post("/api/score", files={"audio": ("rec.webm", webm, "audio/webm")},
                   data={"text": "橋", "accent": "2", "reading": "はし", "asr": "false"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["upload"]["bytes"] < 20_000  # data-saver sized
        assert body["scores"]["pitch"] >= 80

        bad = c.post("/api/score", files={"audio": ("x.txt", b"hello", "text/plain")}, data={"text": "橋"})
        assert bad.status_code == 415
        garbage = c.post("/api/score", files={"audio": ("x.wav", b"RIFFnope", "audio/wav")}, data={"text": "橋"})
        assert garbage.status_code == 400

        for origin in ("http://localhost:3000", "http://192.168.1.50:3000", "https://jp-trainer.local:3000"):
            pre = c.options("/api/score", headers={"Origin": origin, "Access-Control-Request-Method": "POST"})
            assert pre.headers.get("access-control-allow-origin") == origin, origin
        pre = c.options("/api/score", headers={"Origin": "https://evil.example.com", "Access-Control-Request-Method": "POST"})
        assert "access-control-allow-origin" not in pre.headers


def test_ui_proxy_single_origin():
    """The UI server proxies /api to the backend so one origin/port (e.g. one
    Pangolin resource) serves everything."""
    import importlib.util
    import socket
    import threading
    import time
    import urllib.request
    from urllib.parse import urlsplit

    import uvicorn

    def free_port() -> int:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    os.environ["JP_ASR_PRELOAD"] = "0"
    from app.main import app

    api_port, ui_port = free_port(), free_port()
    # loop="asyncio": plain asyncio shuts down cleanly from a worker thread.
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=api_port, log_level="warning", loop="asyncio"))
    api_thread = threading.Thread(target=server.run, daemon=True)
    api_thread.start()

    spec = importlib.util.spec_from_file_location("serve", Path(__file__).resolve().parent.parent / "frontend" / "serve.py")
    serve = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(serve)
    serve.Handler.upstream = urlsplit(f"http://127.0.0.1:{api_port}")
    os.environ["JP_UI_QUIET"] = "1"
    ui = serve.make_server("127.0.0.1", ui_port)
    ui_thread = threading.Thread(target=ui.serve_forever, daemon=True)
    ui_thread.start()
    try:
        base = f"http://127.0.0.1:{ui_port}"
        for _ in range(100):
            try:
                with urllib.request.urlopen(base + "/api/health", timeout=2) as r:
                    assert json.load(r)["status"] == "ok"
                break
            except OSError:
                time.sleep(0.05)
        with urllib.request.urlopen(base + "/", timeout=5) as r:
            assert b"app.js" in r.read()

        # multipart upload through the proxy
        boundary = "----jptest"
        webm = to_webm(learner_wav("はし", 2))
        parts = []
        for k, v in {"text": "橋", "accent": "2", "reading": "はし", "asr": "false"}.items():
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="audio"; filename="r.webm"\r\n'
                     f"Content-Type: audio/webm\r\n\r\n".encode() + webm + b"\r\n")
        body = b"".join(parts) + f"--{boundary}--\r\n".encode()
        req = urllib.request.Request(base + "/api/score", data=body, method="POST",
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            res = json.load(r)
        assert res["scores"]["pitch"] >= 80 and res["target"]["text"] == "橋が"

        with urllib.request.urlopen(base + "/api/tts?text=%E6%A9%8B&engine=pyopenjtalk", timeout=30) as r:
            assert r.headers["Content-Type"] == "audio/wav" and r.headers["X-TTS-Engine"] == "pyopenjtalk"

        # upstream down -> clean 502 JSON
        serve.Handler.upstream = urlsplit(f"http://127.0.0.1:{free_port()}")
        try:
            urllib.request.urlopen(base + "/api/health", timeout=5)
            raise AssertionError("expected 502")
        except urllib.error.HTTPError as e:
            assert e.code == 502
    finally:
        # Stop both servers and wait for their threads; leaving uvicorn's event
        # loop running into interpreter shutdown can segfault (exit code 139).
        ui.shutdown()
        ui.server_close()
        ui_thread.join(timeout=10)
        server.should_exit = True
        api_thread.join(timeout=10)
        assert not api_thread.is_alive() and not ui_thread.is_alive()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
