"""Orchestrates a full scoring pass: normalise audio, build the target,
render/cache the reference, align, score pitch/kana/duration and build
feedback."""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass

import numpy as np

from . import asr, tts
from .audio import resample, wav_to_float
from .config import ASR_ENABLED, SAMPLE_RATE
from .feedback import build_feedback
from .pitch import (MoraResult, Features, contour_points, duration_checks, extract_features,
                    isochronous_bounds, map_bounds, mora_levels, mora_weights, overall, score_pattern)
from .target import Target, accent_type, build_target

log = logging.getLogger(__name__)

_ref_cache: dict[str, tuple[Features, list[float], str]] = {}


def reference(target: Target) -> tuple[Features, list[float], str]:
    """Reference features + mora boundaries (seconds) for `target`."""
    key = f"{target.text}|{target.reading}|{target.phrases}|{tts.voicevox_status()['available']}"
    if key in _ref_cache:
        return _ref_cache[key]
    res = tts.synthesize(target)
    x, sr = wav_to_float(res.wav)
    x = resample(x, sr, SAMPLE_RATE)
    feat = extract_features(x, SAMPLE_RATE)
    if res.mora_bounds and len(res.mora_bounds) == len(target.morae) + 1:
        bounds = list(res.mora_bounds)
    else:
        region = feat.speech or (0.0, feat.duration)
        bounds = isochronous_bounds(region, len(target.morae))
    if len(_ref_cache) > 256:
        _ref_cache.clear()
    _ref_cache[key] = (feat, bounds, res.engine)
    return feat, bounds, res.engine


@dataclass
class Analysis:
    """Acoustic part of a scoring pass (fast). The ASR kana check runs
    separately so the pitch result can be returned immediately."""
    target: Target
    x: np.ndarray
    audio_info: dict
    morae: list[MoraResult]
    contour: list
    detected: dict | None
    scores: dict
    engine: str | None
    alignment: str
    timings: dict
    t0: float


def analyze(wav16k: bytes, text: str, accent: int | None = None, reading: str | None = None,
            particle: str | None = "auto") -> Analysis:
    t0 = time.monotonic()
    timings: dict[str, float] = {}
    target = build_target(text, accent, reading, particle)
    x, sr = wav_to_float(wav16k)
    if sr != SAMPLE_RATE:
        x = resample(x, sr, SAMPLE_RATE)
    user = extract_features(x, SAMPLE_RATE)
    timings["features"] = time.monotonic() - t0

    audio_info = {
        "duration": round(user.duration, 2),
        "peak": round(user.peak, 3),
        "clipped_ratio": round(user.clipped_ratio, 4),
        "speech": [round(v, 3) for v in user.speech] if user.speech else None,
        "median_f0": round(user.median_f0, 1) if user.median_f0 else None,
        "no_speech": user.speech is None or user.median_f0 is None,
    }

    morae_out: list[MoraResult] = []
    contour: list = []
    detected = None
    scores: dict[str, float | None] = {"overall": None, "pitch": None, "kana": None, "duration": None}
    engine = None
    alignment = "none"

    if not audio_info["no_speech"]:
        t1 = time.monotonic()
        try:
            ref, ref_bounds, engine = reference(target)
            bounds = map_bounds(user, ref, ref_bounds)
            alignment = "dtw" if bounds else alignment
        except Exception as exc:  # reference TTS must never break scoring
            log.warning("reference alignment failed: %s", exc)
            bounds = None
        if not bounds:
            bounds = isochronous_bounds(user.speech, len(target.morae))
            alignment = "isochronous"
        timings["align"] = time.monotonic() - t1

        lv = mora_levels(user, bounds)
        levels = [v for v, _ in lv]
        scorable = [m.kind != "sokuon" and not m.devoiced for m in target.morae]
        sc, trans = score_pattern(levels, target.pattern, scorable)
        for i, m in enumerate(target.morae):
            morae_out.append(MoraResult(
                index=i, kana=m.kana, kind=m.kind, target=m.pitch,
                start=round(bounds[i], 3), end=round(bounds[i + 1], 3),
                level=None if levels[i] is None else round(levels[i], 2),
                voiced_ratio=round(lv[i][1], 2),
                score=None if sc[i] is None else round(sc[i], 1),
                transition=trans[i][0], delta=trans[i][1]))
        duration_checks(morae_out)
        contour = contour_points(user, bounds)
        ov = overall(sc, mora_weights(target.pattern))
        scores["pitch"] = None if ov is None else round(ov, 1)

        # Which accent did the learner actually produce?
        cands = {}
        for a, pat in target.candidate_patterns().items():
            s, _ = score_pattern(levels, pat, scorable)
            o = overall(s, mora_weights(pat))
            if o is not None:
                cands[a] = round(o, 1)
        if cands:
            best = max(cands, key=lambda a: (cands[a], a == target.accent))
            margin = cands[best] - cands.get(target.accent, 0.0)
            n = target.word_morae
            detected = {"accent": best, "type": accent_type(n, best), "margin": round(margin, 1),
                        "pattern": target.candidate_patterns()[best], "candidates": cands}

        n_issues = sum(len(m.issues) for m in morae_out)
        scores["duration"] = round(max(0.0, 100.0 - 34.0 * n_issues), 1)

    return Analysis(target=target, x=x, audio_info=audio_info, morae=morae_out, contour=contour,
                    detected=detected, scores=scores, engine=engine, alignment=alignment,
                    timings=timings, t0=t0)


def wants_asr(a: Analysis) -> bool:
    return ASR_ENABLED and not a.audio_info["no_speech"]


def run_asr(a: Analysis) -> dict | None:
    """Slow part: Whisper transcript -> mora-level kana comparison."""
    t2 = time.monotonic()
    try:
        hyp = asr.transcribe(a.x)
    except Exception as exc:
        log.warning("ASR failed: %s", exc)
        hyp = None
    a.timings["asr"] = time.monotonic() - t2
    if hyp is None:
        return None
    return asr.compare_kana([m.kana for m in a.target.morae], hyp, particle=bool(a.target.particle))


def build_result(a: Analysis, kana: dict | None = None, pending: bool = False) -> dict:
    """Assemble the API response. `pending=True` marks a pitch-only result
    whose kana check is still running."""
    scores = dict(a.scores)
    if kana is not None:
        scores["kana"] = kana["score"]
    if not a.audio_info["no_speech"] and not pending:
        parts = [(scores["pitch"], 0.6), (scores["kana"], 0.3), (scores["duration"], 0.1)]
        parts = [(v, w) for v, w in parts if v is not None]
        if parts:
            scores["overall"] = round(sum(v * w for v, w in parts) / sum(w for _, w in parts), 1)

    fb = build_feedback(audio=a.audio_info, target=a.target, morae=a.morae, detected=a.detected,
                        kana=kana, scores=scores, final=not pending)

    # Target contour for drawing (semitones, scaled to the learner's range)
    lv_vals = [m.level for m in a.morae if m.level is not None]
    if len(lv_vals) >= 2:
        center = float(np.mean(lv_vals))
        span = float(np.clip(np.percentile(lv_vals, 90) - np.percentile(lv_vals, 10), 3.0, 8.0))
    else:
        center, span = 0.0, 4.0
    target_levels = [round(center + (span / 2 if p == "H" else -span / 2), 2) for p in a.target.pattern]

    timings = dict(a.timings)
    timings["total"] = time.monotonic() - a.t0
    return {
        "target": a.target.to_dict(),
        "reference_engine": a.engine,
        "alignment": a.alignment,
        "audio": a.audio_info,
        "scores": scores,
        "detected": a.detected,
        "morae": [asdict(m) for m in a.morae],
        "contour": a.contour,
        "target_levels": target_levels,
        "kana": kana,
        "kana_pending": pending,
        "asr_status": asr.status()["status"],
        "feedback": fb,
        "timings": {k: round(v, 3) for k, v in timings.items()},
    }


def score_audio(wav16k: bytes, text: str, accent: int | None = None, reading: str | None = None,
                use_asr: bool = True, particle: str | None = "auto") -> dict:
    """Complete (synchronous) scoring pass: acoustic analysis + kana check."""
    a = analyze(wav16k, text, accent, reading, particle)
    kana = run_asr(a) if use_asr and wants_asr(a) else None
    return build_result(a, kana)
