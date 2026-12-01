"""Acoustic analysis and deterministic pitch-accent scoring.

Pipeline
  1. F0 with Praat (parselmouth) autocorrelation, octave-jump cleanup.
  2. Speech region from the intensity contour.
  3. Speaker normalisation: semitones relative to the speaker's median F0.
  4. Mora segmentation: reference mora boundaries (exact from VOICEVOX, or
     isochronous over the reference speech region) are mapped onto the
     learner's audio with MFCC dynamic time warping.
  5. Per-mora pitch level (median semitone over the mora core) scored
     against the target H/L pattern: 60 % transition (rise/fall/flat relative
     to the previous voiced mora) + 40 % level (H above L morae).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import parselmouth

PITCH_FLOOR = 70.0
PITCH_CEILING = 600.0
FRAME = 0.01


# --------------------------------------------------------------------------
# Feature extraction
# --------------------------------------------------------------------------

@dataclass
class Features:
    sr: int
    duration: float
    times: np.ndarray        # pitch frame times
    f0: np.ndarray           # Hz, 0 = unvoiced
    int_times: np.ndarray
    intensity: np.ndarray    # dB
    speech: tuple[float, float] | None
    mfcc_times: np.ndarray
    mfcc: np.ndarray         # frames x coeffs (CMN applied)
    peak: float
    clipped_ratio: float
    median_f0: float | None = None
    st: np.ndarray = field(default_factory=lambda: np.zeros(0))  # semitones re median, nan unvoiced


def _octave_fix(f0: np.ndarray) -> np.ndarray:
    """Fold isolated octave jumps back towards the local median."""
    f = f0.copy()
    voiced = f > 0
    if voiced.sum() < 5:
        return f
    idx = np.where(voiced)[0]
    lf = np.log2(f[idx])
    k = 7
    for n, i in enumerate(idx):
        lo, hi = max(0, n - k), min(len(idx), n + k + 1)
        med = np.median(lf[lo:hi])
        d = lf[n] - med
        if d > 0.75:
            f[i] = f[i] / 2.0
        elif d < -0.75:
            f[i] = f[i] * 2.0
    # remove remaining single-frame spikes (> 4 st from both neighbours)
    st = np.where(f > 0, 12 * np.log2(np.maximum(f, 1e-9)), np.nan)
    for i in range(1, len(f) - 1):
        if f[i] > 0 and f[i - 1] > 0 and f[i + 1] > 0:
            if abs(st[i] - st[i - 1]) > 4 and abs(st[i] - st[i + 1]) > 4:
                f[i] = 0.0
    return f


def _speech_region(times: np.ndarray, db: np.ndarray) -> tuple[float, float] | None:
    if len(db) == 0 or not np.isfinite(db).any():
        return None
    db = np.where(np.isfinite(db), db, -100.0)
    peak = float(db.max())
    floor = float(np.percentile(db, 10))
    if peak - floor < 10:  # no clear speech above background
        return None
    thr = max(peak - 28.0, floor + 0.45 * (peak - floor))
    active = db > thr
    # Merge gaps shorter than 0.35 s (っ closures, devoiced vowels).
    segs = []
    start = None
    for i, a in enumerate(active):
        if a and start is None:
            start = i
        elif not a and start is not None:
            segs.append([start, i - 1])
            start = None
    if start is not None:
        segs.append([start, len(active) - 1])
    if not segs:
        return None
    merged = [segs[0]]
    dt = float(times[1] - times[0]) if len(times) > 1 else FRAME
    for s, e in segs[1:]:
        if (s - merged[-1][1]) * dt < 0.35:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    # pick the segment with the most energy
    best = max(merged, key=lambda se: float(np.sum(10 ** (db[se[0]:se[1] + 1] / 10))))
    t0, t1 = float(times[best[0]]) - 0.03, float(times[best[1]]) + 0.03
    if t1 - t0 < 0.12:
        return None
    return max(0.0, t0), t1


def extract_features(x: np.ndarray, sr: int) -> Features:
    x = np.asarray(x, dtype=np.float64)
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    clipped = float(np.mean(np.abs(x) > 0.985)) if len(x) else 0.0
    if len(x) < int(0.2 * sr):
        x = np.concatenate([x, np.zeros(int(0.2 * sr) - len(x))])
    snd = parselmouth.Sound(x, sampling_frequency=sr)

    pitch = snd.to_pitch_ac(time_step=FRAME, pitch_floor=PITCH_FLOOR, pitch_ceiling=PITCH_CEILING,
                            very_accurate=False, octave_jump_cost=0.5, voiced_unvoiced_cost=0.2)
    f0 = _octave_fix(pitch.selected_array["frequency"])
    times = pitch.xs()

    inten = snd.to_intensity(minimum_pitch=PITCH_FLOOR, time_step=FRAME, subtract_mean=False)
    int_times = inten.xs()
    db = inten.values[0]
    speech = _speech_region(int_times, db)

    mf = snd.to_mfcc(number_of_coefficients=12, window_length=0.025, time_step=FRAME)
    m = mf.to_array().T[:, 1:]  # drop c0 (energy)
    m = m - m.mean(axis=0, keepdims=True)
    delta = np.gradient(m, axis=0) if len(m) > 2 else np.zeros_like(m)
    mfcc = np.hstack([m, 0.5 * delta])

    feat = Features(sr=sr, duration=len(x) / sr, times=times, f0=f0, int_times=int_times,
                    intensity=db, speech=speech, mfcc_times=mf.xs(), mfcc=mfcc,
                    peak=peak, clipped_ratio=clipped)

    # Speaker normalisation (semitones re. median F0 inside the speech region)
    sel = f0 > 0
    if speech:
        sel &= (times >= speech[0]) & (times <= speech[1])
    if sel.sum() >= 3:
        med = float(np.median(f0[sel]))
        feat.median_f0 = med
        st = np.full(len(f0), np.nan)
        st[f0 > 0] = 12.0 * np.log2(f0[f0 > 0] / med)
        feat.st = st
    else:
        feat.st = np.full(len(f0), np.nan)
    return feat


# --------------------------------------------------------------------------
# Alignment
# --------------------------------------------------------------------------

def dtw_path(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Classic DTW (steps (1,0),(0,1),(1,1), diagonal weighted 1) on Euclidean
    frame distances. Returns an array of (i, j) pairs."""
    n, m = len(a), len(b)
    cost = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2))
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        prev = D[i - 1]
        row = D[i]
        ci = cost[i - 1]
        diag_or_up = np.minimum(prev[1:], prev[:-1])  # D[i-1,j], D[i-1,j-1]
        for j in range(1, m + 1):
            v = diag_or_up[j - 1]
            left = row[j - 1]
            row[j] = ci[j - 1] + (v if v < left else left)
    # backtrack
    i, j = n, m
    path = [(i - 1, j - 1)]
    while i > 1 or j > 1:
        if i == 1:
            j -= 1
        elif j == 1:
            i -= 1
        else:
            k = int(np.argmin((D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])))
            if k == 0:
                i, j = i - 1, j - 1
            elif k == 1:
                i -= 1
            else:
                j -= 1
        path.append((i - 1, j - 1))
    return np.array(path[::-1])


def _region_frames(times: np.ndarray, region: tuple[float, float]) -> np.ndarray:
    return np.where((times >= region[0]) & (times <= region[1]))[0]


def isochronous_bounds(region: tuple[float, float], n: int) -> list[float]:
    return list(np.linspace(region[0], region[1], n + 1))


def map_bounds(user: Features, ref: Features, ref_bounds: list[float]) -> list[float] | None:
    """Warp reference mora boundaries onto the learner's time axis."""
    if not user.speech or not ref.speech:
        return None
    ui = _region_frames(user.mfcc_times, user.speech)
    ri = _region_frames(ref.mfcc_times, ref.speech)
    if len(ui) < 5 or len(ri) < 5:
        return None
    path = dtw_path(ref.mfcc[ri], user.mfcc[ui])
    rt = ref.mfcc_times[ri]
    ut = user.mfcc_times[ui]
    out = []
    for b in ref_bounds:
        b = min(max(b, rt[0]), rt[-1])
        r = int(np.argmin(np.abs(rt - b)))
        us = path[path[:, 0] == r, 1]
        out.append(float(np.mean(ut[us])) if len(us) else float(np.interp(b, rt, np.linspace(ut[0], ut[-1], len(rt)))))
    out[0], out[-1] = user.speech[0] + 0.03, user.speech[1] - 0.03
    # enforce monotonic, minimum 30 ms per mora
    for k in range(1, len(out)):
        out[k] = max(out[k], out[k - 1] + 0.03)
    return out


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

@dataclass
class MoraResult:
    index: int
    kana: str
    kind: str
    target: str
    start: float
    end: float
    level: float | None = None        # semitones re. speaker median
    voiced_ratio: float = 0.0
    score: float | None = None        # 0..100, None = not scorable
    transition: str | None = None     # expected: rise | fall | flat (vs previous scored mora)
    delta: float | None = None        # observed semitone change vs previous scored mora
    duration_ratio: float | None = None
    issues: list[str] = field(default_factory=list)


def mora_levels(feat: Features, bounds: list[float]) -> list[tuple[float | None, float]]:
    out = []
    for s, e in zip(bounds[:-1], bounds[1:]):
        d = e - s
        sel = (feat.times >= s + 0.25 * d) & (feat.times <= e - 0.1 * d)
        allsel = (feat.times >= s) & (feat.times <= e)
        st = feat.st[sel]
        st = st[np.isfinite(st)]
        if len(st) < 2:
            st = feat.st[allsel]
            st = st[np.isfinite(st)]
        n_all = int(allsel.sum())
        vr = float(np.isfinite(feat.st[allsel]).sum() / n_all) if n_all else 0.0
        out.append((float(np.median(st)) if len(st) >= 2 else None, vr))
    return out


def _clip01(v: float) -> float:
    return float(min(1.0, max(0.0, v)))


def _transition_score(expected: str, delta: float) -> float:
    if expected == "rise":
        return _clip01((delta + 0.5) / 2.5)      # ≥ +2 st full credit
    if expected == "fall":
        return _clip01((-delta + 0.5) / 2.5)     # ≤ −2 st full credit
    return _clip01(1.0 - (abs(delta) - 1.0) / 2.0)  # within ±1 st full credit


def score_pattern(levels: list[float | None], pattern: list[str], scorable: list[bool]) -> tuple[list[float | None], list[tuple[str | None, float | None]]]:
    """Per-mora 0..100 scores of `levels` against an H/L `pattern`."""
    idx = [i for i, (lv, ok) in enumerate(zip(levels, scorable)) if ok and lv is not None]
    scores: list[float | None] = [None] * len(levels)
    trans: list[tuple[str | None, float | None]] = [(None, None)] * len(levels)
    hs = [levels[i] for i in idx if pattern[i] == "H"]
    ls = [levels[i] for i in idx if pattern[i] == "L"]
    for n, i in enumerate(idx):
        lv = levels[i]
        # level component
        if pattern[i] == "H" and ls:
            lev = _clip01((lv - np.mean(ls) + 0.5) / 2.5)
        elif pattern[i] == "L" and hs:
            lev = _clip01((np.mean(hs) - lv + 0.5) / 2.5)
        else:
            lev = 1.0
        if n == 0:
            scores[i] = 100.0 * lev
            continue
        j = idx[n - 1]
        exp = "rise" if (pattern[j], pattern[i]) == ("L", "H") else "fall" if (pattern[j], pattern[i]) == ("H", "L") else "flat"
        d = lv - levels[j]
        tr = _transition_score(exp, d)
        trans[i] = (exp, round(float(d), 2))
        scores[i] = 100.0 * (0.6 * tr + 0.4 * lev)
    return scores, trans


DROP_WEIGHT = 3.0


def mora_weights(pattern: list[str]) -> list[float]:
    """The accent drop (H→L) is what distinguishes Tokyo accent types, so the
    mora where it happens — or, for heiban, the final mora where an odaka
    word would drop — counts triple."""
    w = [1.0] * len(pattern)
    drops = [i for i in range(1, len(pattern)) if pattern[i - 1] == "H" and pattern[i] == "L"]
    for i in drops:
        w[i] = DROP_WEIGHT
    if not drops and len(pattern) >= 2:
        w[-1] = DROP_WEIGHT
    return w


def overall(scores: list[float | None], weights: list[float] | None = None) -> float | None:
    weights = weights or [1.0] * len(scores)
    pairs = [(s, w) for s, w in zip(scores, weights) if s is not None]
    if not pairs:
        return None
    return float(sum(s * w for s, w in pairs) / sum(w for _, w in pairs))


def contour_points(feat: Features, bounds: list[float]) -> list[list[float | None]]:
    """Learner F0 on a mora-index x axis: [[x, semitones|None], ...]."""
    pts: list[list[float | None]] = []
    b = np.asarray(bounds)
    for t, st in zip(feat.times, feat.st):
        if t < b[0] or t > b[-1]:
            continue
        k = int(np.clip(np.searchsorted(b, t, side="right") - 1, 0, len(b) - 2))
        x = k + (t - b[k]) / max(b[k + 1] - b[k], 1e-6)
        pts.append([round(float(x), 3), None if not np.isfinite(st) else round(float(st), 2)])
    return pts


def duration_checks(results: list[MoraResult]) -> None:
    durs = [r.end - r.start for r in results]
    normal = [d for d, r in zip(durs, results) if r.kind == "normal"]
    ref = float(np.median(normal)) if normal else float(np.median(durs))
    last = len(results) - 1
    for k, (r, d) in enumerate(zip(results, durs)):
        r.duration_ratio = round(d / ref, 2) if ref > 0 else None
        if r.duration_ratio is None:
            continue
        if r.kind == "long" and r.duration_ratio < 0.5:
            r.issues.append("long_vowel_short")
        elif r.kind == "sokuon" and r.duration_ratio < 0.4:
            r.issues.append("sokuon_short")
        elif r.kind == "normal" and k != last and r.duration_ratio > 2.4:
            r.issues.append("mora_too_long")
