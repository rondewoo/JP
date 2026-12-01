"""Local ASR with faster-whisper (kotoba-whisper v2.0, CPU int8) and a
mora-level kana comparison against the target.

Run `python -m app.asr --download` to pre-fetch the model (~1.5 GB) so the
server works fully offline afterwards."""

from __future__ import annotations

import logging
import os
import threading
import time

import numpy as np

from .config import ASR_ENABLED, ASR_MODEL, ASR_THREADS, ASR_WINDOW, MODEL_CACHE_DIR
from .target import kana_reading, normalize_long_vowels, split_morae

log = logging.getLogger(__name__)

_model = None
_state = {"status": "disabled" if not ASR_ENABLED else "not_loaded", "error": None, "load_seconds": None}
_load_lock = threading.Lock()
_run_lock = threading.Lock()

HALLUCINATIONS = ("ご視聴ありがとうございました", "ご清聴ありがとうございました", "チャンネル登録", "字幕")


def status() -> dict:
    return {"model": ASR_MODEL, "window_s": ASR_WINDOW, "threads": ASR_THREADS, **_state}


def _model_dir() -> str:
    return str(MODEL_CACHE_DIR)


def load_model():
    """Load (once) and return the Whisper model, or None if unavailable."""
    global _model
    if not ASR_ENABLED:
        return None
    if _model is not None:
        return _model
    with _load_lock:
        if _model is not None:
            return _model
        if _state["status"] == "error":
            return None
        _state["status"] = "loading"
        t0 = time.monotonic()
        try:
            from faster_whisper import WhisperModel

            kw = dict(device="cpu", compute_type="int8", download_root=_model_dir(), cpu_threads=ASR_THREADS)
            try:  # offline first: never touch the network once the model is cached
                _model = WhisperModel(ASR_MODEL, local_files_only=True, **kw)
            except Exception:
                log.info("ASR model not cached yet, downloading %s", ASR_MODEL)
                _model = WhisperModel(ASR_MODEL, **kw)
            _state.update(status="ready", load_seconds=round(time.monotonic() - t0, 1))
            log.info("ASR model loaded in %.1fs", time.monotonic() - t0)
        except Exception as exc:  # network missing on first run, etc.
            _state.update(status="error", error=str(exc))
            log.warning("ASR unavailable: %s", exc)
            return None
    return _model


def preload_in_background() -> None:
    if ASR_ENABLED:
        threading.Thread(target=load_model, name="asr-preload", daemon=True).start()


def _collapse_repeats(text: str) -> str:
    """Short encoder windows occasionally make Whisper emit the transcript
    twice ("先生先生"); collapse an exact whole-string repetition. Only used
    as an alternative hypothesis in compare_kana, because real words can be
    reduplicated (ここ, いろいろ)."""
    n = len(text)
    for k in range(2, n // 2 + 1):  # units of ≥ 2 chars: こ→ここ is a real error, not an artifact
        if n % k == 0 and n // k > 1 and text[:k] * (n // k) == text:
            return text[:k]
    return text


def _transcribe_windowed(model, audio: np.ndarray, window_s: float) -> str:
    """Encode only a `window_s` mel window instead of Whisper's fixed 30 s,
    then decode with the standard ja/transcribe/notimestamps prompt."""
    import ctranslate2

    tok = model.hf_tokenizer
    frames = int(window_s * 100)
    feat = model.feature_extractor(audio, padding=0)
    feat = np.pad(feat, ((0, 0), (0, max(0, frames - feat.shape[1]))))[:, :frames]
    enc = model.model.encode(ctranslate2.StorageView.from_array(np.ascontiguousarray(feat[None], dtype=np.float32)),
                             to_cpu=False)
    prompt = [tok.token_to_id(t) for t in ("<|startoftranscript|>", "<|ja|>", "<|transcribe|>", "<|notimestamps|>")]
    max_len = min(224, len(prompt) + 8 + int(len(audio) / 16000 * 15))
    res = model.model.generate(enc, [prompt], beam_size=5, max_length=max_len, suppress_blank=True)
    eot = tok.token_to_id("<|endoftext|>")
    return tok.decode([i for i in res[0].sequences_ids[0] if i < eot]).strip()


def transcribe(x16k: np.ndarray) -> str | None:
    model = load_model()
    if model is None:
        return None
    audio = np.asarray(x16k, dtype=np.float32)
    # pad: Whisper is less prone to hallucinate with a bit of context silence
    pad = np.zeros(int(0.3 * 16000), dtype=np.float32)
    audio = np.concatenate([pad, audio, pad])
    with _run_lock:
        if ASR_WINDOW < 30 and len(audio) / 16000 <= ASR_WINDOW - 0.5:
            text = _transcribe_windowed(model, audio, ASR_WINDOW)
        else:
            segments, _info = model.transcribe(
                audio, language="ja", task="transcribe", beam_size=5,
                condition_on_previous_text=False, without_timestamps=True,
                vad_filter=False, chunk_length=15, temperature=0.0,
            )
            text = "".join(s.text for s in segments).strip()
    for h in HALLUCINATIONS:
        if h in text:
            return ""
    return text


# --------------------------------------------------------------------------
# Kana comparison
# --------------------------------------------------------------------------

def _align(a: list[str], b: list[str]) -> list[tuple[str, str | None, str | None]]:
    """Levenshtein alignment of mora lists -> [(op, a_mora, b_mora)] with op in
    {'ok','sub','del','ins'} (del = missing in b, ins = extra in b)."""
    n, m = len(a), len(b)
    D = np.zeros((n + 1, m + 1), dtype=int)
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            ops.append(("ok" if a[i - 1] == b[j - 1] else "sub", a[i - 1], b[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            ops.append(("del", a[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, b[j - 1]))
            j -= 1
    return ops[::-1]


def compare_kana(target_kana: list[str], hypothesis: str, particle: bool = False) -> dict:
    """Compare the transcript with the target; if the transcript is an exact
    repetition (ASR artifact), the collapsed form is tried as well."""
    best = _compare_kana(target_kana, hypothesis, particle)
    collapsed = _collapse_repeats(hypothesis or "")
    if collapsed != hypothesis:
        alt = _compare_kana(target_kana, collapsed, particle)
        if alt["score"] > best["score"]:
            best = alt
    return best


def _compare_kana(target_kana: list[str], hypothesis: str, particle: bool = False) -> dict:
    tgt = normalize_long_vowels(list(target_kana))
    hyp_reading = kana_reading(hypothesis) if hypothesis else ""
    hyp = normalize_long_vowels(split_morae(hyp_reading))
    ops = _align(tgt, hyp)
    errors: list[dict] = []
    pos = 0
    for op, a, b in ops:
        if op == "ok":
            pos += 1
            continue
        e = {"op": op, "target": a, "heard": b, "index": pos if op != "ins" else max(pos - 1, 0)}
        if op == "del" and a == "ー" or (op == "sub" and a == "ー"):
            e["type"] = "long_vowel_missing"
        elif op == "ins" and b == "ー" or (op == "sub" and b == "ー"):
            e["type"] = "long_vowel_extra"
        elif (op == "del" and a == "ッ") or (op == "sub" and a == "ッ"):
            e["type"] = "sokuon_missing"
        elif (op == "ins" and b == "ッ") or (op == "sub" and b == "ッ"):
            e["type"] = "sokuon_extra"
        elif a == "ン" or b == "ン":
            e["type"] = "nasal"
        elif particle and op == "del" and pos == len(tgt) - 1:
            e["type"] = "particle_missing"
        else:
            e["type"] = "kana_mismatch"
        errors.append(e)
        if op != "ins":
            pos += 1
    weights = {"particle_missing": 0.5}
    cost = sum(weights.get(e["type"], 1.0) for e in errors)
    score = max(0.0, 100.0 * (1.0 - cost / max(len(tgt), 1)))
    return {
        "heard_text": hypothesis,
        "heard_kana": "".join(split_morae(hyp_reading)),
        "target_kana": "".join(target_kana),
        "score": round(score, 1),
        "errors": errors,
        "match": not errors,
    }


if __name__ == "__main__":  # python -m app.asr --download
    import sys

    logging.basicConfig(level=logging.INFO)
    if "--download" in sys.argv:
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        from huggingface_hub import snapshot_download

        path = snapshot_download(ASR_MODEL, cache_dir=_model_dir())
        print("model files:", path)
        m = load_model()
        print("ASR status:", status())
        sys.exit(0 if m is not None else 1)
