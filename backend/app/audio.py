"""In-memory audio normalisation via ffmpeg and small WAV helpers."""

from __future__ import annotations

import io
import shutil
import subprocess
import wave

import numpy as np

from .config import MAX_AUDIO_SECONDS, SAMPLE_RATE


class AudioError(ValueError):
    """Raised when uploaded audio cannot be decoded."""


ACCEPTED_CONTENT_TYPES = {
    "audio/webm",
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/vnd.wave",
    # Accepted as a convenience (e.g. Safari MediaRecorder); ffmpeg probes anyway.
    "audio/ogg",
    "audio/mp4",
    "audio/mpeg",
    "video/webm",
    "application/octet-stream",
}


def content_type_ok(content_type: str | None) -> bool:
    if not content_type:
        return True
    base = content_type.split(";", 1)[0].strip().lower()
    return base in ACCEPTED_CONTENT_TYPES


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def normalize_to_wav(data: bytes) -> bytes:
    """Convert arbitrary input audio (webm/opus, wav, ...) to 16 kHz mono
    16-bit PCM WAV entirely in memory (stdin -> ffmpeg -> stdout)."""
    if not data:
        raise AudioError("empty audio upload")
    if not ffmpeg_available():
        raise AudioError("ffmpeg is not installed on the server")
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-i", "pipe:0",
        "-t", str(MAX_AUDIO_SECONDS),
        "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
        "-acodec", "pcm_s16le", "-f", "wav", "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, input=data, capture_output=True, timeout=30, check=False)
    except subprocess.TimeoutExpired as exc:  # pragma: no cover - defensive
        raise AudioError("ffmpeg timed out") from exc
    if proc.returncode != 0 or len(proc.stdout) <= 44:
        msg = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        raise AudioError("could not decode audio: " + (msg[-1] if msg else "unknown error"))
    return proc.stdout


def wav_to_float(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode a PCM WAV into float64 samples in [-1, 1] (mono)."""
    with wave.open(io.BytesIO(fix_streamed_wav_header(wav_bytes)), "rb") as wf:
        n_ch, width, sr, n = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
        raw = wf.readframes(n)
    if width != 2:
        raise AudioError(f"expected 16-bit PCM, got {8 * width}-bit")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if n_ch > 1:
        x = x.reshape(-1, n_ch).mean(axis=1)
    return x, sr


def float_to_wav(x: np.ndarray, sr: int) -> bytes:
    pcm = np.clip(np.asarray(x, dtype=np.float64), -1.0, 1.0)
    pcm = (pcm * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def fix_streamed_wav_header(wav_bytes: bytes) -> bytes:
    """ffmpeg writing WAV to a pipe cannot seek back, so RIFF/data sizes are
    left as 0xFFFFFFFF. Patch them so the stdlib `wave` module reads it."""
    if len(wav_bytes) < 44 or wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
        return wav_bytes
    b = bytearray(wav_bytes)
    b[4:8] = (len(b) - 8).to_bytes(4, "little")
    # Walk chunks to find "data".
    pos = 12
    while pos + 8 <= len(b):
        cid = bytes(b[pos:pos + 4])
        size = int.from_bytes(b[pos + 4:pos + 8], "little")
        if cid == b"data":
            b[pos + 4:pos + 8] = (len(b) - pos - 8).to_bytes(4, "little")
            break
        pos += 8 + size + (size & 1)
    return bytes(b)


def resample(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    """Band-limited-enough resampling for analysis purposes (FFT method)."""
    if sr_from == sr_to or len(x) == 0:
        return x
    n_out = int(round(len(x) * sr_to / sr_from))
    spec = np.fft.rfft(x)
    n_keep = n_out // 2 + 1
    if n_keep <= len(spec):
        spec = spec[:n_keep]
    else:
        spec = np.concatenate([spec, np.zeros(n_keep - len(spec), dtype=spec.dtype)])
    return np.fft.irfft(spec, n_out) * (n_out / len(x))
