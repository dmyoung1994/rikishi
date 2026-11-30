"""Audio I/O, resampling, dither and true-peak measurement."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import numpy as np
import soundfile as sf
import soxr
from scipy import signal


def load(path: str) -> tuple[np.ndarray, int]:
    """Load any audio file as float64 (frames, channels).

    WAV/FLAC/AIFF/OGG are read directly; anything else (m4a, mp3, opus, ...) is decoded with
    ffmpeg to 32-bit float WAV first, so the original codec is decoded exactly once.
    """
    try:
        x, sr = sf.read(path, dtype="float64", always_2d=True)
        return x, sr
    except Exception:
        pass
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(f"Can't read {path!r} directly and ffmpeg isn't on PATH to decode it.")
    with tempfile.TemporaryDirectory() as td:
        tmp = os.path.join(td, "decoded.wav")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-map", "0:a:0", "-c:a", "pcm_f32le", tmp],
                       check=True)
        x, sr = sf.read(tmp, dtype="float64", always_2d=True)
    return x, sr


def save(path: str, x: np.ndarray, sr: int, subtype: str = "FLOAT") -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sf.write(path, x, sr, subtype=subtype)


def to_stereo(x: np.ndarray) -> np.ndarray:
    if x.shape[1] == 1:
        return np.repeat(x, 2, axis=1)
    return x[:, :2]


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Very-high-quality, linear-phase resampling (libsoxr)."""
    if sr_in == sr_out:
        return x
    return soxr.resample(x, sr_in, sr_out, quality="VHQ")


def fit_length(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) >= n:
        return x[:n]
    return np.pad(x, ((0, n - len(x)), (0, 0)))


def true_peak_db(x: np.ndarray, sr: int, os_factor: int = 4) -> float:
    y = signal.resample_poly(x, os_factor, 1, axis=0)
    return float(20 * np.log10(np.max(np.abs(y)) + 1e-12))


def tpdf_dither(x: np.ndarray, bits: int, seed: int = 0) -> np.ndarray:
    """Triangular-PDF dither and quantise to `bits`, clipped to the representable range."""
    rng = np.random.default_rng(seed)
    q = 1.0 / 2 ** (bits - 1)
    noise = (rng.random(x.shape) - rng.random(x.shape)) * q
    return np.clip(np.round((x + noise) / q) * q, -1.0, 1.0 - q)
