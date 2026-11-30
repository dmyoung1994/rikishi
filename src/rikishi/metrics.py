"""Objective measurements used to steer and report the processing."""
from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import find_objects, label, maximum_filter1d, uniform_filter1d

from .audio import true_peak_db
from .dsp import lufs, octave_profile

#: Birdie density of white or pink noise under :func:`birdies` (per second per kHz).
NOISE_BASELINE = 21.6


def birdies(x: np.ndarray, sr: int, lo: float = 3000, hi: float = 12000, prom: float = 6.0,
            min_ms: float = 15, max_ms: float = 60) -> float:
    """Short-lived spectral peaks (15-60 ms, >= 6 dB above their neighbourhood) per second per kHz.

    Natural noise scores about 21.6 here. AI-generated / heavily coded audio usually scores higher;
    the excess over the baseline is the measurable 'grain'.
    """
    mono = x.mean(1) if x.ndim == 2 else x
    f, t, Z = signal.stft(mono, sr, nperseg=1024, noverlap=1024 - 128)
    P = 10 * np.log10(np.abs(Z) ** 2 + 1e-20)
    P = P[(f >= lo) & (f < hi)]
    loc = uniform_filter1d(P, 15, axis=0)
    pk = (P >= maximum_filter1d(P, 3, axis=0)) & ((P - loc) > prom)
    pk = maximum_filter1d(pk.astype(np.uint8), 3, axis=0) > 0
    lab, nl = label(pk, structure=np.ones((3, 3)))
    if nl == 0:
        return 0.0
    hop_ms = 128 / sr * 1000
    durs = np.array([(s[1].stop - s[1].start) * hop_ms for s in find_objects(lab)])
    count = ((durs >= min_ms) & (durs <= max_ms)).sum()
    return float(count / (len(t) * 128 / sr) / ((hi - lo) / 1000))


def birdies_song(x: np.ndarray, sr: int, win_s: float = 10, step_s: float = 20) -> float:
    """Average birdie density over 10 s windows spread across a whole track."""
    w, st = int(win_s * sr), int(step_s * sr)
    starts = range(min(int(5 * sr), max(0, len(x) - w)), max(1, len(x) - w), st)
    vals = [birdies(x[i:i + w], sr) for i in starts]
    return float(np.mean(vals)) if vals else birdies(x, sr)


def report(x: np.ndarray, sr: int, grain: bool = True) -> dict:
    """Loudness, peak, dynamics, tonal balance and (optionally) grain for a track."""
    pk = 20 * np.log10(np.abs(x).max() + 1e-12)
    rms = 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)
    out = dict(
        lufs_i=round(lufs(x, sr), 2),
        true_peak_dbtp=round(true_peak_db(x, sr), 2),
        crest_db=round(pk - rms, 1),
        stereo_corr=round(float(np.corrcoef(x[:, 0], x[:, 1])[0, 1]), 3) if x.shape[1] > 1 else 1.0,
        tonal_balance_db_re_500_1k=octave_profile(x, sr),
    )
    if grain:
        out["birdies_per_s_per_khz"] = round(birdies_song(x, sr), 1)
        out["birdies_noise_baseline"] = NOISE_BASELINE
    return out
