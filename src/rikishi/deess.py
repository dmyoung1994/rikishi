"""Reduce harsh sibilants without turning down the body of the vocal."""
from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d, maximum_filter1d


def deess_vocal(x: np.ndarray, sr: int, depth_db: float = 9.0) -> tuple[np.ndarray, dict]:
    """Apply a linked stereo cut where audible vocal treble dominates the vowel band."""
    window = max(128, 2 ** round(np.log2(sr * .021)))
    hop = window // 8
    upper = min(11500, .48 * sr)
    if len(x) < window or upper <= 5300 or depth_db <= 0:
        return x.copy(), {"active_seconds": 0.0, "max_cut_db": 0.0}
    channels = x if x.ndim == 2 else x[:, None]
    frequencies, _, z = signal.stft(channels.astype(np.float32, copy=False), fs=sr,
                                     nperseg=window, noverlap=window-hop, axis=0)
    power = np.mean(np.abs(z)**2, axis=1)
    f = frequencies[:, None]
    ess = (frequencies >= 4300) & (frequencies <= upper)
    body = (frequencies >= 160) & (frequencies < 3500)
    smooth = lambda x: gaussian_filter1d(x, .005 * sr / hop)
    db = lambda p: 10 * np.log10(p + 1e-15)
    treble_db = db(smooth(power[ess].sum(axis=0)))
    body_db = db(smooth(power[body].sum(axis=0)))
    # Require an audible high-band event as well as a bright spectral ratio,
    # so quiet room noise and sustained vowels are poor candidates.
    threshold = max(np.percentile(treble_db, 97)-26, -64)
    audible = np.clip((treble_db-threshold)/13, 0, 1)
    sibilant = np.clip((treble_db-body_db+7)/15, 0, 1)
    envelope = audible * sibilant
    envelope = maximum_filter1d(envelope, max(1, round(.012 * sr / hop)))
    envelope = gaussian_filter1d(envelope, .008 * sr / hop)
    band = np.clip((f-3300)/2300, 0, 1) * np.clip((15300-f)/2900, 0, 1)
    cut = depth_db * envelope * band
    z *= (10 ** (-cut[:, None, :] / 20)).astype(np.float32)
    _, corrected = signal.istft(z, fs=sr,
                                nperseg=window, noverlap=window-hop, freq_axis=0, time_axis=2)
    y = corrected[:, :len(x)].T
    return (y if x.ndim == 2 else y[:, 0]), {
        "active_seconds": round(float(np.sum(envelope * depth_db > 3) * hop / sr), 2),
        "max_cut_db": round(float(np.max(cut)), 2),
    }
