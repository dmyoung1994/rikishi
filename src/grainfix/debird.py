"""De-bird: spectral repair for the short tonal fragments ("birdies") left by AI generators and
lossy codecs.

A birdie is a spectral peak that stands out from its frequency neighbourhood but only lives for a
few tens of milliseconds: real partials last much longer, real noise rarely forms connected
peaks. Each short connected peak region is pulled down to the local mean level; everything else
is left untouched. Detection runs on the linked (mean-power) spectrum and the same gain is applied
to every channel, so the stereo image doesn't move.
"""
from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import find_objects, label, maximum_filter1d, uniform_filter, uniform_filter1d


def debird(x: np.ndarray, sr: int, lo: float = 2500, hi: float = 16000, prom: float = 4.0,
           max_ms: float = 80, strength: float = 1.0, floor_db: float = -15,
           nfft: int = 1024, hop: int = 128, chunk_s: float = 20.0, pad_s: float = 0.25):
    """Remove birdies from x (frames, channels). Returns (y, stats).

    prom      minimum prominence (dB above the +-7-bin local mean) for a peak to count
    max_ms    peak regions longer than this are treated as real partials and kept
    floor_db  never attenuate a bin by more than this
    """
    n = len(x)
    out = np.zeros_like(x)
    wsum = np.zeros(n)
    ch = int(chunk_s * sr) // hop * hop
    pad = int(pad_s * sr) // hop * hop
    xf = int(0.02 * sr)
    total = kept = 0
    for s in range(0, n, ch):
        a, b = max(0, s - pad), min(n, s + ch + pad)
        f, _, Z = signal.stft(x[a:b].T, sr, window="hann", nperseg=nfft, noverlap=nfft - hop,
                              boundary="even", padded=True)
        P = np.mean(np.abs(Z) ** 2, axis=0)
        L = 10 * np.log10(P + 1e-20)
        loc = np.maximum(uniform_filter1d(P, 15, axis=0), 1e-20)
        band = (f >= lo) & (f < hi)
        pk = (L >= maximum_filter1d(L, 3, axis=0)) & (L - 10 * np.log10(loc) > prom) & band[:, None]
        pk = maximum_filter1d(pk.astype(np.uint8), 3, axis=0) > 0  # allow +-1 bin drift
        lab, _ = label(pk, structure=np.ones((3, 3)))
        g = np.ones_like(P)
        max_frames = max_ms * 1e-3 * sr / hop
        for i, sl in enumerate(find_objects(lab), start=1):
            if sl is None:
                continue
            total += 1
            if sl[1].stop - sl[1].start > max_frames:
                kept += 1
                continue
            m = lab[sl] == i
            target = np.clip(loc[sl] / (P[sl] + 1e-20), 10 ** (floor_db / 10), 1.0)
            g[sl] = np.where(m, np.minimum(g[sl], np.sqrt(target) ** strength), g[sl])
        g = uniform_filter(g, size=(3, 3), mode="nearest")  # soft edges: no new musical noise
        _, y = signal.istft(Z * g[None], sr, window="hann", nperseg=nfft, noverlap=nfft - hop, boundary=True)
        y = y.T[: b - a]
        if len(y) < b - a:
            y = np.pad(y, ((0, b - a - len(y)), (0, 0)))
        w = np.zeros(b - a)
        ca, cb = s - a, min(n, s + ch) - a
        w[ca:cb] = 1.0
        if s > 0:
            w[ca - xf:ca + xf] = np.linspace(0, 1, 2 * xf)
        if s + ch < n:
            w[cb - xf:cb + xf] = np.linspace(1, 0, 2 * xf)
        out[a:b] += y * w[:, None]
        wsum[a:b] += w
    return out / np.maximum(wsum, 1e-9)[:, None], dict(regions=total, kept_as_partials=kept,
                                                        repaired=total - kept)
