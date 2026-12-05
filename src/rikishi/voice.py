"""Voice clean-up: deepen the gaps between a sung voice's harmonics.

Cheaper AI music models render the voice with haze between its harmonics, a fuzz that is part
of the voice rather than noise on top of it, so denoisers leave it alone. While the voice holds
a pitch, this turns down the bins halfway between its harmonics (above `lo` Hz) and leaves the
harmonics, consonants, breaths and silence as they are.

The pitch comes from CREPE (torchcrepe), a neural pitch tracker that follows singing far more
reliably than pYIN: on a lower-end Suno vocal pYIN was sure of the note a quarter of the time
and often an octave or more low; CREPE three quarters, in a sensible range.
"""
from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d

CREPE_SR = 16000
CREPE_HOP = 80  # 5 ms


def track_pitch(x: np.ndarray, sr: int, device: str | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """CREPE pitch track of a vocal. Returns (f0 Hz, periodicity 0-1, hop in seconds)."""
    import torch
    import torchcrepe

    mono = x.mean(1) if x.ndim == 2 else x
    y = signal.resample_poly(mono, CREPE_SR, sr).astype(np.float32)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    # The full model on a GPU; on a CPU the tiny one keeps it to a minute or so.
    model = "full" if device.startswith("cuda") else "tiny"
    f0, per = torchcrepe.predict(torch.from_numpy(y)[None], CREPE_SR, hop_length=CREPE_HOP, fmin=80, fmax=1000,
                                 model=model, batch_size=2048, device=device, return_periodicity=True,
                                 decoder=torchcrepe.decode.viterbi)
    per = torchcrepe.filter.median(per, 5)
    return f0[0].cpu().numpy(), per[0].cpu().numpy(), CREPE_HOP / CREPE_SR


def _on_frames(track: np.ndarray, hop_s: float, n_frames: int, frame_s: float) -> np.ndarray:
    return np.interp(np.arange(n_frames) * frame_s, np.arange(len(track)) * hop_s, track)


def clean_voice(x: np.ndarray, sr: int, depth_db: float = 10.0, lo: float = 2500.0,
                pitch: tuple[np.ndarray, np.ndarray, float] | None = None) -> tuple[np.ndarray, dict]:
    """Turn down the haze between the voice's harmonics by up to depth_db above lo Hz.

    x: the dry vocal, (n,) or (n, channels). pitch: (f0, periodicity, hop seconds), as from
    track_pitch (tracked here when not given). Every channel gets the same gain, so the stereo
    image and timing don't change. Returns (cleaned vocal, log)."""
    from librosa import istft, stft

    f0, per, hop_s = pitch if pitch is not None else track_pitch(x, sr)
    xs = x[:, None] if x.ndim == 1 else x
    n_fft, hop = 2048, 256
    spec = [stft(xs[:, c], n_fft=n_fft, hop_length=hop) for c in range(xs.shape[1])]
    T = spec[0].shape[1]
    f = _on_frames(f0, hop_s, T, hop / sr)
    sure = np.clip((_on_frames(per, hop_s, T, hop / sr) - 0.45) / 0.25, 0, 1)  # how sure of the note
    sure = uniform_filter1d(sure, 5)  # ease in and out over ~25 ms, so notes don't switch it on abruptly

    freqs = np.fft.rfftfreq(n_fft, 1 / sr)[:, None]
    ratio = freqs / np.maximum(f, 1.0)[None, :]
    d = np.abs(ratio - np.round(ratio))  # 0 on a harmonic, 0.5 halfway between two
    floor = 10 ** (-depth_db / 20)
    between = np.clip((d - 0.18) / 0.27, 0, 1)
    shape = floor + (1 - floor) * 0.5 * (1 + np.cos(np.pi * between))
    # CREPE tracks only one note. Preserve other sustained spectral peaks, which can
    # be harmonics of a second singer, before applying the single-pitch comb.
    power = np.mean([np.abs(s) ** 2 for s in spec], axis=0)
    steady = median_filter(power, size=(1, 5))
    background = median_filter(steady, size=(15, 1))
    prominence = steady / (background + 1e-20)
    peaks = (steady == maximum_filter1d(steady, 5, axis=0)) & (prominence > 4)
    protected = maximum_filter1d(peaks.astype(float), 7, axis=0)
    protected = uniform_filter1d(protected, 5, axis=1)
    shape = shape + (1 - shape) * protected
    band = np.clip((freqs - lo) / 1000, 0, 1)  # fades in over 1 kHz above lo
    g = uniform_filter1d(1 - band * sure[None, :] * (1 - shape), 3, axis=1)

    y = np.stack([istft(s * g, hop_length=hop, length=len(xs)) for s in spec], axis=1)
    if x.ndim == 1:
        y = y[:, 0]
    return y, {"depth_db": depth_db, "lo_hz": lo, "pct_frames_cleaned": round(float((sure > 0.5).mean() * 100), 1)}


def harmonic_clarity(x: np.ndarray, sr: int, pitch: tuple[np.ndarray, np.ndarray, float],
                     bands=((1000, 3000), (3000, 6000), (6000, 10000))) -> dict:
    """How far the voice's harmonics stand above the haze between them, in dB per band
    (median over the frames where the pitch is sure). Higher is cleaner."""
    f0, per, hop_s = pitch
    mono = x.mean(1) if x.ndim == 2 else x
    n_fft, hop = 4096, 1024
    _, _, Z = signal.stft(mono, sr, nperseg=n_fft, noverlap=n_fft - hop, boundary=None, padded=False)
    S = np.abs(Z) ** 2
    T = S.shape[1]
    frame_s = hop / sr
    f = _on_frames(f0, hop_s, T, frame_s)
    sure = _on_frames(per, hop_s, T, frame_s) > 0.6
    loud = 10 * np.log10(S.sum(0) + 1e-20)
    if sure.any():
        sure &= loud > np.percentile(loud[sure], 30)
    hz = sr / n_fft
    peak = maximum_filter1d(S, 5, axis=0)  # a harmonic's bin, give or take its width
    valley = median_filter(S, size=(3, 1))
    out = {}
    cols = np.flatnonzero(sure)
    for b_lo, b_hi in bands:
        vals = []
        for t in cols:
            k = np.arange(max(1, int(np.ceil(b_lo / f[t]))), int(b_hi / f[t]))
            if len(k) == 0:
                continue
            pk = peak[np.minimum(np.round(k * f[t] / hz).astype(int), S.shape[0] - 1), t].mean()
            vl = valley[np.minimum(np.round((k + 0.5) * f[t] / hz).astype(int), S.shape[0] - 1), t].mean()
            vals.append(10 * np.log10(pk / (vl + 1e-20)))
        out[f"{b_lo // 1000}-{b_hi // 1000}k"] = round(float(np.median(vals)), 1) if vals else None
    return out
