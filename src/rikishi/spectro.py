"""Spectrogram "ears": comparison images an AI agent (or a human) can read instead of listening.

Every image puts the files side by side (or overlaid) after matching them to the same loudness,
with one shared color scale, so a difference in the picture is a difference in the audio rather
than a level change. See the README section "Listening with spectrograms" for how to read them.
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy import signal

from .audio import fit_length, load, resample, to_stereo
from .dsp import _oct_smooth, lufs
from .master import STUDIO_TARGET

SR = 48000
MATCH_LUFS = -16.0
FIGURES = ("overview", "grain", "grain_diff", "tonal_balance", "dynamics")


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _prep(paths):
    out = []
    for p in paths:
        x, sr = load(p)
        x = to_stereo(resample(x, sr, SR))
        g = MATCH_LUFS - lufs(x, SR)
        out.append(x * 10 ** (g / 20) if np.isfinite(g) else x)
    n = min(len(x) for x in out)
    return [fit_length(x, n) for x in out]


def busiest_window(x: np.ndarray, sr: int, seconds: float = 1.5, lo: float = 3000, hi: float = 12000) -> float:
    """Start time of the window with the most 3-12 kHz energy: where grain is easiest to see."""
    b, a = signal.butter(4, [lo, min(hi, sr / 2 - 100)], "bandpass", fs=sr)
    e = signal.lfilter(b, a, x.mean(1)) ** 2
    hop = int(0.1 * sr)
    w = max(1, int(seconds / 0.1))
    frames = np.add.reduceat(e, np.arange(0, len(e), hop))
    if len(frames) <= w:
        return 0.0
    k = int(np.argmax(np.convolve(frames, np.ones(w), "valid")))
    return k * hop / sr


def _logspec(x, sr, nfft=4096, hop=1024, bands=320, fmin=30.0, cols=1600):
    f, t, Z = signal.stft(x.mean(1), sr, nperseg=nfft, noverlap=nfft - hop, boundary=None)
    P = np.abs(Z) ** 2
    edges = np.geomspace(fmin, sr / 2, bands + 1)
    idx = np.clip(np.searchsorted(f, edges), 1, len(f))
    B = np.stack([P[a:max(b, a + 1)].mean(0) for a, b in zip(idx[:-1], idx[1:])])
    if B.shape[1] > cols:                                   # max-pool in time so transients survive
        step = int(np.ceil(B.shape[1] / cols))
        pad = (-B.shape[1]) % step
        B = np.pad(B, ((0, 0), (0, pad)), mode="edge").reshape(bands, -1, step).max(2)
    return 10 * np.log10(B + 1e-20), edges, len(x) / sr


def _linspec(x, sr, t0, dur, lo=2000, hi=12000, nfft=1024, hop=128):
    a, b = int(t0 * sr), int((t0 + dur) * sr)
    f, t, Z = signal.stft(x[a:b].mean(1), sr, nperseg=nfft, noverlap=nfft - hop, boundary=None)
    m = (f >= lo) & (f <= hi)
    return 10 * np.log10(np.abs(Z[m]) ** 2 + 1e-20), (t0 + t[0], t0 + t[-1], f[m][0] / 1000, f[m][-1] / 1000)


def _k_weight(x, sr):
    from .dsp import _biquad
    sos = np.vstack([_biquad("highshelf", 1500, sr, 4.0, 0.707), signal.butter(2, 38, "highpass", fs=sr, output="sos")])
    return signal.sosfilt(sos, x, axis=0)


def _momentary(x, sr, win=0.4, hop=0.1):
    k = _k_weight(x, sr)
    p = (k ** 2).sum(1)
    w, h = int(win * sr), int(hop * sr)
    c = np.concatenate([[0], np.cumsum(p)])
    starts = np.arange(0, len(p) - w, h)
    ms = (c[starts + w] - c[starts]) / w
    peak = np.array([np.abs(x[s:s + h]).max() for s in starts])
    t = (starts + w / 2) / sr
    return t, -0.691 + 10 * np.log10(ms + 1e-12), 20 * np.log10(peak + 1e-12)


def render(paths: list[str], out_dir: str, labels: list[str] | None = None, at: float | None = None,
           zoom_s: float = 1.5, reference: dict | None = None,
           reference_label: str = "studio reference (band average)") -> dict:
    """Write comparison PNGs for 1+ audio files to out_dir and return {figure: path, ...}.

    Files are loudness-matched to -16 LUFS first and should be time-aligned (rikishi's outputs are).
    """
    plt = _plt()
    os.makedirs(out_dir, exist_ok=True)
    labels = labels or [os.path.splitext(os.path.basename(p))[0] for p in paths]
    xs = _prep(paths)
    n = len(xs)
    t0 = busiest_window(xs[0], SR, zoom_s) if at is None else float(at)
    t0 = max(0.0, min(t0, len(xs[0]) / SR - zoom_s))
    files = {}

    # 1. overview: whole song, log frequency, shared scale
    specs = [_logspec(x, SR) for x in xs]
    vmax = max(s[0].max() for s in specs)
    fig, axes = plt.subplots(n, 1, figsize=(16, 3.6 * n), squeeze=False)
    for ax, (S, edges, dur), lab in zip(axes[:, 0], specs, labels):
        ax.imshow(S, aspect="auto", origin="lower", cmap="magma", vmin=vmax - 90, vmax=vmax,
                  extent=(0, dur, 0, len(edges) - 1), interpolation="nearest")
        ticks = [50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]
        ticks = [f for f in ticks if edges[0] <= f <= edges[-1]]
        ax.set_yticks(np.interp(np.log(ticks), np.log(edges), np.arange(len(edges))))
        ax.set_yticklabels([f"{f // 1000}k" if f >= 1000 else str(f) for f in ticks])
        ax.axvspan(t0, t0 + zoom_s, color="cyan", alpha=0.12, lw=0)
        ax.set_title(f"{lab}: whole song, 30 Hz-{SR // 2000} kHz log scale, 90 dB range (cyan = grain zoom)")
        ax.set_ylabel("Hz")
    axes[-1, 0].set_xlabel("seconds")
    fig.tight_layout(); files["overview"] = os.path.join(out_dir, "overview.png"); fig.savefig(files["overview"], dpi=90)
    plt.close(fig)

    # 2. grain zoom: 2-12 kHz linear, 1024-point window, where birdies show as short horizontal dashes
    zs = [_linspec(x, SR, t0, zoom_s) for x in xs]
    vmax = max(z[0].max() for z in zs)
    fig, axes = plt.subplots(1, n, figsize=(7.5 * n, 6), squeeze=False)
    for ax, (S, ext), lab in zip(axes[0], zs, labels):
        ax.imshow(S, aspect="auto", origin="lower", cmap="magma", vmin=vmax - 70, vmax=vmax, extent=ext,
                  interpolation="nearest")
        ax.set_title(f"{lab}: grain zoom 2-12 kHz, {t0:.1f}-{t0 + zoom_s:.1f} s")
        ax.set_xlabel("seconds"); ax.set_ylabel("kHz")
    fig.tight_layout(); files["grain"] = os.path.join(out_dir, "grain.png"); fig.savefig(files["grain"], dpi=90)
    plt.close(fig)

    # 3. what changed in the zoom (last file minus first), with steady EQ removed: subtracting each
    # frequency's median change leaves only short-lived changes (removed birdies, added hash)
    if n >= 2:
        D = zs[-1][0] - zs[0][0]
        D = np.clip(D - np.median(D, axis=1, keepdims=True), -12, 12)
        fig, ax = plt.subplots(figsize=(11, 6))
        im = ax.imshow(D, aspect="auto", origin="lower", cmap="RdBu", vmin=-12, vmax=12, extent=zs[0][1],
                       interpolation="nearest")
        fig.colorbar(im, ax=ax, label="dB")
        ax.set_title(f"{labels[-1]} minus {labels[0]}, steady EQ removed (red = removed, blue = added), "
                     f"{t0:.1f}-{t0 + zoom_s:.1f} s", fontsize=10)
        ax.set_xlabel("seconds"); ax.set_ylabel("kHz")
        fig.tight_layout(); files["grain_diff"] = os.path.join(out_dir, "grain_diff.png")
        fig.savefig(files["grain_diff"], dpi=90); plt.close(fig)

    # 4. tonal balance: long-term spectrum, 1/6-octave smoothed, relative to 500-1000 Hz
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for x, lab in zip(xs, labels):
        f, P = signal.welch(x.mean(1), SR, nperseg=8192)
        m = (f >= 25) & (f <= 20000)
        f, P = f[m], P[m]
        P = _oct_smooth(f, P, 1 / 6)
        ref = P[(f >= 500) & (f < 1000)].mean()
        ax.semilogx(f, 10 * np.log10(P / ref), lw=1.6, label=lab)
    lo_hi = {"40-60": (40, 60), "60-120": (60, 120), "120-250": (120, 250), "250-500": (250, 500), "1-2k": (1e3, 2e3),
             "2-4k": (2e3, 4e3), "4-8k": (4e3, 8e3), "8-12k": (8e3, 12e3), "12-16k": (12e3, 16e3)}
    for k, (a, b) in lo_hi.items():
        ax.hlines((reference or STUDIO_TARGET)[k], a, b, colors="k", linestyles="dashed", lw=1.2,
                  label=reference_label if k == "40-60" else None)
    ax.set_xlim(25, 20000); ax.set_ylim(-60, 20); ax.grid(True, which="both", alpha=0.3)
    ax.set_xlabel("Hz"); ax.set_ylabel("dB relative to 500-1000 Hz")
    ax.set_title("Tonal balance (long-term spectrum, 1/6 octave)")
    ax.legend()
    fig.tight_layout(); files["tonal_balance"] = os.path.join(out_dir, "tonal_balance.png")
    fig.savefig(files["tonal_balance"], dpi=90); plt.close(fig)

    # 5. dynamics: momentary loudness and 100 ms peaks (gap between them = crest factor)
    fig, ax = plt.subplots(figsize=(16, 5))
    for i, (x, lab) in enumerate(zip(xs, labels)):
        t, lm, pk = _momentary(x, SR)
        c = f"C{i}"
        ax.plot(t, lm, color=c, lw=1.2, label=f"{lab} momentary loudness")
        ax.plot(t, pk, color=c, lw=0.8, ls=":", label=f"{lab} 100 ms peak (dBFS)")
    ax.set_ylim(-50, 3); ax.grid(True, alpha=0.3)
    ax.set_xlabel("seconds"); ax.set_ylabel(f"dB (files matched to {MATCH_LUFS:g} LUFS)")
    ax.set_title("Dynamics: a shrinking gap between peak and loudness = more limiting/compression")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout(); files["dynamics"] = os.path.join(out_dir, "dynamics.png")
    fig.savefig(files["dynamics"], dpi=90); plt.close(fig)

    meta = dict(files=[os.path.abspath(p) for p in paths], labels=labels, matched_lufs=MATCH_LUFS,
                zoom_start_s=round(t0, 2), zoom_seconds=zoom_s,
                images={k: os.path.basename(v) for k, v in files.items()})
    with open(os.path.join(out_dir, "spectrograms.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    return files
