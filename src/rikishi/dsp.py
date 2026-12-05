"""Core DSP building blocks. All audio is float64 arrays shaped (frames, channels)."""
import numpy as np
import pyloudnorm as pyln
from scipy import signal
from scipy.ndimage import median_filter, minimum_filter1d, uniform_filter1d
import numba

NFFT, HOP = 2048, 512


def lufs(x, sr):
    """Integrated loudness (ITU-R BS.1770-4)."""
    return pyln.Meter(sr).integrated_loudness(x)


def true_peak_db(x, sr, os=4):
    y = signal.resample_poly(x, os, 1, axis=0)
    return 20 * np.log10(np.max(np.abs(y)) + 1e-12)


# ---------------------------------------------------------------- STFT helpers
def stft(x, sr):
    f, t, Z = signal.stft(x.T, sr, window="hann", nperseg=NFFT, noverlap=NFFT - HOP,
                          boundary="even", padded=True)
    return f, Z  # Z: (ch, bins, frames)


def istft(Z, sr, n):
    _, y = signal.istft(Z, sr, window="hann", nperseg=NFFT, noverlap=NFFT - HOP, boundary=True)
    y = y.T[:n]
    if len(y) < n:
        y = np.pad(y, ((0, n - len(y)), (0, 0)))
    return y


def ramp_weight(f, lo, hi, top=None, top_hi=None):
    """0 below lo, raised-cosine to 1 at hi; optional roll back to 0 from top..top_hi."""
    w = np.clip((f - lo) / (hi - lo), 0, 1)
    w = 0.5 - 0.5 * np.cos(np.pi * w)
    if top is not None:
        d = np.clip((f - top) / (top_hi - top), 0, 1)
        w *= 0.5 + 0.5 * np.cos(np.pi * d)
    return w


def band_window(f, lo, hi, edge=0.15):
    """Smooth band-pass weight in log-frequency with raised-cosine edges (edge in octaves)."""
    lf = np.log2(np.maximum(f, 1.0))
    a, b = np.log2(lo), np.log2(hi)
    w = np.ones_like(f)
    w = np.where(lf < a - edge, 0, w)
    m = (lf >= a - edge) & (lf < a + edge)
    w[m] = 0.5 - 0.5 * np.cos(np.pi * (lf[m] - (a - edge)) / (2 * edge))
    w = np.where(lf > b + edge, 0, w)
    m = (lf > b - edge) & (lf <= b + edge)
    w[m] = 0.5 + 0.5 * np.cos(np.pi * (lf[m] - (b - edge)) / (2 * edge))
    return w


# ---------------------------------------------------------------- de-crunch
def _oct_smooth(f, v, frac):
    out = np.empty_like(v)
    for k, fk in enumerate(f):
        if fk <= 0:
            out[k] = v[k]; continue
        m = (f >= fk * 2 ** (-frac / 2)) & (f <= fk * 2 ** (frac / 2))
        out[k] = v[m].mean()
    return out


def decrunch(x, sr, lo, hi, strength, floor_db, med=5, top=None, top_hi=None, onset_protect=True,
             compensate=False):
    """Suppress frame-to-frame spectral sparkle (diffusion hash / codec birdies).

    Per bin, compare linked magnitude to its time-median over `med` frames. Bins that
    jump above the median get pulled down (gain = med/mag, floored). Broadband rises
    (real transients/consonant onsets) are discounted by the frame's median rise so
    drums and plosives survive; only bins that sparkle relative to their neighbours move.
    """
    f, Z = stft(x, sr)
    mag = np.sqrt(np.mean(np.abs(Z) ** 2, axis=0)) + 1e-12  # linked (bins, frames)
    m = median_filter(mag, size=(1, med), mode="nearest")
    ratio = mag / (m + 1e-12)
    w = ramp_weight(f, lo, hi, top, top_hi)
    if onset_protect:
        band = w > 0.5
        frame_rise = np.median(ratio[band], axis=0)  # broadband rise per frame
        frame_rise = np.maximum(frame_rise, 1.0)
        ratio = ratio / frame_rise[None, :]
    g = np.minimum(1.0, 1.0 / np.maximum(ratio, 1e-6))
    g = np.maximum(g, 10 ** (floor_db / 20))
    # light smoothing across frequency (3 bins) to avoid musical-noise from the gain itself
    g = uniform_filter1d(g, 3, axis=0)
    g = 1.0 - strength * w[:, None] * (1.0 - g)
    if compensate:
        # restore the long-term average energy per bin (1/6-oct smoothed, max +3 dB) so we
        # remove flicker, not brightness
        pin = (mag ** 2).mean(1)
        pout = ((mag * g) ** 2).mean(1)
        c = np.sqrt(pin / (pout + 1e-20))
        c = _oct_smooth(f, c, 1 / 6)
        c = np.clip(c, 1.0, 10 ** (3 / 20))
        g = g * c[:, None]
    y = istft(Z * g[None], sr, len(x))
    stats = dict(mean_gr_db=float(-20 * np.log10(np.mean(g[w > 0.5]) + 1e-12)))
    return y, stats


# ---------------------------------------------------------------- relative dynamic EQ
def rel_dyn_eq(x, sr, lo, hi, thr_db, ratio, max_db, ref=(200, 12000), att_ms=5, rel_ms=80, pct=None):
    """Duck band [lo,hi] when its energy relative to the ref band exceeds thr_db.
    If pct is given, threshold = that percentile of the (active-frame) relative level + thr_db."""
    f, Z = stft(x, sr)
    P = np.mean(np.abs(Z) ** 2, axis=0)
    wb = band_window(f, lo, hi)
    wr = band_window(f, *ref)
    pb = (P * wb[:, None]).sum(0) / wb.sum()
    pr = (P * wr[:, None]).sum(0) / wr.sum()
    rel = 10 * np.log10((pb + 1e-20) / (pr + 1e-20))
    active = 10 * np.log10(pr + 1e-20) > 10 * np.log10(np.percentile(pr, 99) + 1e-20) - 40
    if pct is not None:
        thr_db = float(np.percentile(rel[active], pct)) + thr_db
    over = np.maximum(rel - thr_db, 0)
    over[~active] = 0
    gr = np.minimum(over * (1 - 1 / ratio), max_db)
    # attack/release in frame domain
    fr = sr / HOP
    a = np.exp(-1 / (att_ms / 1000 * fr))
    r = np.exp(-1 / (rel_ms / 1000 * fr))
    gs = _env(gr, a, r)
    g = 10 ** (-gs[None, :] * wb[:, None] / 20)
    y = istft(Z * g[None], sr, len(x))
    return y, dict(thr_db=float(thr_db), mean_gr_db=float(gs.mean()),
                   p95_gr_db=float(np.percentile(gs, 95)), pct_frames_active=float((gs > 0.5).mean() * 100))


@numba.njit(cache=True)
def _env(v, a, r):
    out = np.empty_like(v)
    s = 0.0
    for i in range(len(v)):
        c = a if v[i] > s else r
        s = c * s + (1 - c) * v[i]
        out[i] = s
    return out


# ---------------------------------------------------------------- static filters (RBJ)
def _biquad(kind, f0, sr, gain_db=0.0, q=0.707):
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / sr
    cw, sw = np.cos(w0), np.sin(w0)
    al = sw / (2 * q)
    if kind == "peak":
        b = [1 + al * A, -2 * cw, 1 - al * A]; a = [1 + al / A, -2 * cw, 1 - al / A]
    elif kind == "lowshelf":
        sq = 2 * np.sqrt(A) * al
        b = [A * ((A + 1) - (A - 1) * cw + sq), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - sq)]
        a = [(A + 1) + (A - 1) * cw + sq, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - sq]
    elif kind == "highshelf":
        sq = 2 * np.sqrt(A) * al
        b = [A * ((A + 1) + (A - 1) * cw + sq), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - sq)]
        a = [(A + 1) - (A - 1) * cw + sq, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sq]
    else:
        raise ValueError(kind)
    b, a = np.array(b) / a[0], np.array(a) / a[0]
    return np.concatenate([b, a])[None, :]


def eq(x, sr, bands):
    """bands: list of (kind, f0, gain_db, q). kind 'hp' uses Butterworth of order q."""
    y = x.copy()
    for kind, f0, g, q in bands:
        if kind == "hp":
            sos = signal.butter(int(q), f0, "highpass", fs=sr, output="sos")
        else:
            sos = _biquad(kind, f0, sr, g, q)
        y = signal.sosfilt(sos, y, axis=0)
    return y


def mono_bass(x, sr, fc):
    """Collapse the side channel below fc (zero-phase 2nd-order Butterworth run forward/backward)."""
    m = (x[:, 0] + x[:, 1]) / 2
    s = (x[:, 0] - x[:, 1]) / 2
    sos = signal.butter(2, fc, "highpass", fs=sr, output="sos")
    s = signal.sosfiltfilt(sos, s)
    return np.stack([m + s, m - s], 1)


# ---------------------------------------------------------------- compressor
@numba.njit(cache=True)
def _comp_gain(det, sr, thr, ratio, knee, att_ms, rel_ms):
    a = np.exp(-1.0 / (att_ms * 1e-3 * sr))
    r = np.exp(-1.0 / (rel_ms * 1e-3 * sr))
    n = len(det)
    g = np.empty(n)
    s = 0.0
    for i in range(n):
        lv = 10 * np.log10(det[i] + 1e-20)
        o = lv - thr
        if 2 * o < -knee:
            gr = 0.0
        elif 2 * abs(o) <= knee:
            gr = (1 / ratio - 1) * (o + knee / 2) ** 2 / (2 * knee)
        else:
            gr = (1 / ratio - 1) * o
        gr = -gr
        c = a if gr > s else r
        s = c * s + (1 - c) * gr
        g[i] = s
    return g


def compress(x, sr, thr, ratio, att_ms, rel_ms, knee=6.0, rms_ms=5.0, sc_hp=None):
    """Stereo-linked feed-forward compressor (soft knee, RMS detector, optional sidechain HPF).
    thr is in dB of mean-square detector level."""
    d = x.copy()
    if sc_hp:
        d = signal.sosfilt(signal.butter(2, sc_hp, "highpass", fs=sr, output="sos"), d, axis=0)
    p = np.mean(d ** 2, axis=1)
    p = np.maximum(uniform_filter1d(p, max(1, int(rms_ms * 1e-3 * sr))), 0.0)  # running-sum can dip <0
    grdb = _comp_gain(p, sr, thr, ratio, knee, att_ms, rel_ms)
    y = x * (10 ** (-grdb / 20))[:, None]
    return y, dict(mean_gr_db=float(grdb.mean()), max_gr_db=float(grdb.max()),
                   p95_gr_db=float(np.percentile(grdb, 95)))


# ---------------------------------------------------------------- true-peak limiter
@numba.njit(cache=True)
def _release(gdb, r):
    out = np.empty_like(gdb)
    s = 0.0
    for i in range(len(gdb)):
        if gdb[i] > s:
            s = gdb[i]
        else:
            s = r * s + (1 - r) * gdb[i]
        out[i] = s
    return out


def tp_limit(x, sr, ceiling_db=-1.0, look_ms=1.5, rel_ms=120, os=4, iters=4):
    """True-peak limiter: gain computed from the 4x-oversampled peak, held over the lookahead
    window and smoothed; iterates with a tightened internal ceiling until the measured true
    peak is at or below ceiling_db."""
    ceil = ceiling_db
    for _ in range(iters):
        up = signal.resample_poly(x, os, 1, axis=0)
        pk = np.max(np.abs(up), axis=1).reshape(-1, os).max(1)[: len(x)]
        if len(pk) < len(x):
            pk = np.pad(pk, (0, len(x) - len(pk)))
        need = np.maximum(0, 20 * np.log10(pk + 1e-12) - ceil)  # dB reduction needed
        L = max(1, int(look_ms * 1e-3 * sr))
        # hold the requirement over the lookahead window (centered shift -> ahead of peak)
        held = -minimum_filter1d(-need, size=2 * L + 1, mode="nearest")
        rel = np.exp(-1 / (rel_ms * 1e-3 * sr))
        g = _release(held, rel)
        g = uniform_filter1d(g, L)  # centered box of L inside the 2L hold -> peak fully covered
        y = x * (10 ** (-g / 20))[:, None]
        tp = true_peak_db(y, sr, os)
        if tp <= ceiling_db + 0.005:
            return y, dict(max_gr_db=float(g.max()), mean_gr_db=float(g.mean()),
                           p99_gr_db=float(np.percentile(g, 99)), tp=float(tp))
        ceil -= (tp - ceiling_db) + 0.02
    return y, dict(max_gr_db=float(g.max()), mean_gr_db=float(g.mean()),
                   p99_gr_db=float(np.percentile(g, 99)), tp=float(tp))


def gain_to_lufs(x, sr, target):
    current = lufs(x, sr)
    if not np.isfinite(current) or not np.isfinite(target):
        return x
    return x * 10 ** ((target - current) / 20)


# ================================================================ mix tools
def saturate(x, drive=2.0, mix=0.25, os=4):
    """Oversampled tanh saturation, blended in parallel; output level-matched (RMS) to input."""
    up = signal.resample_poly(x, os, 1, axis=0)
    w = np.tanh(drive * up) / np.tanh(drive)
    w = signal.resample_poly(w, 1, os, axis=0)[: len(x)]
    y = (1 - mix) * x + mix * w
    return y * (np.sqrt(np.mean(x ** 2)) / (np.sqrt(np.mean(y ** 2)) + 1e-20))


@numba.njit(cache=True)
def _env_ar(v, a, r):
    out = np.empty_like(v)
    s = 0.0
    for i in range(len(v)):
        c = a if v[i] > s else r
        s = c * s + (1 - c) * v[i]
        out[i] = s
    return out


def transient(x, sr, amount_db=3.0, sens=1.0):
    """Boost attacks: gain from fast-minus-slow envelope difference (dB), capped at amount_db."""
    m = np.abs(x).max(1)
    k = lambda ms: np.exp(-1 / (ms * 1e-3 * sr))
    fast = _env_ar(m, k(0.3), k(25))
    slow = _env_ar(m, k(12), k(120))
    d = 20 * np.log10((fast + 1e-9) / (slow + 1e-9))
    g = np.clip(d * sens, 0, amount_db)
    g = _env_ar(g, k(0.2), k(30))
    return x * (10 ** (g / 20))[:, None], dict(mean_boost_db=float(g.mean()), p99_boost_db=float(np.percentile(g, 99)))


def plate_ir(sr, rt=(1.9, 1.5, 0.9), split=(900, 5000), predelay_ms=25, seed=7):
    """Synthetic stereo plate-style IR: decorrelated noise, per-band exponential decay."""
    rng = np.random.default_rng(seed)
    n = int(max(rt) * 1.3 * sr)
    t = np.arange(n) / sr
    ir = np.zeros((n, 2))
    lp = signal.butter(4, split[0], "low", fs=sr, output="sos")
    bp = signal.butter(2, split, "band", fs=sr, output="sos")
    hp = signal.butter(4, split[1], "high", fs=sr, output="sos")
    for c in range(2):
        nz = rng.standard_normal(n)
        for sos, T in zip((lp, bp, hp), rt):
            ir[:, c] += signal.sosfilt(sos, nz) * np.exp(-6.91 * t / T)
    ir *= (1 - np.exp(-t / 0.004))[:, None]  # soft onset -> dense plate bloom
    ir = np.concatenate([np.zeros((int(predelay_ms * 1e-3 * sr), 2)), ir])
    return ir / np.sqrt((ir ** 2).sum() / 2)


def convolve(x, ir):
    """Mono-sum send into stereo IR."""
    m = x.mean(1)
    return np.stack([signal.fftconvolve(m, ir[:, c])[: len(x)] for c in range(ir.shape[1])], 1)


def keyed_band_duck(x, key, sr, lo, hi, depth_db=2.0):
    """Dip [lo,hi] in x when the key (e.g. vocal) is active in the same band."""
    f, Z = stft(x, sr)
    _, K = stft(key, sr)
    w = band_window(f, lo, hi)
    ke = (np.mean(np.abs(K) ** 2, 0) * w[:, None]).sum(0)
    kdb = 10 * np.log10(ke + 1e-20)
    ref = np.percentile(kdb, 90)
    amt = np.clip((kdb - (ref - 20)) / 20, 0, 1)  # 0 when key 20 dB under its p90, 1 at p90+
    fr = sr / HOP
    amt = _env(amt, np.exp(-1 / (0.01 * fr)), np.exp(-1 / (0.15 * fr)))
    g = 10 ** (-depth_db * amt[None, :] * w[:, None] / 20)
    return istft(Z * g[None], sr, len(x)), dict(mean_duck_db=float((depth_db * amt).mean()))


def exciter(x, sr, src_band=(3000, 7000), hp=8500, drive=4.0, level_db=-18):
    """Synthesize clean 'air' from harmonics of the upper-mid band (instead of boosting grainy HF)."""
    b = signal.sosfiltfilt(signal.butter(2, src_band, "band", fs=sr, output="sos"), x, axis=0)
    h = saturate(b, drive=drive, mix=1.0) - b
    h = signal.sosfiltfilt(signal.butter(4, hp, "high", fs=sr, output="sos"), h, axis=0)
    return x + h * 10 ** (level_db / 20)


def ms_width(x, sr, side_db=1.0, above=300):
    m = (x[:, 0] + x[:, 1]) / 2
    s = (x[:, 0] - x[:, 1]) / 2
    sh = signal.sosfiltfilt(signal.butter(2, above, "high", fs=sr, output="sos"), s)
    s = s + sh * (10 ** (side_db / 20) - 1)
    return np.stack([m + s, m - s], 1)


def octave_profile(x, sr):
    f, P = signal.welch(x.mean(1), sr, nperseg=8192)
    r = P[(f >= 500) & (f < 1000)].mean()
    return {k: round(float(10 * np.log10(P[(f >= a) & (f < b)].mean() / r)), 1)
            for k, (a, b) in {"40-60": (40, 60), "60-120": (60, 120), "120-250": (120, 250), "250-500": (250, 500),
                              "1-2k": (1000, 2000), "2-4k": (2000, 4000), "4-8k": (4000, 8000),
                              "8-12k": (8000, 12000), "12-16k": (12000, 16000)}.items()}


BANDS = {"40-60": (40, 60), "60-120": (60, 120), "120-250": (120, 250), "250-500": (250, 500),
         "1-2k": (1000, 2000), "2-4k": (2000, 4000), "4-8k": (4000, 8000), "8-12k": (8000, 12000), "12-16k": (12000, 16000)}


def _eq_curve(f, gains: np.ndarray) -> np.ndarray:
    """Gain (dB) at frequencies f for per-band gains: band centres joined in log frequency, 500-1000 Hz
    (the reference band) held at 0, then smoothed over 1/6 octave. The smoothing is in octaves, not
    Hz: a fixed width in Hz is wider than a whole band in the bass and smeared the low bands together
    (asking +3 dB at 60-120 Hz between cuts on either side used to lower it)."""
    keys = list(BANDS)
    cs = [np.sqrt(a * b) for a, b in BANDS.values()]
    ref = keys.index("1-2k")
    cs = [20, cs[0] * 0.75] + cs[:ref] + [np.sqrt(500 * 1000)] + cs[ref:] + [24000]
    gd = [gains[0], gains[0]] + list(gains[:ref]) + [0.0] + list(gains[ref:]) + [gains[-1]]
    grid = np.linspace(np.log2(20), np.log2(24000), 1200)  # ~1/116 octave steps
    g = np.interp(grid, np.log2(cs), gd)
    sigma = (1 / 6) / (grid[1] - grid[0])
    k = np.exp(-0.5 * (np.arange(-int(3 * sigma), int(3 * sigma) + 1) / sigma) ** 2)
    g = np.convolve(np.pad(g, len(k) // 2, mode="edge"), k / k.sum(), mode="valid")
    return np.interp(np.log2(np.maximum(f, 20)), grid, g)


def match_eq(x, sr, target, max_db=4.0):
    """Static zero-phase tonal match toward a target octave profile (dB re 500-1k).

    Band gains are clipped to +-max_db. One correction pass measures what the first got and makes up
    the shortfall, because neighbouring bands' gains pull on each other."""
    cur = octave_profile(x, sr)
    want = np.array([np.clip(target[k] - cur[k], -max_db, max_db) for k in BANDS])
    f, Z = stft(x, sr)
    gd = want.copy()
    for i in range(2):
        y = istft(Z * (10 ** (_eq_curve(f, gd) / 20))[None, :, None], sr, len(x))
        if i == 0:
            got = octave_profile(y, sr)
            gd = np.clip(gd + (want - np.array([got[k] - cur[k] for k in BANDS])), -max_db - 2, max_db + 2)
    return y, dict(zip(BANDS, want.round(1).tolist()))
