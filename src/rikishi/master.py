"""Mastering chain and delivery exports."""
from __future__ import annotations

import os

import numpy as np
import soundfile as sf

from .audio import resample, save, tpdf_dither, true_peak_db
from .debird import debird
from .dsp import compress, decrunch, eq, lufs, match_eq, mono_bass, tp_limit

#: 'Halfway to a modern studio balance' target (octave bands, dB relative to 500-1000 Hz).
STUDIO_TARGET = {"40-60": 7.5, "60-120": 8.5, "120-250": 4.5, "250-500": 1.5, "1-2k": -2.8,
                 "2-4k": -7.5, "4-8k": -14.0, "8-12k": -18.5, "12-16k": -23.5}


def master(x: np.ndarray, sr: int, target_lufs: float = -11.5, ceiling_dbtp: float = -1.0,
           tonal_target: dict | None = STUDIO_TARGET, mono_below_hz: float = 110, log=print):
    """HPF -> match EQ -> mono bass -> glue compression -> true-peak limiting to target loudness."""
    L: dict = {}
    y = eq(x, sr, [("hp", 25, 0, 2)])
    if tonal_target:
        y, L["match_eq_db"] = match_eq(y, sr, tonal_target)
    if mono_below_hz:
        y = mono_bass(y, sr, mono_below_hz)
    y = y * 10 ** ((-16 - lufs(y, sr)) / 20)
    y, L["glue"] = compress(y, sr, thr=-17, ratio=2, att_ms=30, rel_ms=250, knee=6, sc_hp=90)
    gain = target_lufs - lufs(y, sr)
    for _ in range(5):
        z, lim = tp_limit(y * 10 ** (gain / 20), sr, ceiling_db=ceiling_dbtp)
        err = target_lufs - lufs(z, sr)
        if abs(err) < 0.05:
            break
        gain += err
    L["limiter"] = lim
    log(f"  master: {lufs(z, sr):.2f} LUFS-I, {true_peak_db(z, sr):.2f} dBTP, "
        f"limiter max {lim['max_gr_db']:.1f} dB")
    return z, L


def repair_mix(x: np.ndarray, sr: int, use_debird: bool = True):
    """Lightweight full-mix repair (no stem separation): de-bird + gentle de-crunch."""
    L: dict = {}
    if use_debird:
        x, L["debird"] = debird(x, sr, lo=2500, prom=4.5, max_ms=70)
    x, L["decrunch"] = decrunch(x, sr, 5000, 9000, 0.6, -6, compensate=True)
    return x, L


def export(z: np.ndarray, sr: int, out_dir: str, stem: str, ceiling_dbtp: float = -1.0) -> dict:
    """Write delivery files: 24-bit at the working rate, 16-bit/44.1 kHz dithered for distributors,
    and a lossless FLAC of the 16-bit file. Returns {name: path}."""
    os.makedirs(out_dir, exist_ok=True)
    files = {}
    p24 = os.path.join(out_dir, f"{stem} 24bit {sr // 1000 if sr % 1000 == 0 else sr / 1000}k.wav")
    save(p24, tpdf_dither(z, 24, seed=1), sr, "PCM_24")
    files["hires_wav"] = p24
    z44 = resample(z, sr, 44100)
    tp = true_peak_db(z44, 44100)
    if tp > ceiling_dbtp:  # resampling can nudge inter-sample peaks up a hair
        z44 = z44 * 10 ** ((ceiling_dbtp - tp - 0.02) / 20)
    p16 = os.path.join(out_dir, f"{stem} 16bit 44k1.wav")
    save(p16, tpdf_dither(z44, 16, seed=2), 44100, "PCM_16")
    files["cd_wav"] = p16
    pf = os.path.join(out_dir, f"{stem} 16bit 44k1.flac")
    data, _ = sf.read(p16, dtype="int16", always_2d=True)
    sf.write(pf, data, 44100, subtype="PCM_16", format="FLAC")
    files["cd_flac"] = pf
    return files
