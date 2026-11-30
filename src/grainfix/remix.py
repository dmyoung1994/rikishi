"""Per-stem 'studio' remix: clean each stem, give the vocal a dry, controlled sound with a new
space, add punch to drums and control to bass, carve room for the vocal, and sum."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import signal

from .debird import debird
from .dsp import (compress, convolve, decrunch, eq, exciter, gain_to_lufs, keyed_band_duck, lufs, ms_width,
                  plate_ir, rel_dyn_eq, saturate, transient)


@dataclass
class RemixConfig:
    debird: bool = True
    keep_room_db: float | None = -6.0    # keep the original vocal reverb this much quieter; None = fully dry
    vocal_offset_db: float = 1.0         # vocal bus level vs the original vocal
    plate_below_lu: float = 17.0         # new plate return sits this far under the dry vocal
    slap_below_lu: float = 24.0          # 95 ms slapback level under the dry vocal (None disables)
    bass_offset_db: float = -1.5
    drums_offset_db: float = 0.5
    music_duck_db: float = 2.5           # dip 1.5-5 kHz in the music while the vocal sings
    guitar_duck_db: float = 1.5
    drum_punch_db: float = 2.5           # transient boost cap
    vocal_comp: tuple = (-25.0, 3.0)     # (threshold dB at -20 LUFS, ratio) leveling stage
    extra: dict = field(default_factory=dict)


def _hp(x, sr, f, order=2):
    return signal.sosfilt(signal.butter(order, f, "highpass", fs=sr, output="sos"), x, axis=0)


def _lp(x, sr, f, order=2):
    return signal.sosfilt(signal.butter(order, f, "lowpass", fs=sr, output="sos"), x, axis=0)


def remix(stems: dict[str, np.ndarray], sr: int, cfg: RemixConfig = RemixConfig(), log=print):
    """stems: output of grainfix.separate.separate (optionally with a restored vocal_dry).
    Returns (mix, processed_stems, log_dict)."""
    L: dict = {}
    ref = {k: lufs(stems[k], sr) for k in ("drums", "bass", "guitar", "music")}
    music = stems["music"].copy()

    # ---------------- vocal
    log("  vocal chain")
    vsrc = stems["vocal_dry"].copy()
    if cfg.keep_room_db is not None:
        vsrc = vsrc + stems["vocal_room"] * 10 ** (cfg.keep_room_db / 20)
    v = _hp(vsrc, sr, 90)
    music = music + (vsrc - v)                       # low end removed from the vocal isn't lost
    if cfg.debird:
        v, L["vocal_debird"] = debird(v, sr, lo=1500, prom=4, max_ms=80)
    v, L["vocal_decrunch"] = decrunch(v, sr, 2500, 6000, 0.85, -8, compensate=True)
    v, L["vocal_presence"] = rel_dyn_eq(v, sr, 2500, 5000, 0, 3, 4, pct=75)
    v, L["vocal_sibilance"] = rel_dyn_eq(v, sr, 5500, 10000, 0, 4, 6, pct=85, att_ms=2, rel_ms=60)
    v = eq(v, sr, [("peak", 280, -1.5, 1.0), ("peak", 1800, 0.8, 1.0), ("peak", 4200, -0.5, 2.0)])
    v = gain_to_lufs(v, sr, -20)
    v, L["vocal_peak_comp"] = compress(v, sr, thr=-17, ratio=4, att_ms=1.5, rel_ms=50, knee=4, rms_ms=1, sc_hp=150)
    v, L["vocal_level_comp"] = compress(v, sr, thr=cfg.vocal_comp[0], ratio=cfg.vocal_comp[1], att_ms=12,
                                        rel_ms=160, knee=8, sc_hp=150)
    v = saturate(v, drive=2.2, mix=0.18)
    v = exciter(v, sr, (3000, 7000), hp=8500, drive=4, level_db=-16)
    v = eq(v, sr, [("highshelf", 10500, 1.5, 0.7)])
    lv = lufs(v, sr)
    plate = convolve(_lp(_hp(v, sr, 300), sr, 7000), plate_ir(sr, rt=(1.8, 1.4, 0.8), predelay_ms=28))
    vbus = v + plate * 10 ** ((lv - cfg.plate_below_lu - lufs(plate, sr)) / 20)
    if cfg.slap_below_lu is not None:
        d = int(0.095 * sr)
        slap = np.zeros_like(v)
        slap[d:] = _lp(_hp(v, sr, 400), sr, 4500)[:-d]
        vbus = vbus + slap * 10 ** ((lv - cfg.slap_below_lu - lufs(slap, sr)) / 20)
    vbus = vbus * 10 ** ((lufs(stems["vocals_raw"], sr) + cfg.vocal_offset_db - lufs(vbus, sr)) / 20)

    # ---------------- drums
    log("  drums chain")
    dr = _hp(stems["drums"], sr, 28)
    if cfg.debird:
        dr, L["drums_debird"] = debird(dr, sr, lo=2500, prom=4, max_ms=80)
    dr, L["drums_decrunch"] = decrunch(dr, sr, 6000, 12000, 0.6, -6, compensate=True)
    dr, L["drums_transient"] = transient(dr, sr, amount_db=cfg.drum_punch_db)
    dr = eq(dr, sr, [("peak", 400, -1.5, 1.2), ("peak", 60, 1.0, 1.0)])
    dn = gain_to_lufs(dr, sr, -18)
    sq, L["drums_parallel"] = compress(dn, sr, thr=-28, ratio=6, att_ms=1, rel_ms=60, knee=4, rms_ms=1)
    dr = gain_to_lufs(dn + sq * 10 ** (-9 / 20), sr, ref["drums"] + cfg.drums_offset_db)

    # ---------------- bass
    log("  bass chain")
    b = gain_to_lufs(_hp(stems["bass"], sr, 30), sr, -20)
    b, L["bass_comp"] = compress(b, sr, thr=-23, ratio=3, att_ms=15, rel_ms=140, knee=6)
    b = eq(saturate(b, drive=3.0, mix=0.2), sr, [("peak", 220, -1.5, 1.0)])
    b = np.repeat(b.mean(1, keepdims=True), 2, 1)
    b = gain_to_lufs(b, sr, ref["bass"] + cfg.bass_offset_db)

    # ---------------- guitar
    log("  guitar chain")
    g = _hp(stems["guitar"], sr, 90)
    if cfg.debird:
        g, L["guitar_debird"] = debird(g, sr, lo=2000, prom=4, max_ms=80)
    g, L["guitar_decrunch"] = decrunch(g, sr, 4000, 9000, 0.6, -6, compensate=True)
    g = eq(g, sr, [("peak", 300, -1.0, 1.0)])
    g, L["guitar_duck"] = keyed_band_duck(g, v, sr, 1500, 5000, depth_db=cfg.guitar_duck_db)
    g = gain_to_lufs(g, sr, ref["guitar"]) if np.isfinite(ref["guitar"]) else g

    # ---------------- music (everything else)
    log("  music chain")
    mu = _hp(music, sr, 30)
    if cfg.debird:
        mu, L["music_debird"] = debird(mu, sr, lo=2000, prom=4, max_ms=80)
    mu, L["music_decrunch"] = decrunch(mu, sr, 5000, 9000, 0.6, -6, compensate=True)
    mu, L["music_duck"] = keyed_band_duck(mu, v, sr, 1500, 5000, depth_db=cfg.music_duck_db)
    mu = gain_to_lufs(ms_width(mu, sr, side_db=1.0, above=300), sr, ref["music"])

    mix = vbus + dr + b + g + mu
    return mix, dict(vocal=vbus, drums=dr, bass=b, guitar=g, music=mu), L
