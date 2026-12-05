"""Genre presets: what "finished" sounds like differs by genre, most of all in the low end.

rikishi's master EQs a song halfway toward a target tonal balance. The default target is a
modern pop/studio balance; for EDM or hip-hop it takes the weight out of the low end (on one
AI EDM song the low end ended ~5 dB lower against the mids, with the kicks' attack intact),
and for acoustic music it leaves too much. A preset sets the target and the few stem and master
settings that go with it. Explicit command-line settings override the preset.

Targets are offsets (dB) from STUDIO_TARGET, per octave band relative to 500-1000 Hz. They are
starting points from typical genre balances, not measurements of particular records.
"""
from __future__ import annotations

#: 'Halfway to a modern studio balance' target (octave bands, dB relative to 500-1000 Hz).
STUDIO_TARGET = {"40-60": 7.5, "60-120": 8.5, "120-250": 4.5, "250-500": 1.5, "1-2k": -2.8,
                 "2-4k": -7.5, "4-8k": -14.0, "8-12k": -18.5, "12-16k": -23.5}


def _target(**offsets: float) -> dict:
    keys = {k.replace("_", "-").replace("hz", ""): v for k, v in offsets.items()}
    unknown = set(keys) - set(STUDIO_TARGET)
    if unknown:
        raise ValueError(f"unknown bands {unknown}")
    return {band: round(level + keys.get(band, 0.0), 1) for band, level in STUDIO_TARGET.items()}


# Each preset: tonal target, loudness (LUFS-I), bass stem level (dB vs the original), bass
# compression (threshold dB at -20 LUFS, ratio), drum transient boost cap (dB), bass mono below (Hz).
GENRES: dict[str, dict] = {
    "pop": dict(  # the default, unchanged from earlier versions
        target=STUDIO_TARGET, lufs=-11.5, bass_db=-1.5, bass_comp=(-23.0, 3.0), drum_punch_db=2.5,
        mono_below_hz=110),
    "edm": dict(  # heavy sub and kick, bright top, loud
        target=_target(**{"40-60": 4.0, "60-120": 3.0, "120-250": 1.0, "8-12k": 1.0, "12-16k": 1.5}),
        lufs=-10.0, bass_db=1.0, bass_comp=(-20.0, 2.0), drum_punch_db=3.5, mono_below_hz=120),
    "hiphop": dict(  # heavy sub, forward vocal presence
        target=_target(**{"40-60": 4.5, "60-120": 3.0, "120-250": 0.5, "2-4k": 0.5}),
        lufs=-10.0, bass_db=1.0, bass_comp=(-20.0, 2.0), drum_punch_db=3.5, mono_below_hz=120),
    "rock": dict(  # less sub, more bite in the upper mids
        target=_target(**{"40-60": -1.5, "60-120": -0.5, "120-250": 0.5, "2-4k": 1.0, "4-8k": 0.5}),
        lufs=-10.5, bass_db=-1.0, bass_comp=(-23.0, 3.0), drum_punch_db=3.0, mono_below_hz=100),
    "acoustic": dict(  # light low end, natural dynamics, quieter master
        target=_target(**{"40-60": -4.0, "60-120": -2.5, "120-250": -0.5, "1-2k": 0.5, "2-4k": 0.5}),
        lufs=-14.0, bass_db=-1.5, bass_comp=(-23.0, 2.5), drum_punch_db=1.0, mono_below_hz=90),
}
DEFAULT_GENRE = "pop"


def preset(name: str | None) -> dict:
    name = (name or DEFAULT_GENRE).lower()
    if name not in GENRES:
        raise SystemExit(f"Unknown genre '{name}'. Choose from: {', '.join(GENRES)}.")
    return dict(GENRES[name], name=name)
