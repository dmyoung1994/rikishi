"""End-to-end: decode -> separate -> (optional Apollo) -> stem remix -> master -> exports -> report."""
from __future__ import annotations

import json
import os
import time

from .audio import load, resample, save, to_stereo
from .genres import preset
from .master import export, master, repair_mix
from .metrics import report
from .remix import RemixConfig, remix


def _work_sr(sr: int) -> int:
    return sr if sr in (44100, 48000, 88200, 96000) else 48000


def run(input_path: str, out_dir: str, target_lufs: float = -11.5, ceiling_dbtp: float = -1.0,
        cfg: RemixConfig | None = None, use_apollo: bool = True, apollo_weights: str | None = None,
        model_dir: str | None = None, name: str | None = None, keep_stems: bool = True,
        make_player: bool = True, make_spectrograms: bool = True, genre: str | None = None,
        log=print) -> dict:
    """Full studio pipeline. Returns the report dict (also written to <out>/report.json).

    genre picks the master's tonal target and bass mono point (rikishi.genres); the stem and
    loudness settings of a preset are applied by the caller (cfg, target_lufs)."""
    from .separate import separate  # heavy optional dependency
    t0 = time.time()
    cfg = cfg or RemixConfig()
    g = preset(genre)
    name = name or os.path.splitext(os.path.basename(input_path))[0]
    os.makedirs(out_dir, exist_ok=True)

    log(f"[1/5] decoding {input_path}")
    x, sr0 = load(input_path)
    sr = _work_sr(sr0)
    x = to_stereo(resample(x, sr0, sr))

    log("[2/5] separating stems")
    stem_dir = os.path.join(out_dir, "stems")
    stems = separate(x, sr, stem_dir, model_dir=model_dir, log=log)
    if use_apollo:
        log("  Apollo restoration on the vocal, then de-reverb again")
        from .restore import apollo_restore
        restored = apollo_restore(stems["vocals_raw"], sr, apollo_weights, model_dir=model_dir, log=log)
        stems = separate(x, sr, os.path.join(out_dir, "stems_apollo"), model_dir=model_dir,
                         vocal_override=restored, log=log)

    voice_log = None
    if cfg.clean_voice_db:
        log(f"  voice clean-up: haze between the harmonics down up to {cfg.clean_voice_db:g} dB")
        from .voice import clean_voice, harmonic_clarity, track_pitch
        pitch = track_pitch(stems["vocal_dry"], sr)
        before = harmonic_clarity(stems["vocal_dry"], sr, pitch)
        stems = dict(stems)
        stems["vocal_dry"], voice_log = clean_voice(stems["vocal_dry"], sr, cfg.clean_voice_db, pitch=pitch)
        voice_log["clarity_db_before"] = before
        voice_log["clarity_db_after"] = harmonic_clarity(stems["vocal_dry"], sr, pitch)
        log(f"  harmonic clarity (dB) {before} -> {voice_log['clarity_db_after']}")

    log("[3/5] studio remix")
    mix, processed, remix_log = remix(stems, sr, cfg, log=log)
    if voice_log:
        remix_log["voice_cleanup"] = voice_log
    if keep_stems:
        for k, v in processed.items():
            save(os.path.join(stem_dir, "processed", f"{k}.wav"), v, sr)

    log("[4/5] mastering")
    z, master_log = master(mix, sr, target_lufs, ceiling_dbtp, tonal_target=g["target"],
                           mono_below_hz=g["mono_below_hz"], log=log)
    files = export(z, sr, out_dir, f"{name} - rikishi master", ceiling_dbtp)

    log("[5/5] measuring")
    rep = dict(input=os.path.basename(input_path), genre=g["name"], seconds=round(time.time() - t0, 1),
               before=report(x, sr), after=report(z, sr), files={k: os.path.basename(v) for k, v in files.items()},
               tonal_target=g["target"], remix=_jsonable(remix_log), master=_jsonable(master_log))
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=1)
    if make_player:
        from .player import build, suggest_jumps
        build(input_path, files["hires_wav"], os.path.join(out_dir, "ab-player"), "Original", "rikishi master",
              title=f"{name}: original vs rikishi", jumps=suggest_jumps(z, sr))
    if make_spectrograms:
        _spectrograms(input_path, files["hires_wav"], out_dir, log, g)
    _summary(rep, log)
    return rep


def run_mix_only(input_path: str, out_dir: str, target_lufs: float = -11.5, ceiling_dbtp: float = -1.0,
                 use_debird: bool = True, name: str | None = None, make_player: bool = True,
                 make_spectrograms: bool = True, genre: str | None = None, log=print) -> dict:
    """No separation: repair the full mix (de-bird + de-crunch) and master it. Fast, CPU-only."""
    t0 = time.time()
    g = preset(genre)
    name = name or os.path.splitext(os.path.basename(input_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    x, sr0 = load(input_path)
    sr = _work_sr(sr0)
    x = to_stereo(resample(x, sr0, sr))
    log("[1/3] repairing the mix")
    y, rlog = repair_mix(x, sr, use_debird)
    log("[2/3] mastering")
    z, mlog = master(y, sr, target_lufs, ceiling_dbtp, tonal_target=g["target"],
                     mono_below_hz=g["mono_below_hz"], log=log)
    files = export(z, sr, out_dir, f"{name} - rikishi master", ceiling_dbtp)
    log("[3/3] measuring")
    rep = dict(input=os.path.basename(input_path), genre=g["name"], seconds=round(time.time() - t0, 1),
               before=report(x, sr), after=report(z, sr), files={k: os.path.basename(v) for k, v in files.items()},
               tonal_target=g["target"], repair=_jsonable(rlog), master=_jsonable(mlog))
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=1)
    if make_player:
        from .player import build, suggest_jumps
        build(input_path, files["hires_wav"], os.path.join(out_dir, "ab-player"), "Original", "rikishi master",
              title=f"{name}: original vs rikishi", jumps=suggest_jumps(z, sr))
    if make_spectrograms:
        _spectrograms(input_path, files["hires_wav"], out_dir, log, g)
    _summary(rep, log)
    return rep


def _spectrograms(input_path: str, master_path: str, out_dir: str, log, g: dict) -> None:
    from .spectro import render
    d = os.path.join(out_dir, "spectrograms")
    render([input_path, master_path], d, ["original", "rikishi"], reference=g["target"],
           reference_label=f"{g['name']} target (band average)")
    log(f"  spectrograms: {d}")


def _jsonable(d):
    if isinstance(d, dict):
        return {k: _jsonable(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [_jsonable(v) for v in d]
    try:
        return float(d) if not isinstance(d, (int, str, bool)) else d
    except (TypeError, ValueError):
        return str(d)


def _summary(rep: dict, log) -> None:
    b, a = rep["before"], rep["after"]
    log("")
    log(f"  loudness   {b['lufs_i']:>7.2f} -> {a['lufs_i']:.2f} LUFS-I")
    log(f"  true peak  {b['true_peak_dbtp']:>7.2f} -> {a['true_peak_dbtp']:.2f} dBTP")
    if "birdies_per_s_per_khz" in a:
        log(f"  birdies    {b['birdies_per_s_per_khz']:>7.1f} -> {a['birdies_per_s_per_khz']:.1f} "
            f"per s per kHz (natural noise ~{a['birdies_noise_baseline']})")
    log(f"  done in {rep['seconds']} s")
