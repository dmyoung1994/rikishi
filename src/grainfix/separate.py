"""Stem separation via python-audio-separator (models are downloaded on first use).

All models run at 44.1 kHz, their native rate. We resample in and out with libsoxr (linear
phase), and build every 'remainder' stem by subtraction so the stems always sum back to the input.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from .audio import fit_length, load, resample, save

VOCAL_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"         # BS-Roformer Viperx 1297
STEMS_MODEL = "BS-Roformer-SW.ckpt"                                 # bass/drums/guitar/piano/other/vocals
DEREVERB_MODEL = "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"
MODEL_SR = 44100
STEM_NAMES = ("vocals_raw", "vocal_dry", "vocal_room", "drums", "bass", "guitar", "music")


def default_model_dir() -> str:
    return os.path.join(os.path.expanduser("~"), ".cache", "grainfix", "models")


def _separator(model: str, model_dir: str):
    try:
        from audio_separator.separator import Separator
    except ImportError as e:  # pragma: no cover
        raise ImportError("Stem separation needs the 'separate' extra: pip install 'grainfix[separate]'") from e
    sep = Separator(model_file_dir=model_dir, output_dir=None, sample_rate=MODEL_SR, use_soundfile=True,
                    log_level=30)
    sep.load_model(model_filename=model)
    return sep


def _run(model: str, x44: np.ndarray, model_dir: str) -> dict[str, np.ndarray]:
    out = _separator(model, model_dir).separate_numpy(x44.astype(np.float32), MODEL_SR)
    return {k.strip().lower(): np.asarray(v, dtype=np.float64) for k, v in out.items()}


def _pick(stems: dict[str, np.ndarray], *names: str) -> np.ndarray:
    for n in names:
        if n in stems:
            return stems[n]
    raise KeyError(f"none of {names} in separator output {list(stems)}")


def _fingerprint(x: np.ndarray, sr: int) -> str:
    h = hashlib.sha256(np.ascontiguousarray(x[:: max(1, len(x) // 200000)]).tobytes())
    h.update(f"{sr}|{len(x)}|{VOCAL_MODEL}|{STEMS_MODEL}|{DEREVERB_MODEL}".encode())
    return h.hexdigest()[:16]


def separate(x: np.ndarray, sr: int, cache_dir: str, model_dir: str | None = None,
             vocal_override: np.ndarray | None = None, log=print) -> dict[str, np.ndarray]:
    """Split a stereo mix into stems that sum back to the input.

    Returns arrays at `sr` with len(x) frames:
      vocals_raw  lead vocal as separated (incl. its baked-in reverb)
      vocal_dry   vocal with the reverb removed
      vocal_room  the removed reverb (vocal_dry + vocal_room ~= vocal source)
      drums, bass, guitar, music (= everything else; drums+bass+guitar+music = mix - vocals_raw)
    Results are cached in cache_dir keyed by the audio content.
    """
    model_dir = model_dir or default_model_dir()
    os.makedirs(cache_dir, exist_ok=True)
    stamp = os.path.join(cache_dir, "stems.json")
    fp = _fingerprint(x, sr) + ("+override" if vocal_override is not None else "")
    if os.path.exists(stamp) and json.load(open(stamp)).get("fingerprint") == fp \
            and all(os.path.exists(os.path.join(cache_dir, f"{k}.wav")) for k in STEM_NAMES):
        log("  using cached stems")
        return {k: fit_length(load(os.path.join(cache_dir, f"{k}.wav"))[0], len(x)) for k in STEM_NAMES}

    n = len(x)
    back = lambda y: fit_length(resample(y, MODEL_SR, sr), n)  # noqa: E731
    x44 = resample(x, sr, MODEL_SR)

    log(f"  vocals: {VOCAL_MODEL}")
    vocals_raw = back(_pick(_run(VOCAL_MODEL, x44, model_dir), "vocals", "vocal"))
    inst = x - vocals_raw                                           # nulls with the input by construction

    log(f"  instrument stems: {STEMS_MODEL}")
    st = _run(STEMS_MODEL, resample(inst, sr, MODEL_SR), model_dir)
    drums, bass, guitar = (back(_pick(st, k)) for k in ("drums", "bass", "guitar"))
    music = inst - drums - bass - guitar                            # other + piano + residue

    vsrc = vocals_raw if vocal_override is None else fit_length(vocal_override, n)
    log(f"  de-reverb: {DEREVERB_MODEL}")
    dv = _run(DEREVERB_MODEL, resample(vsrc, sr, MODEL_SR), model_dir)
    vocal_dry = back(_pick(dv, "noreverb", "dry", "no reverb"))
    vocal_room = vsrc - vocal_dry

    out = dict(vocals_raw=vocals_raw, vocal_dry=vocal_dry, vocal_room=vocal_room,
               drums=drums, bass=bass, guitar=guitar, music=music)
    for k, v in out.items():
        save(os.path.join(cache_dir, f"{k}.wav"), v, sr)
    json.dump({"fingerprint": fp, "sr": sr}, open(stamp, "w"))
    return out
