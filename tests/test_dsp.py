import json
import os

import numpy as np
import pytest
from scipy import signal

from rikishi.audio import load, true_peak_db, tpdf_dither
from rikishi.debird import debird
from rikishi.dsp import compress, lufs, tp_limit
from rikishi.master import export, master
from rikishi.metrics import NOISE_BASELINE, birdies

SR = 48000
RNG = np.random.default_rng(0)


def pink(n, ch=2):
    w = RNG.standard_normal((n, ch))
    b = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
    a = [1, -2.494956002, 2.017265875, -0.522189400]
    return signal.lfilter(b, a, w, axis=0)


def music_like(seconds=12):
    """Pink noise bed + a few sustained tones + periodic 'kick' bursts with real peaks."""
    n = seconds * SR
    t = np.arange(n) / SR
    x = pink(n) * 0.05
    for f in (220, 440, 660, 1320):
        x += (0.05 * np.sin(2 * np.pi * f * t))[:, None]
    for k in range(0, n, SR // 2):
        m = min(n - k, 2400)
        x[k:k + m] += (np.exp(-np.arange(m) / 400) * np.sin(2 * np.pi * 60 * np.arange(m) / SR) * 0.9)[:, None]
    return x


def with_birdies(x, count=1500, amp=0.004, seed=1):
    """Inject short (8-25 ms) tonal fragments at random 3-12 kHz frequencies, ~14 dB above a
    0.01-rms white-noise bed in a 1024-point STFT bin (like codec/vocoder birdies)."""
    r = np.random.default_rng(seed)
    y = x.copy()
    for _ in range(count):
        f = r.uniform(3000, 12000)
        d = int(r.uniform(0.008, 0.025) * SR)
        s = r.integers(0, len(x) - d)
        y[s:s + d] += (amp * np.hanning(d) * np.sin(2 * np.pi * f * np.arange(d) / SR))[:, None]
    return y


def test_noise_baseline_matches_constant():
    assert birdies(pink(10 * SR), SR) == pytest.approx(NOISE_BASELINE, abs=2.5)


def test_debird_removes_injected_birdies_and_keeps_level():
    clean = RNG.standard_normal((10 * SR, 2)) * 0.01
    dirty = with_birdies(clean)
    b_clean, b_dirty = birdies(clean, SR), birdies(dirty, SR)
    assert b_dirty > b_clean + 4
    fixed, stats = debird(dirty, SR)
    assert stats["repaired"] > 0
    assert b_dirty - birdies(fixed, SR) > 0.5 * (b_dirty - b_clean)   # removes most of the excess
    assert abs(lufs(fixed, SR) - lufs(dirty, SR)) < 0.5


def test_debird_keeps_long_partials():
    n = 6 * SR
    t = np.arange(n) / SR
    tone = (0.1 * np.sin(2 * np.pi * 5000 * t))[:, None].repeat(2, 1) + pink(n) * 0.002
    fixed, _ = debird(tone, SR)
    f, P0 = signal.welch(tone[:, 0], SR, nperseg=4096)
    _, P1 = signal.welch(fixed[:, 0], SR, nperseg=4096)
    k = np.argmin(abs(f - 5000))
    assert 10 * np.log10(P1[k] / P0[k]) > -0.5


def test_true_peak_limiter_respects_ceiling():
    x = music_like() * 2.0
    y, st = tp_limit(x, SR, ceiling_db=-1.0)
    assert true_peak_db(y, SR) <= -0.99
    assert st["max_gr_db"] > 0


def test_compressor_handles_digital_silence():
    x = np.zeros((SR, 2))
    x[: SR // 2] = music_like(1)[: SR // 2]
    y, _ = compress(x, SR, thr=-20, ratio=3, att_ms=5, rel_ms=100)
    assert np.isfinite(y).all()


def test_master_hits_loudness_and_ceiling():
    x = music_like(15) * 0.3
    z, _ = master(x, SR, target_lufs=-12.0, ceiling_dbtp=-1.0, log=lambda *_: None)
    assert lufs(z, SR) == pytest.approx(-12.0, abs=0.15)
    assert true_peak_db(z, SR) <= -0.99


def test_export_writes_valid_deliverables(tmp_path):
    x = music_like(5) * 0.3
    z, _ = master(x, SR, -12.0, -1.0, log=lambda *_: None)
    files = export(z, SR, str(tmp_path), "song")
    for p in files.values():
        assert os.path.exists(p)
    y16, sr16 = load(files["cd_wav"])
    yfl, _ = load(files["cd_flac"])
    assert sr16 == 44100
    assert np.array_equal(y16, yfl)                      # FLAC is bit-identical to the 16-bit WAV
    assert true_peak_db(y16, 44100) <= -0.95


def test_tpdf_dither_quantises():
    y = tpdf_dither(np.full((1000, 2), 0.123456), 16)
    assert np.allclose(np.round(y * 32768), y * 32768)


def test_player_build(tmp_path):
    from rikishi.player import build, spotify_level
    a, b = music_like(4) * 0.2, music_like(4) * 0.6
    import soundfile as sf
    sf.write(tmp_path / "a.wav", a, SR, subtype="FLOAT")
    sf.write(tmp_path / "b.wav", b, SR, subtype="FLOAT")
    out = build(str(tmp_path / "a.wav"), str(tmp_path / "b.wav"), str(tmp_path / "p"), "Orig", "New")
    cfg = json.load(open(os.path.join(out, "ab.json")))
    assert cfg["a"]["label"] == "Orig" and os.path.exists(os.path.join(out, "index.html"))
    for k in ("a", "b"):
        x, sr = load(os.path.join(out, cfg[k]["file"]))
        assert lufs(x, sr) == pytest.approx(-16.0, abs=0.1)
    assert max(cfg["a"]["spotify_db"], cfg["b"]["spotify_db"]) == 0
    # Spotify never raises a track whose true peak is already above -1 dBTP
    assert spotify_level(-15.0, 0.1) == -15.0
    assert spotify_level(-11.5, -1.0) == -14.0


def test_spectrograms_render(tmp_path):
    from rikishi.spectro import busiest_window, render
    import soundfile as sf
    a = music_like(6) * 0.2
    b = with_birdies(a, count=400, amp=0.02)
    b[3 * SR: int(4.5 * SR)] += RNG.standard_normal((int(1.5 * SR), 2)) * 0.05   # bright burst at 3 s
    sf.write(tmp_path / "a.wav", a, SR, subtype="FLOAT")
    sf.write(tmp_path / "b.wav", b, SR, subtype="FLOAT")
    files = render([str(tmp_path / "a.wav"), str(tmp_path / "b.wav")], str(tmp_path / "s"), ["a", "b"])
    assert set(files) == {"overview", "grain", "grain_diff", "tonal_balance", "dynamics"}
    for p in files.values():
        assert os.path.getsize(p) > 10_000
    assert json.load(open(tmp_path / "s" / "spectrograms.json"))["labels"] == ["a", "b"]
    assert 2.0 <= busiest_window(b, SR) <= 3.5


def test_doctor_reports_core_ok():
    from rikishi.doctor import doctor
    rep = doctor()
    assert rep["ok"] and rep["can"]["master (fast, no separation)"]
    assert all("fix" in c for c in rep["checks"] if not c["ok"])
