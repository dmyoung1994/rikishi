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


def test_clean_voice_deepens_gaps_between_harmonics():
    pytest.importorskip("librosa")
    from rikishi.voice import clean_voice, harmonic_clarity
    n = 4 * SR
    t = np.arange(n) / SR
    f0 = 300.0
    voice = sum(np.sin(2 * np.pi * k * f0 * t) / k for k in range(1, 34))
    x = np.stack([voice, voice], 1) * 0.1 + RNG.standard_normal((n, 2)) * 0.004
    # a known, steady note, as track_pitch would report it
    pitch = (np.full(int(4 / 0.005), f0), np.full(int(4 / 0.005), 0.95), 0.005)
    y, log = clean_voice(x, SR, 10, pitch=pitch)
    assert y.shape == x.shape and log["pct_frames_cleaned"] > 90
    before, after = harmonic_clarity(x, SR, pitch), harmonic_clarity(y, SR, pitch)
    assert after["3-6k"] > before["3-6k"] + 4 and after["6-10k"] > before["6-10k"] + 4
    # below 2.5 kHz the voice passes through untouched
    low = lambda z: signal.sosfiltfilt(signal.butter(6, 2000, "low", fs=SR, output="sos"), z, axis=0)
    assert np.allclose(low(y)[SR:-SR], low(x)[SR:-SR], atol=2e-3)
    # the harmonics themselves keep their level (within 1 dB) where it cleans
    hi = lambda z: signal.sosfiltfilt(signal.butter(4, [3000, 9000], "band", fs=SR, output="sos"), z, axis=0)
    harm = hi(np.stack([voice, voice], 1) * 0.1)[SR:-SR]
    gain = np.sum(hi(y)[SR:-SR] * harm) / np.sum(harm * harm)
    assert abs(20 * np.log10(gain)) < 1


def test_clean_voice_preserves_second_sustained_pitch():
    pytest.importorskip("librosa")
    from rikishi.voice import clean_voice
    t = np.arange(2 * SR) / SR
    lead = sum(np.sin(2 * np.pi * k * 300 * t) / k for k in range(1, 30))
    harmony = sum(np.sin(2 * np.pi * k * 440 * t) / k for k in range(1, 22))
    x = 0.1 * (lead + harmony) + np.random.default_rng(14).normal(0, 0.001, len(t))
    pitch = (np.full(400, 300.), np.full(400, .95), .005)
    y, _ = clean_voice(x, SR, 10, pitch=pitch)
    # The 440 Hz singer has harmonics between the tracked singer's harmonics.
    for hz in (3080, 3520, 3960, 4840, 5720):
        basis = np.exp(-2j * np.pi * hz * t[SR // 2:-SR // 2])
        original = abs(np.dot(x[SR // 2:-SR // 2], basis))
        cleaned = abs(np.dot(y[SR // 2:-SR // 2], basis))
        assert 20 * np.log10(cleaned / original) > -2


def test_gain_to_lufs_handles_stems_below_the_loudness_gate():
    from rikishi.dsp import gain_to_lufs

    quiet = np.full((SR, 2), 1e-6)
    assert np.array_equal(gain_to_lufs(quiet, SR, -20), quiet)
    audible = .1 * np.sin(2*np.pi*300*np.arange(SR)/SR)
    assert np.array_equal(gain_to_lufs(audible, SR, -np.inf), audible)


def test_vocal_balance_recovers_group_reply_without_bringing_back_echo():
    from rikishi.vocal_balance import balance_vocal

    t = np.arange(4 * SR) / SR
    def phrase(start, end, f0):
        env = np.clip(np.minimum(t-start, end-t) / .025, 0, 1)
        return env * sum(np.sin(2*np.pi*k*f0*t) / k for k in range(1, 10))

    lead = .18 * phrase(.4, 1.45, 223)
    echo = .06 * phrase(1.49, 1.72, 223)
    reply_a = .060 * phrase(2.05, 3.15, 307)
    reply_b = .047 * phrase(2.05, 3.15, 389)
    noise = .0004 * np.random.default_rng(13).standard_normal((len(t), 2))
    dry = np.column_stack((lead, lead))
    room = np.column_stack((echo+reply_a+.3*reply_b, echo+.3*reply_a+reply_b)) + noise
    baseline = dry + room * 10**(-6/20)
    balanced, log = balance_vocal(dry, room, SR, -6)
    rms = lambda x: np.sqrt(np.mean(x**2))
    response = (t > 2.2) & (t < 3)
    tail = (t > 1.51) & (t < 1.63)
    assert log["response_seconds"] > .4
    assert log["ensemble_seconds"] > .4
    assert rms(balanced[response]) > rms(baseline[response]) * 1.45
    assert rms(balanced[tail] - baseline[tail]) < rms(baseline[tail]) * .08
    assert np.max(np.abs(balanced[t < .35] - baseline[t < .35])) < 1e-5


def test_vocal_balance_preserves_stereo_harmony_under_an_active_lead():
    from rikishi.vocal_balance import balance_vocal

    t = np.arange(2 * SR) / SR
    lead = .11 * np.sin(2 * np.pi * 223 * t)
    harmony = sum(.055 * np.sin(2 * np.pi * 389 * k * t) / k for k in range(1, 7))
    dry = np.column_stack((lead, lead))
    room = np.column_stack((harmony, -.6 * harmony))
    baseline = dry + room * 10**(-6/20)
    balanced, report = balance_vocal(dry, room, SR, -6)
    middle = slice(SR//2, 3*SR//2)
    assert report["overlap_seconds"] > .5
    assert np.linalg.norm(np.diff(balanced[middle], axis=1)) > 1.4 * np.linalg.norm(
        np.diff(baseline[middle], axis=1))
    lead_projection = lambda x: np.dot(x[middle].mean(1), lead[middle])
    assert lead_projection(balanced) == pytest.approx(lead_projection(baseline), rel=.01)


def test_stronger_vocal_static_cut_preserves_more_tone_than_haze():
    from rikishi.vocal_balance import balance_vocal

    t = np.arange(2 * SR) / SR
    voice = sum(.13 * np.sin(2*np.pi*310*k*t) / k for k in range(1, 27))
    noise = np.random.default_rng(19).normal(size=len(t))
    band = signal.butter(4, [4500, 7600], "bandpass", fs=SR, output="sos")
    haze = .015 * signal.sosfiltfilt(band, noise)
    dry = np.repeat((voice+haze)[:, None], 2, axis=1)
    room = dry * .005
    moderate, _ = balance_vocal(dry, room, SR, -6, static_depth_db=6)
    strong, _ = balance_vocal(dry, room, SR, -6, static_depth_db=14)
    middle = slice(SR//2, 3*SR//2)
    tone = signal.sosfiltfilt(band, voice)[middle]
    def measure(x):
        sample = signal.sosfiltfilt(band, x[:, 0])[middle]
        gain = np.dot(sample, tone) / np.dot(tone, tone)
        return gain, np.linalg.norm(sample - gain * tone)
    gain_old, haze_old = measure(moderate)
    gain_new, haze_new = measure(strong)
    assert gain_new > .65 * gain_old
    assert haze_new < .86 * haze_old
    assert gain_new / gain_old > haze_new / haze_old


def test_deess_reduces_unvoiced_sibilants_without_dimming_vowels():
    from rikishi.deess import deess_vocal

    t = np.arange(2 * SR) / SR
    band = signal.butter(4, [5500, 9500], "bandpass", fs=SR, output="sos")
    noise = signal.sosfiltfilt(band, np.random.default_rng(24).normal(size=len(t)))
    vowel = (t > .2) & (t < .9)
    ess = (t > 1.05) & (t < 1.3)
    lead = vowel * (.12 * np.sin(2*np.pi*240*t) + .015 * np.sin(2*np.pi*5760*t))
    x = lead + .11 * ess * noise
    stereo = np.column_stack((x, .7*x))
    y, report = deess_vocal(stereo, SR, 9)
    assert y.shape == stereo.shape and report["max_cut_db"] > 7
    assert np.linalg.norm(y[ess]) < .45 * np.linalg.norm(stereo[ess])
    assert np.linalg.norm(y[vowel]-stereo[vowel]) < .02 * np.linalg.norm(stereo[vowel])
    assert np.max(np.abs(y[:, 1]-.7*y[:, 0])) < 1e-6


def test_genre_presets():
    from rikishi.genres import GENRES, STUDIO_TARGET, preset
    from rikishi.master import STUDIO_TARGET as from_master
    assert from_master is STUDIO_TARGET and preset(None)["name"] == "pop"
    assert preset("pop")["target"] == STUDIO_TARGET and preset("pop")["lufs"] == -11.5
    for g in GENRES.values():
        assert set(g["target"]) == set(STUDIO_TARGET)
    edm, acoustic = preset("EDM"), preset("acoustic")
    # EDM keeps more low end than pop, acoustic less; EDM is mastered louder
    assert edm["target"]["40-60"] > STUDIO_TARGET["40-60"] > acoustic["target"]["40-60"]
    assert edm["lufs"] > -11.5 > acoustic["lufs"]
    with pytest.raises(SystemExit):
        preset("polka")


def test_match_eq_reaches_low_band_targets():
    # A fixed smoothing width in Hz once smeared the bass bands together: +3 dB asked at 60-120 Hz
    # came out +0.8, and between cuts on either side it came out negative.
    from rikishi.dsp import match_eq, octave_profile
    x = pink(20 * SR) * 0.05
    p = octave_profile(x, SR)
    for want, tol in (({"40-60": 4, "60-120": 3, "120-250": 1}, 0.5), ({"60-120": 3}, 0.8),
                      ({"2-4k": 2, "4-8k": 4, "8-12k": 4, "12-16k": 4}, 0.5)):
        y, _ = match_eq(x, SR, {k: p[k] + want.get(k, 0) for k in p})
        q = octave_profile(y, SR)
        for k in p:
            assert q[k] - p[k] == pytest.approx(want.get(k, 0), abs=tol), (want, k)
    y, _ = match_eq(x, SR, {k: p[k] + {"40-60": -3, "60-120": 3, "120-250": -3}.get(k, 0) for k in p})
    assert octave_profile(y, SR)["60-120"] - p["60-120"] > 1.5
