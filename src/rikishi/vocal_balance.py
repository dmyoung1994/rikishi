"""Preserve distinct replies that the de-reverb model put in the vocal remainder."""
from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter1d, median_filter


def _response_mask(direct, remainder, frequencies, frame_seconds):
    """Find sustained remainder peaks without a matching recent direct tone."""
    floor = 1e-15
    steady = median_filter(remainder, size=(1, 7))
    background = median_filter(steady, size=(15, 1))
    contrast_db = 10 * np.log10((steady + floor) / (background + floor))
    peaks = steady == maximum_filter1d(steady, 5, axis=0)
    tonal = peaks * np.clip((contrast_db - 8) / 12, 0, 1)

    # Look back for the same pitch energy. Delayed or slightly detuned copies
    # of a lead note should still follow the ordinary room setting.
    past_frames = max(1, round(.38 / frame_seconds))
    recent = maximum_filter1d(direct, 7, axis=0)
    recent = maximum_filter1d(recent, past_frames * 2 + 1, axis=1, origin=past_frames)
    independent = np.clip((10 * np.log10((steady + floor) / (.12 * recent + floor)) - 3) / 12, 0, 1)
    mask = maximum_filter1d(tonal * independent, 7, axis=0)
    mask = gaussian_filter(mask, sigma=(.75, 2))
    hz = frequencies[:, None]
    band = np.clip((hz - 120) / 180, 0, 1) * np.clip((6300 - hz) / 1800, 0, 1)
    return mask * band


def _ensemble_phrases(direct, remainder, band, reference):
    """Find audible replies that move into the remainder as the dry lead drops."""
    smooth = lambda p: gaussian_filter1d(p, 10)
    def mid_side_level(z):
        center = (z[band, 0] + z[band, 1]) * .5
        side = (z[band, 0] - z[band, 1]) * .5
        return tuple(smooth(2 * (np.abs(x)**2).sum(axis=0)) for x in (center, side))

    direct_mid, _ = mid_side_level(direct)
    room_mid, room_side = mid_side_level(remainder)
    floor = 1e-15
    ratio_db = lambda a, b: 10 * np.log10((a + floor) / (b + floor))
    dominance = np.clip((ratio_db(room_mid, direct_mid)-1) / 8, 0, 1)
    actionable = np.clip((ratio_db(room_mid, reference)+16) / 9, 0, 1)
    width = ratio_db(room_side, room_mid)
    # Require energy on both sides and in the center. A centered echo or a
    # side-only diffuse tail should continue to use the ordinary room gain.
    stereo = np.clip((width+17)/9, 0, 1) * np.clip((7-width)/6, 0, 1)
    phrase = median_filter(dominance * actionable * stereo, size=17)
    return gaussian_filter1d(phrase, 8), room_mid, direct_mid


def _overlap_harmony(direct, remainder, frequencies, band, reference, room_gain):
    """Recover sustained stereo tones under an active centered lead."""
    center = (direct[:, 0] + direct[:, 1]) * .5
    side = (remainder[:, 0] - remainder[:, 1]) * .5
    power = np.abs(side)**2
    sustained = median_filter(power, size=(1, 7))
    background = median_filter(sustained, size=(15, 1))
    contrast = 10 * np.log10((sustained + 1e-15) / (background + 1e-15))
    peaks = sustained == maximum_filter1d(sustained, 5, axis=0)
    harmonic = gaussian_filter(maximum_filter1d(peaks * np.clip((contrast-4)/12, 0, 1),
                                                9, axis=0), sigma=(.8, 2))
    direct_level = gaussian_filter1d(2 * (np.abs(center[band])**2).sum(axis=0), 11)
    side_level = gaussian_filter1d(2 * sustained[band].sum(axis=0), 11)
    direct_db = 10 * np.log10((direct_level + 1e-15) / reference)
    side_db = 10 * np.log10((side_level + 1e-15) / reference)
    overlap = np.clip((direct_db+13)/9, 0, 1) * np.clip((side_db+16)/10, 0, 1)
    hz = frequencies[:, None]
    usable = np.clip((hz-150)/180, 0, 1) * np.clip((5200-hz)/1500, 0, 1)
    return side, harmonic * usable * overlap * max(1.25-room_gain, 0)


def _hiss_mask(direct_power, hz, depth_db=6.0):
    """Lower diffuse vocal treble between stable tones, easing off at syllable attacks."""
    steady = median_filter(direct_power, size=(1, 7))
    floor = median_filter(steady, size=(15, 1))
    contrast = 10 * np.log10((steady + 1e-15) / (floor + 1e-15))
    peaks = steady == maximum_filter1d(steady, 5, axis=0)
    tonal = gaussian_filter(maximum_filter1d(peaks * np.clip((contrast-3)/10, 0, 1),
                                             9, axis=0), sigma=(.75, 2))
    body = direct_power[(hz[:, 0] > 500) & (hz[:, 0] < 3000)].sum(axis=0)
    rise = 10 * np.log10((body + 1e-15) / (median_filter(body, size=21) + 1e-15))
    attacks = gaussian_filter1d(maximum_filter1d(np.clip((rise-1.5)/6, 0, 1), 9), 2)
    # A stronger pass extends into the lower fizz band while retaining the
    # same local protections. The moderate default keeps the existing curve.
    low = np.interp(depth_db, [6, 14], [3200, 2200])
    treble = np.clip((hz-low)/1750, 0, 1) * np.clip((14500-hz)/2300, 0, 1)
    return gaussian_filter(depth_db * treble * (1-tonal)**2 * (1-.9*attacks), sigma=(.75, 1.5))


def balance_vocal(dry: np.ndarray, room: np.ndarray, sr: int, room_db: float,
                  max_lift_db: float = 3.0, static_depth_db: float = 6.0) -> tuple[np.ndarray, dict]:
    """Mix the dry vocal and room, restoring distinct replies and stereo harmonies.

    The dry stem supplies a level reference. A reply that sits well below the
    typical active dry vocal can receive up to max_lift_db above its source
    level. The room setting still applies to the rest of the remainder.
    """
    room_gain = 10 ** (room_db / 20)
    output = dry + room * room_gain
    empty = {"response_seconds": 0.0, "ensemble_seconds": 0.0, "overlap_seconds": 0.0,
             "peak_lift_db": 0.0}
    if dry.ndim != 2 or dry.shape[1] != 2 or len(dry) < sr // 8 or not np.any(dry) or not np.any(room):
        return output, empty
    nfft = max(256, min(2 ** round(np.log2(sr * .085)), 2 ** int(np.log2(len(dry)))))
    hop = nfft // 16
    kw = dict(fs=sr, nperseg=nfft, noverlap=nfft-hop, axis=0)
    frame_seconds = hop / sr
    frame_length = max(1, round(sr * .05))
    # Use the whole track for a stable reference across chunk boundaries.
    bandpass = signal.butter(2, [220, min(4600, .45 * sr)], "bandpass", fs=sr, output="sos")
    guide = signal.sosfilt(bandpass, dry, axis=0)
    block_count = len(dry) // frame_length
    levels = np.mean(guide[:block_count * frame_length].reshape(block_count, -1)**2, axis=1)
    active_levels = levels[levels > max(1e-12, levels.max() * 10 ** (-30 / 10))]
    if not len(active_levels):
        return output, empty
    reference = np.percentile(active_levels, 75)

    response_frames = 0
    ensemble_frames = 0
    overlap_frames = 0
    peak_lift_db = 0.0
    # Process bounded chunks with context for the FFT and causal echo check.
    context = ((sr + hop - 1) // hop) * hop
    chunk = ((16 * sr + hop - 1) // hop) * hop
    power = lambda z: np.mean(np.abs(z)**2, axis=1)
    for left in range(0, len(dry), chunk):
        right = min(left + chunk, len(dry))
        start, stop = max(0, left-context), min(len(dry), right+context)
        frequencies, times, direct = signal.stft(dry[start:stop], **kw)
        _, _, remainder = signal.stft(room[start:stop], **kw)
        direct_power, room_power = power(direct), power(remainder)
        mask = _response_mask(direct_power, room_power, frequencies, frame_seconds)
        band = (frequencies >= 220) & (frequencies <= 4600)
        direct_level = gaussian_filter1d(2 * direct_power[band].sum(axis=0), 12)
        reply_level = gaussian_filter1d(2 * (room_power * mask**2)[band].sum(axis=0), 12)
        # Require an audible candidate relative to the dry vocal before any
        # correction, and give extra lift only when the reply is exposed.
        audibility = np.clip((10 * np.log10((reply_level + 1e-15) / reference) + 35) / 14, 0, 1)
        exposed = np.clip(2 * reply_level / (direct_level + reply_level + 1e-15), 0, 1)
        confidence = gaussian_filter1d(audibility, 5)
        deficit_db = 10 * np.log10(reference / (reply_level + direct_level + 1e-15))
        lift_db = max_lift_db * np.clip((deficit_db-4) / 12, 0, 1) * exposed
        gain = mask * confidence * np.maximum(10 ** (lift_db / 20) - room_gain, 0)
        phrase, room_mid, direct_mid = _ensemble_phrases(direct, remainder, band, reference)
        phrase_deficit = 10 * np.log10(reference / (room_mid + direct_mid + 1e-15))
        phrase_lift = np.clip(phrase_deficit-1, 0, max_lift_db)
        hz = frequencies[:, None]
        usable_band = np.clip((hz-130)/180, 0, 1) * np.clip((6200-hz)/1800, 0, 1)
        phrase_gain = phrase * np.maximum(10 ** (phrase_lift / 20) - room_gain, 0)
        gain = np.maximum(gain, usable_band * phrase_gain)
        sides, side_gain = _overlap_harmony(direct, remainder, frequencies, band, reference, room_gain)
        # Avoid restoring the same side signal twice when a reply is exposed.
        side_delta = sides * np.maximum(side_gain-gain, 0)
        spectral_correction = remainder * gain[:, None, :]
        spectral_correction[:, 0] += side_delta
        spectral_correction[:, 1] -= side_delta
        hiss = _hiss_mask(direct_power, hz, static_depth_db)
        spectral_correction -= direct * (1 - 10 ** (-hiss[:, None, :] / 20))
        _, correction = signal.istft(spectral_correction, fs=sr, nperseg=nfft,
                                     noverlap=nfft-hop, freq_axis=0, time_axis=2)
        output[left:right] += correction[:, left-start:right-start].T
        inside = (times * sr + start >= left) & (times * sr + start < right)
        ensemble = (phrase > .35) & inside
        ensemble_frames += int(ensemble.sum())
        overlap_frames += int(((side_gain.max(axis=0) > .12) & inside).sum())
        active = (confidence > .35) & inside
        response_frames += int(active.sum())
        if active.any():
            peak_lift_db = max(peak_lift_db, float(lift_db[active].max()))
        if ensemble.any():
            peak_lift_db = max(peak_lift_db, float(phrase_lift[ensemble].max()))
    return output, {"response_seconds": round(response_frames * frame_seconds, 2),
                    "ensemble_seconds": round(ensemble_frames * frame_seconds, 2),
                    "overlap_seconds": round(overlap_frames * frame_seconds, 2),
                    "peak_lift_db": round(peak_lift_db, 2)}
