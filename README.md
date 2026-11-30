# rikishi

**Repair, remix and master AI-generated songs.** rikishi splits a track into stems, removes the
"grain" that music generators and lossy exports leave behind, gives the vocal a dry, controlled,
studio-style sound, and delivers loudness-correct masters for streaming and distributors. It also
builds a loudness-matched A/B player so you can hear the difference for yourself.

*Rikishi* (力士) is Japanese for a sumo wrestler: it wrestles your mix into shape.

```
rikishi run my-song.m4a
```

The output folder contains:
- a 24-bit master
- a dithered 16-bit / 44.1 kHz WAV and a FLAC for distributors
- `report.json` with before/after measurements
- `ab-player/`, an in-browser player that switches between the original and the master without losing your place

## What it fixes

Songs from AI music generators (and their compressed downloads) tend to share the same problems:

| Problem | What you hear | What rikishi does |
|---|---|---|
| **Birdies:** short tonal fragments that pop out of the noise floor | Metallic, crunchy, "grainy" highs | Detects every short-lived prominent spectral peak and pulls it down to its local level (de-bird) |
| **Frame-to-frame sparkle** | Fizzy, flickering top end | Time-median de-crunch with onset protection and tonal compensation |
| **Washy baked-in reverb on the vocal** (often only ~2 LU below the dry voice) | Smeared, distant, obviously-AI vocal | De-reverb model, then a controlled amount of the original room plus a new plate and slapback |
| **Harsh presence and sibilance peaks** | Pokey 2.5–5 kHz, spitty "s" sounds | Dynamic EQ that only acts on the peaks (thresholds set from the track's own level distribution) |
| **Dark, bass-heavy balance** | Muddy, dull on small speakers | Per-stem EQ, bass harmonics, and a gentle match EQ toward a modern studio tonal balance |
| **No real mastering** | Inconsistent loudness, inter-sample overs | Glue compression, 4×-oversampled true-peak limiting, TPDF dither, verified LUFS / dBTP |

### Example (one AI-generated song, Opus 129 kbps source)

| | Original | rikishi |
|---|---|---|
| Integrated loudness | −15.0 LUFS | −11.5 LUFS |
| True peak | +0.08 dBTP (overs) | −1.00 dBTP |
| Birdies per s per kHz, 3–12 kHz (natural noise ≈ 21.6) | 28.0 | **20.8** |
| Tonal balance, 60–120 Hz / 8–12 kHz vs 500–1000 Hz | +11.2 / −21.2 dB | +8.7 / −18.1 dB |
| Runtime on an RTX 4090 | | ~4 min |

The birdie metric uses a detector close to the one the de-birder uses, so read it as "the excess
over natural noise is gone", not as an independent quality score. **Listen to the A/B player before
you trust any number here.**

## Install

You need Python 3.10+ and [ffmpeg](https://ffmpeg.org/) on your PATH (for decoding m4a/mp3/opus).

```bash
# 1. GPU users: install PyTorch with CUDA first, with torch and torchvision from the same index.
#    A torchvision that doesn't match torch makes audio-separator fail with "torchvision::nms does not exist".
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# 2. rikishi with stem separation
pip install "rikishi[separate] @ git+https://github.com/dmyoung1994/rikishi"
```

Only need the fast full-mix mode or the A/B player? Skip PyTorch and install
`pip install "rikishi @ git+https://github.com/dmyoung1994/rikishi"`.

Separation models (a few hundred MB) download on first use to `~/.cache/rikishi/models`.

## Usage

```bash
rikishi run song.m4a                    # full pipeline: stems -> repair -> studio remix -> master
rikishi run song.m4a --dry-vocal        # remove the original vocal reverb entirely
rikishi run song.m4a --lufs -14         # quieter master (default -11.5 LUFS, -1 dBTP)
rikishi master song.m4a                 # no separation: de-bird + de-crunch + master (CPU, ~1 min)
rikishi compare before.wav after.wav --serve   # A/B any two files
rikishi serve song-rikishi/ab-player   # reopen a player
rikishi measure a.wav b.flac            # loudness, true peak, tonal balance, grain
```

| Option (`run`) | Default | Meaning |
|---|---|---|
| `--lufs`, `--ceiling` | −11.5, −1.0 | Master loudness and true-peak ceiling |
| `--room-db` | −6 | How much of the vocal's original reverb to keep |
| `--dry-vocal` | off | Keep none of it (cleanest, but exposes more grain) |
| `--vocal-db`, `--bass-db` | +1, −1.5 | Stem level changes vs the original balance |
| `--no-debird` | off | Skip the birdie remover |
| `--apollo-repo`, `--apollo-weights` | — | Optional Apollo restoration on the vocal (see below) |

### Python

```python
from rikishi.audio import load, save
from rikishi.debird import debird
from rikishi.metrics import birdies

x, sr = load("song.wav")
y, stats = debird(x, sr)          # use it on any stem or mix
print(birdies(x, sr), "->", birdies(y, sr))
save("song-debirded.wav", y, sr)
```

## How it works

```
decode ─► separate (44.1 kHz models, soxr resampling, stems always sum back to the input)
            vocals  BS-Roformer (Viperx 1297)
            drums / bass / guitar / music  BS-Roformer SW
            vocal dry / room  Mel-Roformer de-reverb
       ─► per-stem repair + remix
            vocal   de-bird, de-crunch, presence & sibilance dynamic EQ, EQ, 2-stage compression,
                    tape-style saturation, harmonic exciter, plate + slap, original room at -6 dB
            drums   de-bird, de-crunch, transient shaping, parallel compression
            bass    compression, harmonic saturation, mono
            guitar / music  de-bird, de-crunch, ducked 1.5-5 kHz under the vocal, wider music
       ─► master    match EQ (halfway to a modern studio curve), mono bass < 110 Hz,
                    glue compression, true-peak limiter (4x oversampled)
       ─► export    24-bit, 16-bit/44.1 kHz TPDF-dithered WAV + FLAC, report.json, A/B player
```

### The A/B player

`ab-player/` is a static page plus two FLACs matched to −16 LUFS. Both versions play from
the same clock, and switching crossfades in 15 ms, so you stay at the same point in the song.
"As on Spotify" plays them at the levels Spotify's normalisation would give: −14 LUFS, but
never raising a track past −1 dBTP. It also has a blind mode. Browsers won't load audio from
`file://` pages, so open it with `rikishi serve`.

### Optional: Apollo

[Apollo](https://github.com/JusperLee/Apollo) is a neural restorer for lossy audio. Its code is
licensed **CC BY-SA 4.0**, so it isn't bundled. To use it:
1. Clone the Apollo repo and download its checkpoint.
2. Run `pip install "rikishi[apollo]"`.
3. Pass both paths with `--apollo-repo` and `--apollo-weights`.

The checkpoint is loaded with `torch.load(weights_only=True)` and an explicit allow-list, so the
pickle can't run code. rikishi EQ-matches Apollo's output back to the original tonal balance,
because Apollo darkens the top octave.

## Limitations

- **No ears in the loop.** Every default was tuned from measurements and spectrograms. Listen,
  and change `--room-db`, `--vocal-db` and the other options to taste.
- **Some grain isn't fixable with DSP.** In AI vocals, the harmonics above about 2.5 kHz are often
  mostly noise, and no filter can rebuild what was never generated.
- **Neural re-vocoding didn't help.** We tried BigVGAN-v2: its 128-band mel spectrogram can't
  represent upper vocal harmonics, and it scrambled the stereo image.
- **Separation isn't perfect.** Bleed between stems is processed with whichever stem it lands in.
- **Start from the best source you can get.** A lossless export beats a compressed download.

## Licenses

rikishi is MIT-licensed. Separation runs through
[python-audio-separator](https://github.com/karaokenerds/python-audio-separator) (MIT). The model
weights it downloads are third-party works with their own licenses; check them before commercial
use. rikishi isn't affiliated with any AI music service. Only process audio you have the rights to.

## Development

```bash
pip install -e ".[dev]"
pytest
```

The tests use synthetic signals only: injected birdies, limiter ceilings, loudness targets,
export validity and the player build. No audio or models are needed.
