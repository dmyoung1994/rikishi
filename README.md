# rikishi

**Repair, remix and master AI-generated songs.** rikishi splits a track into stems, removes the
"grain" that music generators and lossy exports leave behind, restores and dries up the vocal,
and delivers loudness-correct masters for streaming and distributors. It also writes comparison
spectrograms and a loudness-matched A/B player, so both agents and people can check the result.

*Rikishi* (力士) is Japanese for a sumo wrestler: it wrestles your mix into shape.

```
rikishi run my-song.m4a
```

This README is written so an AI agent can install, run and check rikishi without help. People are
welcome too: skip to [What it fixes](#what-it-fixes).

---

## For AI agents

### 1. Install

Requirements: Python 3.10+, `pip`, and `ffmpeg` on PATH (only needed for m4a/mp3/opus/aac input).
A CUDA GPU is strongly recommended for `rikishi run` (about 4 minutes per song on an RTX 4090; CPU
works but takes tens of minutes).

```bash
# GPU (NVIDIA): torch and torchvision MUST come from the same index, or stem separation fails
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
# CPU only / Apple Silicon:  pip install torch torchvision torchaudio

pip install "rikishi[separate] @ git+https://github.com/dmyoung1994/rikishi"
rikishi doctor
```

`rikishi doctor` prints JSON and exits 0 when the core works. For every failed check it gives a
`fix` string with the exact command to run. Follow it, then run `doctor` again. `can` says which
commands will work:

```json
{"ok": true,
 "can": {"measure / spectrogram / compare / serve": true, "master (fast, no separation)": true,
         "run (full pipeline)": true, "read compressed input (m4a/mp3/opus)": true},
 "checks": [{"name": "torch", "ok": true, "detail": {"version": "2.11.0+cu128", "cuda": true, ...}}, ...]}
```

Without PyTorch, install `pip install "rikishi @ git+https://github.com/dmyoung1994/rikishi"`
and use `rikishi master` (repairs the full mix without separating stems; CPU, about 1 minute).

Known install failures:

| Error text | Fix |
|---|---|
| `operator torchvision::nms does not exist` | torch and torchvision don't match. Reinstall both in one command from the same index (step 1). |
| `Can't read '...' directly and ffmpeg isn't on PATH` | Install ffmpeg (`winget install ffmpeg`, `brew install ffmpeg`, `apt install ffmpeg`), or convert the input to WAV/FLAC first. |
| `Apollo weights failed the SHA-256 check` | The download was corrupted or altered (the bad file is kept as `.bad` for inspection). Run again to re-download; if it keeps failing, something on the network is changing the file. |
| `torch.cuda.OutOfMemoryError` | Close other GPU jobs, or run `rikishi master` instead. |

### 2. Run

Choose the command:

| Situation | Command |
|---|---|
| Normal case: GPU available, best quality | `rikishi run song.m4a` |
| No GPU / no PyTorch / quick fix | `rikishi master song.m4a` |
| Compare any two files | `rikishi compare a.wav b.wav -o ab-player` and `rikishi spectrogram a.wav b.wav -o spec` |
| Numbers only | `rikishi measure file1 file2 ...` (JSON to stdout) |

Pass the song's genre with `--genre` (works with `run` and `master`). What a finished master sounds
like differs by genre, most of all in the low end, and the master EQ pulls the song halfway toward
the genre's tonal target:

| `--genre` | Target and settings | Use for |
|---|---|---|
| `pop` (default) | Modern studio balance, −11.5 LUFS | Pop, and anything that fits no other preset |
| `edm` | +3–4 dB sub and bass, brighter top, lighter bass compression, harder kicks, −10 LUFS | EDM, house, dance, electropop |
| `hiphop` | +3–4.5 dB sub and bass, a little more vocal presence, −10 LUFS | Hip-hop, trap, R&B with 808s |
| `rock` | Less sub, more 2–8 kHz bite, −10.5 LUFS | Rock, punk, metal, indie |
| `acoustic` | Light low end, gentle drums, −14 LUFS | Folk, singer-songwriter, ballads, jazz |

`--lufs` and `--bass-db` override the preset. If you can't tell the genre, use `pop`. `report.json`
records `genre` and `tonal_target`, and `tonal_balance.png` draws the genre's target.

For unattended runs, always pass an explicit `-o OUTDIR`. Never run `rikishi serve` or
`compare --serve` in a non-interactive shell: both block until killed.

`rikishi run song.m4a -o OUTDIR` writes:

```
OUTDIR/
  <name> - rikishi master 24bit 48k.wav     # the master (sample rate follows the input, 48k for lossy input)
  <name> - rikishi master 16bit 44k1.wav    # TPDF-dithered, for distributors (DistroKid etc.)
  <name> - rikishi master 16bit 44k1.flac   # bit-identical to the 16-bit WAV
  report.json                               # before/after measurements (see step 3)
  spectrograms/                             # PNGs for checking the result by eye (see step 4)
  ab-player/                                # A/B player for the human (see step 5)
  stems/                                    # separated and processed stems (cached, see below)
```

Exit code 0 means success; anything else is a failure, and the last line of stderr says why.
The first run downloads about 1 GB of models to `~/.cache/rikishi/models` (`--models DIR` to change).

### 3. Verify with numbers

Read `OUTDIR/report.json`. `before` and `after` have the same keys:

| Key | Pass when (`after`) |
|---|---|
| `lufs_i` | within ±0.3 of `--lufs` (default: the genre's, −11.5 for pop) |
| `true_peak_dbtp` | ≤ `--ceiling` (default −1.0) |
| `birdies_per_s_per_khz` | at or below `birdies_noise_baseline` (21.6), and well below `before` |
| `crest_db` | ≥ 8. Lower means over-limited: rerun with a quieter `--lufs`, such as −13 |
| `tonal_balance_db_re_500_1k` | moved from `before` toward the reference in step 4's `tonal_balance.png` |
| `stereo_corr` | between 0.3 and 0.95 (lower risks mono problems, higher sounds narrow) |

Treat the birdie number as "is the excess over natural noise gone", not as a quality score. The
detector is close to the one the de-birder uses.

### 4. Listen with spectrograms

You can't hear the audio, but you can see it. `run` and `master` write five PNGs to
`OUTDIR/spectrograms/`. You can also make them for any files that line up in time:

```bash
rikishi spectrogram original.m4a master.wav -o spec --labels original master       # auto zoom
rikishi spectrogram original.m4a master.wav -o spec --at 42.0 --zoom 2              # zoom at 42 s
```

Open each PNG with your image-reading tool and look. [What it looks like](#what-it-looks-like)
has worked examples with explanations. All files are matched to −16 LUFS first and
share one color scale, so differences in the picture are real differences in the sound, not
level changes. `spectrograms.json` records the zoom position.

| Image | What it shows | Good | Bad |
|---|---|---|---|
| `grain.png` | 2–12 kHz, 1.5 s, fine time resolution. **This is where you see grain.** | Long smooth horizontal lines (voice and instrument harmonics) on a soft, even noise texture | A "static" of short bright horizontal dashes (10–80 ms) scattered between and above the harmonics. Those are birdies, the crunchy sound. They should be clearly fewer in the master. |
| `grain_diff.png` | master minus original over the same zoom, with steady EQ subtracted (EQ appears in `tonal_balance.png`), so only short-lived changes show. Red means removed, blue means added. | Short red dashes (removed birdies) on a mostly neutral background | Red tracing the long harmonic lines means the tone itself got removed. Blue speckle or haze between notes means added noise or exciter hash. |
| `overview.png` | Whole song, 30 Hz–24 kHz, log frequency | Clear section changes (verse/chorus), clean transients (vertical lines), similar overall shape | A hard horizontal ceiling near 16 kHz is codec bandwidth: normal, not fixable. Vertical smearing after words means reverb wash. A uniformly "full" image means over-compression. |
| `tonal_balance.png` | Long-term spectrum of each file and the dashed target of the `--genre` | The master's curve sits between the original and the reference, and is smooth | Big bumps or dips of more than 3 dB that the original didn't have; lows far above the reference (boomy); top end far below it (dull) |
| `dynamics.png` | Momentary loudness (solid) and 100 ms peaks (dotted) | A 6–12 dB gap between peaks and loudness, and louder choruses than verses | The gap shrinks below about 5 dB, peaks sit flat at the ceiling, or regular dips follow the kick drum (pumping) |

To check the vocal specifically, find a passage where the voice is exposed: look for strong
harmonic lines with little else around them in `overview.png`. Re-run the spectrogram with
`--at <that second>`. The auto zoom picks the passage with the most 3–12 kHz energy, which is
usually a busy chorus.

Then adjust and run again into the **same** `-o` folder: it reuses the separated stems there, so a
re-run takes about a minute instead of four. A new folder separates from scratch.

| You see | Change |
|---|---|
| Vocal smeared, reverb tails after words | `--room-db -10`, or `--dry-vocal` |
| Vocal very dry, with more dashes on the voice than before | `--room-db -3` |
| Vocal buried under the music | `--vocal-db 2` |
| Lows far above the reference, boomy | `--bass-db -3` |
| Low end far under the reference, the bass has lost its weight (EDM, hip-hop) | the right `--genre` (`edm`, `hiphop`), or `--bass-db 2` |
| Gap in `dynamics.png` under 5 dB, or `crest_db` < 8 | `--lufs -13` (or −14, Spotify's playback level) |
| Highs duller than the original in `grain_diff.png` | try `--no-apollo` and compare both runs |
| Voice fuzzy or hazy (common with cheaper AI models): in `grain.png` on an exposed vocal, the gaps between the voice's harmonic lines are filled with speckle | `--clean-voice` (10 dB; try `--clean-voice 6` if held notes turn synthetic). `report.json` → `remix.voice_cleanup` gives `clarity_db_before` / `_after`: harmonics above the haze between them, per band, higher is cleaner |

`--clean-voice` tracks one pitch and protects other prominent sustained tones, but it cannot
reliably distinguish every harmony from haze. Compare harmony passages by ear; reduce the depth
or omit the option if backing voices lose detail. Its clarity score measures the tracked pitch,
so a higher score does not establish that harmonies were preserved. For a less processed
alternative to the full stem remix, try `rikishi master song.m4a --no-debird` and compare it
at matched loudness; the original mix may already contain audible artifacts.
| A specific stem sounds wrong | look at `OUTDIR/stems/processed/*.wav` with `rikishi spectrogram` |

Make one change at a time. Before each re-run, copy the current 24-bit master aside (for example
to `OUTDIR/try1.wav`) so you can compare tries with `rikishi spectrogram OUTDIR/try1.wav "OUTDIR/<name> - rikishi master 24bit 48k.wav"`.

### 5. Hand back to the human

Spectrograms and numbers can't judge taste. Finish by giving the human:
1. The paths of the three master files and the headline numbers from `report.json` (LUFS,
   true peak, birdies before → after).
2. One sentence on what you saw in the spectrograms, and any setting you changed and why.
3. The command to listen for themselves: `rikishi serve "OUTDIR/ab-player"`. It opens a browser
   player that switches between original and master at matched loudness, without losing your place.

Don't claim it "sounds better" on the strength of the numbers. Say what the measurements and
images show, and ask the human to listen.

---

## What it fixes

Songs from AI music generators (and their compressed downloads) tend to share the same problems:

| Problem | What you hear | What rikishi does |
|---|---|---|
| **Birdies:** short tonal fragments that pop out of the noise floor | Metallic, crunchy, "grainy" highs | Finds every short-lived prominent spectral peak and pulls it down to the level around it (de-bird) |
| **Lossy-codec smear on the vocal** | Swirly, papery voice | Apollo neural restoration, then an EQ match back to the original tone |
| **Frame-to-frame sparkle** | Fizzy, flickering top end | Time-median de-crunch with onset protection and tonal compensation |
| **Hazy voice from cheaper models** (fuzz between the harmonics, part of the voice itself, so denoisers miss it) | Fuzzy, low-fi singing | `--clean-voice`: follows the sung pitch with CREPE and turns down the haze between the harmonics above 2.5 kHz, only while a note is held |
| **Washy baked-in reverb on the vocal** (often only ~2 LU below the dry voice) | Smeared, distant, obviously-AI vocal | De-reverb model, then a controlled amount of the original room plus a new plate and slapback |
| **Harsh presence and sibilance peaks** | Pokey 2.5–5 kHz, spitty "s" sounds | Dynamic EQ that acts only on the peaks (thresholds set from the track's own level distribution) |
| **Dark, bass-heavy balance** | Muddy, dull on small speakers | Per-stem EQ, bass harmonics, and a gentle match EQ toward a modern studio tonal balance |
| **No real mastering** | Inconsistent loudness, inter-sample overs | Glue compression, 4×-oversampled true-peak limiting, TPDF dither, verified LUFS / dBTP |

### Example (one AI-generated song, Opus 129 kbps source)

| | Original | rikishi |
|---|---|---|
| Integrated loudness | −15.0 LUFS | −11.5 LUFS |
| True peak | +0.08 dBTP (overs) | −1.00 dBTP |
| Birdies per s per kHz, 3–12 kHz (natural noise ≈ 21.6) | 28.0 | **20.0** (20.8 without Apollo) |
| Tonal balance, 60–120 Hz / 8–12 kHz vs 500–1000 Hz | +11.2 / −21.2 dB | +8.7 / −18.1 dB |
| Runtime on an RTX 4090 | | ~4 min |

**Listen to the A/B player before you trust any number here.**

### What it looks like

These are `rikishi spectrogram` images from the same song: the original Opus download against the
rikishi master. Both are matched to −16 LUFS and drawn on one color scale, so what you see is a
change in sound, not in volume.

#### Grain on an exposed vocal

![Original vs rikishi, 2-12 kHz around an exposed vocal line](docs/images/grain-vocal.png)

2–12 kHz over 1.5 s where the voice is most exposed (2:40). Bright means loud. Compare the dark
gaps between syllables, around 160.8–160.95 s, 161.0–161.3 s and 161.6–162.0 s. In the original
they're filled with a fizzy speckle that hangs around the voice. In the master they're darker and
cleaner, while the syllables themselves keep their brightness. That fizz is a large part of what
makes AI vocals sound "crunchy".

#### Birdies removed in a busy chorus

![rikishi minus original in a busy chorus, steady EQ removed](docs/images/grain-diff-chorus-v2.png)

The master minus the original over a dense chorus (3:08), with the steady EQ change subtracted so
only short-lived changes are left. Red means removed, blue means added. Each short red dash is a
birdie, a 10–80 ms tonal fragment that sticks out of the noise and sounds metallic. The de-birder
pulled dozens of them down by 3–10 dB in these 1.5 seconds alone. Everything else stays close to neutral: the long
harmonic lines and the drum hits (the faint vertical stripes) aren't touched.

#### What Apollo adds

![Apollo minus no-Apollo on the exposed vocal](docs/images/apollo-diff-vocal-v2.png)

The same vocal passage, comparing two rikishi runs: with Apollo minus without it. The big red
blocks are the gaps around the voice, where Apollo removes up to about 10 dB more codec hiss. The
"s" at 161.5 s (blue, 6–9 kHz) is kept, not dulled. Across the whole song the two runs measure
almost the same (birdies 20.8 without Apollo, 20.0 with it; loudness, peaks and tone within
0.1 dB), so you'll hear Apollo mostly in quiet, exposed vocal moments.

#### Tonal balance

![Long-term spectrum of original and master vs the studio reference](docs/images/tonal-balance.png)

Average spectrum over the whole song, relative to 500–1000 Hz. The dashed steps are the studio
reference rikishi aims toward. The original (blue) is heavy below 150 Hz and dark above 3 kHz,
typical of AI-generated mixes. The master (orange) moves partway toward the reference: about 2–3
dB less low end and 2–3 dB more top end, with the midrange left alone. It stops halfway on purpose,
so the song keeps its own character.

#### Dynamics

![Momentary loudness and peaks over time, original vs master](docs/images/dynamics.png)

Solid lines are momentary loudness; dotted lines are short-term peaks. The gap between them is how
much punch is left. The master's peaks are held under the −1 dBTP ceiling, so the gap shrinks a
little (crest factor 18.0 → 14.2 dB), but it stays around 10 dB, and the loudness line still
rises and falls with the song's sections. That's loud enough for streaming without sounding
squashed.

## Usage

```bash
rikishi run song.m4a                    # full pipeline: stems -> Apollo -> repair -> studio remix -> master
rikishi run song.m4a --dry-vocal        # remove the original vocal reverb entirely
rikishi run song.m4a --lufs -14         # quieter master (default -11.5 LUFS, -1 dBTP)
rikishi master song.m4a                 # no separation: de-bird + de-crunch + master (CPU, ~1 min)
rikishi spectrogram a.wav b.wav -o spec # comparison spectrograms (PNG)
rikishi compare before.wav after.wav --serve   # A/B any two files in the browser
rikishi serve song-rikishi/ab-player    # reopen a player
rikishi measure a.wav b.flac            # loudness, true peak, tonal balance, grain (JSON)
rikishi doctor                          # check the installation (JSON)
```

| Option (`run`) | Default | Meaning |
|---|---|---|
| `-o`, `--out` | `<input>-rikishi` | Output folder |
| `--lufs`, `--ceiling` | −11.5, −1.0 | Master loudness and true-peak ceiling |
| `--room-db` | −6 | How much of the vocal's original reverb to keep |
| `--dry-vocal` | off | Keep none of it (cleanest, but exposes more grain) |
| `--no-response-balance` | off | Skip automatic protection and gentle leveling of distinct vocal responses in the de-reverb remainder |
| `--vocal-static-db` | unset | Apply a stronger static cut between dry vocal harmonics (6–18 dB) and skip the vocal exciter and air boost |
| `--vocal-ess-db` | unset | Reduce harsh vocal consonants with up to 1–15 dB of targeted treble attenuation |
| `--vocal-db`, `--bass-db` | +1, −1.5 | Stem level changes vs the original balance |
| `--no-apollo` | off | Skip Apollo restoration of the vocal |
| `--apollo-weights` | official | Use a local Apollo checkpoint instead |
| `--no-debird` | off | Skip the birdie remover |
| `--no-player`, `--no-spectrograms` | off | Skip the A/B player / spectrogram images |
| `--models` | `~/.cache/rikishi/models` | Where models are downloaded |

The full remix checks the de-reverb remainder for sustained tones that differ from the recent
dry vocal. It also checks for a sustained stereo phrase in the remainder when the centered
dry lead drops, and can restore sustained stereo detail while the lead is active. The same
pass gently reduces diffuse treble in the dry vocal between prominent tones. These checks
can keep a backing part audible when the de-reverb model puts it
in the same stem as the room. A quiet, exposed reply can receive up to 3 dB above its original
level. The room setting still applies to material without strong evidence of a separate part.
This is a spectral estimate, so parts that share the lead's pitch or live only in the instrumental
stem may need separate vocal stems. Use `--no-response-balance` to compare against the uniform
room setting. `--dry-vocal` bypasses response restoration. Check `remix.vocal_response_balance`
in the report for the duration of detected candidates and the peak estimated lift.

`rikishi master` takes the same `-o`, `--lufs`, `--ceiling`, `--no-debird`, `--no-player` and
`--no-spectrograms` options.

### Python

```python
from rikishi.audio import load, save
from rikishi.debird import debird
from rikishi.metrics import birdies
from rikishi.spectro import render

x, sr = load("song.wav")
y, stats = debird(x, sr)          # use it on any stem or mix
print(birdies(x, sr), "->", birdies(y, sr))
save("song-debirded.wav", y, sr)
render(["song.wav", "song-debirded.wav"], "spec", ["before", "after"])
```

## How it works

```
decode ─► separate (44.1 kHz models, soxr resampling, stems always sum back to the input)
            vocals  BS-Roformer (Viperx 1297)
            drums / bass / guitar / music  BS-Roformer SW
       ─► restore   Apollo on the vocal, EQ-matched back to the original tone, then
            vocal dry / room  Mel-Roformer de-reverb
       ─► per-stem repair + remix
            vocal   de-bird, de-crunch, presence & sibilance dynamic EQ, EQ, 2-stage compression,
                    tape-style saturation, harmonic exciter, plate + slap, original room at -6 dB
            drums   de-bird, de-crunch, transient shaping, parallel compression
            bass    compression, harmonic saturation, mono
            guitar / music  de-bird, de-crunch, ducked 1.5-5 kHz under the vocal, wider music
       ─► master    match EQ (halfway to a modern studio curve), mono bass < 110 Hz,
                    glue compression, true-peak limiter (4x oversampled)
       ─► export    24-bit, 16-bit/44.1 kHz TPDF-dithered WAV + FLAC, report.json,
                    spectrograms, A/B player
```

### The A/B player

`ab-player/` is a static page plus two FLACs matched to −16 LUFS. Both versions play from the
same clock, and switching crossfades in 15 ms, so you stay at the same point in the song.
"As on Spotify" plays them at the levels Spotify's normalisation would give: −14 LUFS, but never
raising a track past −1 dBTP. There's also a blind mode. Browsers won't load audio from
`file://` pages, so open it with `rikishi serve`.

### Apollo

[Apollo](https://github.com/JusperLee/Apollo) (Kai Li et al.) is a neural restorer for lossy
audio. Its network code is bundled in `src/rikishi/apollo/`. The official checkpoint (66.5 MB) is
downloaded on first use from a pinned Hugging Face revision and checked against a pinned SHA-256.
It's loaded with `torch.load(weights_only=True)` and an explicit allow-list, so the file can't
run code. rikishi EQ-matches Apollo's output back to the original tonal balance, because Apollo
darkens the top octave.

## Limitations

- **No ears in the loop.** Every default was tuned from measurements and spectrograms. Someone
  should listen, and change `--room-db`, `--vocal-db` and the other options to taste.
- **Some grain can't be fixed.** In AI vocals, the harmonics above about 2.5 kHz are often mostly
  noise, and no filter can rebuild what was never generated.
- **Neural re-vocoding didn't help.** We tried BigVGAN-v2: its 128-band mel spectrogram can't
  represent the upper vocal harmonics, and it scrambled the stereo image.
- **Separation isn't perfect.** Bleed between stems gets processed with whichever stem it lands in.
- **Start from the best source you can get.** A lossless export beats a compressed download.

## Licenses

rikishi is licensed under the **GNU GPL v3.0 only** (`LICENSE`).

It bundles adapted code from [Apollo](https://github.com/JusperLee/Apollo) by Kai Li et al.,
licensed [CC BY-SA 4.0](src/rikishi/apollo/LICENSE-CC-BY-SA-4.0.txt). Creative Commons lists
GPLv3 as a BY-SA 4.0 compatible license; the changes are described at the top of
`src/rikishi/apollo/model.py`. The Apollo checkpoint downloaded at runtime is also CC BY-SA 4.0.

Separation runs through
[python-audio-separator](https://github.com/karaokenerds/python-audio-separator) (MIT). The
separation weights it downloads are third-party works with their own licenses; check them before
commercial use. rikishi isn't affiliated with any AI music service. Only process audio you have
the rights to.

Version 0.1.0 (published as grainfix) was released under the MIT license.

## Development

```bash
pip install -e ".[dev]"
pytest
```

The tests use synthetic signals only (injected birdies, limiter ceilings, loudness targets,
export validity, the player build, spectrogram rendering), so no audio or models are needed.
