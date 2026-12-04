"""A/B comparison player: loudness-matched, sample-synced switching in the browser."""
from __future__ import annotations

import functools
import http.server
import json
import os
import shutil
import socket
import threading
import webbrowser
from importlib import resources

import numpy as np
import soundfile as sf

from ..audio import fit_length, load, resample, tpdf_dither, true_peak_db
from ..dsp import lufs

MATCH_LUFS = -16.0
SPOTIFY_LUFS = -14.0


def spotify_level(lufs_i: float, tp: float) -> float:
    """Playback loudness under Spotify's default normalisation: -14 LUFS, but positive gain is
    limited so the true peak stays at or below -1 dBTP."""
    gain = SPOTIFY_LUFS - lufs_i
    if gain > 0:
        gain = max(0.0, min(gain, -1.0 - tp))
    return lufs_i + gain


def build(a_path: str, b_path: str, out_dir: str, a_label: str = "Original", b_label: str = "Processed",
          title: str = "A/B comparison", jumps: list[dict] | None = None) -> str:
    """Write a self-contained player folder (index.html, ab.json, two matched FLACs)."""
    os.makedirs(out_dir, exist_ok=True)
    (xa, sra), (xb, srb) = load(a_path), load(b_path)
    sr = max(sra, srb)
    xa, xb = resample(xa, sra, sr), resample(xb, srb, sr)
    n = min(len(xa), len(xb))
    xa, xb = fit_length(xa, n), fit_length(xb, n)
    levels = {}
    for key, x in (("a", xa), ("b", xb)):
        li = lufs(x, sr)
        levels[key] = spotify_level(li, true_peak_db(x, sr))
        y = x * 10 ** ((MATCH_LUFS - li) / 20)
        sf.write(os.path.join(out_dir, f"{key}.flac"), tpdf_dither(y, 24), sr, subtype="PCM_24", format="FLAC")
    # Spotify mode: keep the real level difference, trimmed so the louder one plays at the matched level
    top = max(levels.values())
    diff = levels["b"] - levels["a"]
    note = f"{b_label} {abs(diff):.1f} dB {'louder' if diff > 0 else 'quieter'}" if abs(diff) >= 0.1 else "same level"
    cfg = dict(title=title, spotify_note=note, jumps=jumps or [],
               a=dict(file="a.flac", label=a_label, spotify_db=round(levels["a"] - top, 2)),
               b=dict(file="b.flac", label=b_label, spotify_db=round(levels["b"] - top, 2)))
    with open(os.path.join(out_dir, "ab.json"), "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=1)
    src = resources.files("rikishi.player").joinpath("index.html")
    with resources.as_file(src) as p:
        shutil.copyfile(p, os.path.join(out_dir, "index.html"))
    return out_dir


class _NoCacheHandler(http.server.SimpleHTTPRequestHandler):
    # Every player names its audio a.flac and b.flac, so a browser that cached
    # another song's player would otherwise play that song here.
    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


class _ExclusiveServer(http.server.ThreadingHTTPServer):
    # http.server sets SO_REUSEADDR, which on Windows lets a second server bind
    # a port another one is already listening on; the old one then answers.
    allow_reuse_address = False

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def serve(folder: str, port: int = 8765, open_browser: bool = True) -> None:
    """Serve the player on http://127.0.0.1:<port> (browsers won't load audio from file:// pages).

    If the port is taken (say, by another song's player), the next free one is used."""
    handler = functools.partial(_NoCacheHandler, directory=folder)
    for candidate in range(port, port + 50):
        try:
            httpd = _ExclusiveServer(("127.0.0.1", candidate), handler)
            break
        except OSError:
            continue
    else:
        raise SystemExit(f"No free port between {port} and {port + 49}; pass --port.")
    if candidate != port:
        print(f"Port {port} is in use (another player?), using {candidate}.")
    url = f"http://127.0.0.1:{candidate}/"
    print(f"A/B player at {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def suggest_jumps(x: np.ndarray, sr: int) -> list[dict]:
    """Intro + the loudest 12 s window (usually a chorus)."""
    from ..dsp import lufs as _l
    w = 12 * sr
    best, bt = -1e9, 0
    for i in range(0, max(1, len(x) - w), sr):
        v = _l(x[i:i + w], sr)
        if np.isfinite(v) and v > best:
            best, bt = v, i // sr
    return [dict(label="Start", t=0), dict(label=f"Loudest part {bt // 60}:{bt % 60:02d}", t=int(bt))]
