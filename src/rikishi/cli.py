"""rikishi command-line interface."""
from __future__ import annotations

import argparse
import json
import os
import sys


def _common(p):
    p.add_argument("input", help="audio file (wav, flac, m4a, mp3, opus, ...)")
    p.add_argument("-o", "--out", help="output folder (default: <input name>-rikishi)")
    p.add_argument("--lufs", type=float, default=-11.5, help="target integrated loudness (default -11.5)")
    p.add_argument("--ceiling", type=float, default=-1.0, help="true-peak ceiling in dBTP (default -1.0)")
    p.add_argument("--no-debird", action="store_true", help="skip the birdie remover")
    p.add_argument("--no-player", action="store_true", help="don't build the A/B player")
    p.add_argument("--no-spectrograms", action="store_true", help="don't render comparison spectrograms")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="rikishi",
                                 description="Repair, remix and master AI-generated songs.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="full pipeline: separate stems, studio remix, master (GPU recommended)")
    _common(p)
    p.add_argument("--dry-vocal", action="store_true", help="remove the vocal's original reverb completely")
    p.add_argument("--room-db", type=float, default=-6.0, help="level of the original vocal reverb kept (default -6)")
    p.add_argument("--vocal-db", type=float, default=1.0, help="vocal level change vs the original (default +1)")
    p.add_argument("--bass-db", type=float, default=-1.5, help="bass level change (default -1.5)")
    p.add_argument("--no-apollo", action="store_true", help="skip Apollo restoration of the vocal")
    p.add_argument("--apollo-weights", help="use a local Apollo checkpoint instead of the official one")
    p.add_argument("--models", help="where to cache separation models (default ~/.cache/rikishi/models)")

    p = sub.add_parser("master", help="no separation: repair + master the full mix (fast, CPU)")
    _common(p)

    p = sub.add_parser("compare", help="build an A/B player for two files")
    p.add_argument("a"); p.add_argument("b")
    p.add_argument("-o", "--out", default="ab-player")
    p.add_argument("--a-label", default="A"); p.add_argument("--b-label", default="B")
    p.add_argument("--title", default="A/B comparison")
    p.add_argument("--serve", action="store_true", help="serve it and open the browser")
    p.add_argument("--port", type=int, default=8765)

    p = sub.add_parser("serve", help="serve an existing A/B player folder")
    p.add_argument("folder"); p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="don't open a browser window")

    p = sub.add_parser("measure", help="print loudness, peak, tonal balance and grain for files (JSON)")
    p.add_argument("files", nargs="+")

    p = sub.add_parser("spectrogram", help="render comparison spectrograms (PNG) for 1+ time-aligned files")
    p.add_argument("files", nargs="+")
    p.add_argument("-o", "--out", default="spectrograms")
    p.add_argument("--labels", nargs="+", help="one label per file")
    p.add_argument("--at", type=float, help="start of the grain zoom in seconds (default: busiest 3-12 kHz spot)")
    p.add_argument("--zoom", type=float, default=1.5, help="grain zoom length in seconds (default 1.5)")

    sub.add_parser("doctor", help="check the installation and print what works (JSON)")

    a = ap.parse_args(argv)

    if a.cmd in ("run", "master"):
        out = a.out or os.path.splitext(a.input)[0] + "-rikishi"
        from . import pipeline
        if a.cmd == "run":
            from .remix import RemixConfig
            cfg = RemixConfig(debird=not a.no_debird, keep_room_db=None if a.dry_vocal else a.room_db,
                              vocal_offset_db=a.vocal_db, bass_offset_db=a.bass_db)
            pipeline.run(a.input, out, a.lufs, a.ceiling, cfg, not a.no_apollo, a.apollo_weights, a.models,
                         make_player=not a.no_player,
                         make_spectrograms=not a.no_spectrograms)
        else:
            pipeline.run_mix_only(a.input, out, a.lufs, a.ceiling, use_debird=not a.no_debird,
                                  make_player=not a.no_player,
                         make_spectrograms=not a.no_spectrograms)
        print(f"\nOutput: {os.path.abspath(out)}")
        if not a.no_player:
            print(f"Listen: rikishi serve \"{os.path.join(out, 'ab-player')}\"")
    elif a.cmd == "compare":
        from .player import build, serve
        build(a.a, a.b, a.out, a.a_label, a.b_label, a.title)
        print(f"A/B player written to {os.path.abspath(a.out)}")
        if a.serve:
            serve(a.out, a.port)
    elif a.cmd == "serve":
        from .player import serve
        serve(a.folder, a.port, open_browser=not a.no_browser)
    elif a.cmd == "spectrogram":
        from .spectro import render
        files = render(a.files, a.out, a.labels, a.at, a.zoom)
        print(json.dumps({k: os.path.abspath(v) for k, v in files.items()}, indent=1))
    elif a.cmd == "doctor":
        from .doctor import doctor
        rep = doctor()
        print(json.dumps(rep, indent=1))
        return 0 if rep["ok"] else 1
    elif a.cmd == "measure":
        from .audio import load
        from .metrics import report
        for f in a.files:
            x, sr = load(f)
            print(json.dumps({os.path.basename(f): report(x, sr)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
