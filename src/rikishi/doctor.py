"""`rikishi doctor`: report what works in this environment, with the fix for anything that doesn't."""
from __future__ import annotations

import importlib
import platform
import shutil
import sys


def _check(name, fn, fix, needed_for):
    try:
        detail = fn()
        return dict(name=name, ok=True, detail=detail, needed_for=needed_for)
    except Exception as e:  # noqa: BLE001 - we want every failure reported, not raised
        return dict(name=name, ok=False, detail=f"{type(e).__name__}: {e}", fix=fix, needed_for=needed_for)


def _python():
    if sys.version_info < (3, 10):
        raise RuntimeError(f"Python {platform.python_version()} is too old")
    return platform.python_version()


def _ffmpeg():
    p = shutil.which("ffmpeg")
    if not p:
        raise FileNotFoundError("ffmpeg is not on PATH")
    return p


def _core():
    for m in ("numpy", "scipy", "soundfile", "soxr", "pyloudnorm", "numba", "matplotlib"):
        importlib.import_module(m)
    return "ok"


def _torch():
    import torch
    cuda = torch.cuda.is_available()
    return dict(version=torch.__version__, cuda=cuda,
                gpu=torch.cuda.get_device_name(0) if cuda else None)


def _separator():
    # importing the separator pulls in torchvision ops; a torch/torchvision mismatch fails here
    from audio_separator.separator import Separator  # noqa: F401
    import audio_separator
    return getattr(audio_separator, "__version__", "ok")


def _apollo():
    import omegaconf  # noqa: F401
    from .apollo.model import Apollo  # noqa: F401
    return "ok"


def _pitch():
    import torchcrepe  # noqa: F401
    return "ok"


def doctor() -> dict:
    sep_fix = 'pip install "rikishi[separate] @ git+https://github.com/dmyoung1994/rikishi"'
    torch_fix = ("GPU: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 "
                 "(torch and torchvision must come from the same index); CPU-only: pip install torch torchvision torchaudio")
    checks = [
        _check("python", _python, "install Python 3.10 or newer", "everything"),
        _check("core", _core, 'pip install "rikishi @ git+https://github.com/dmyoung1994/rikishi"', "everything"),
        _check("ffmpeg", _ffmpeg, "install ffmpeg and put it on PATH (winget install ffmpeg / brew install ffmpeg / "
               "apt install ffmpeg); only needed to read m4a, mp3, opus and other compressed input",
               "compressed input files"),
        _check("torch", _torch, torch_fix, "rikishi run"),
        _check("separator", _separator, sep_fix + "  (if the error mentions torchvision::nms, reinstall torch and "
               "torchvision together from the same index)", "rikishi run"),
        _check("apollo", _apollo, sep_fix, "rikishi run (skip with --no-apollo)"),
        _check("pitch", _pitch, sep_fix, "rikishi run --clean-voice"),
    ]
    ok = {c["name"]: c["ok"] for c in checks}
    torch_info = checks[3]["detail"] if ok["torch"] and isinstance(checks[3]["detail"], dict) else {}
    can = {
        "measure / spectrogram / compare / serve": ok["python"] and ok["core"],
        "master (fast, no separation)": ok["python"] and ok["core"],
        "run (full pipeline)": all(ok[k] for k in ("python", "core", "torch", "separator", "apollo")),
        "read compressed input (m4a/mp3/opus)": ok["ffmpeg"],
        "run --clean-voice": all(ok[k] for k in ("python", "core", "torch", "separator", "apollo", "pitch")),
    }
    notes = []
    if ok["torch"] and not torch_info.get("cuda"):
        notes.append("No CUDA GPU: `rikishi run` works on CPU but takes much longer (tens of minutes per song).")
    return dict(ok=ok["python"] and ok["core"], can=can, checks=checks, notes=notes)
