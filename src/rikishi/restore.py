"""Apollo lossy-audio restoration on the vocal (https://github.com/JusperLee/Apollo).

The network code is vendored in rikishi/apollo (CC BY-SA 4.0, see the notice there). The official
checkpoint (JusperLee/Apollo on Hugging Face, CC BY-SA 4.0, 66.5 MB) is downloaded on first use from
a pinned revision and checked against a pinned SHA-256 before it is loaded. It is loaded with
torch.load(weights_only=True) and an explicit allow-list of the config containers it holds, so the
pickle can't run code.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request

import numpy as np

from .audio import fit_length, resample
from .dsp import _oct_smooth, istft, stft

APOLLO_SR = 44100
WEIGHTS_REVISION = "c68bd80fdd9c0d93d2f4a833cb154624f660a561"
WEIGHTS_URL = f"https://huggingface.co/JusperLee/Apollo/resolve/{WEIGHTS_REVISION}/pytorch_model.bin"
WEIGHTS_SHA256 = "99d9af7f1ff20e63c393035513a655392818d66b4d7fc23d658175c1f15e8d76"
WEIGHTS_FILE = "apollo_official_c68bd80f.bin"


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ensure_weights(model_dir: str | None = None, log=print) -> str:
    """Return the path to the verified official Apollo checkpoint, downloading it if needed."""
    from .separate import default_model_dir
    model_dir = model_dir or default_model_dir()
    os.makedirs(model_dir, exist_ok=True)
    path = os.path.join(model_dir, WEIGHTS_FILE)
    if os.path.exists(path) and _sha256(path) == WEIGHTS_SHA256:
        return path
    log(f"  downloading Apollo weights (66.5 MB) to {path}")
    tmp = path + ".part"
    urllib.request.urlretrieve(WEIGHTS_URL, tmp)
    got = _sha256(tmp)
    if got != WEIGHTS_SHA256:
        os.replace(tmp, path + ".bad")
        raise RuntimeError(f"Apollo weights failed the SHA-256 check (got {got}, want {WEIGHTS_SHA256})")
    os.replace(tmp, path)
    return path


def _load_apollo(weights: str):
    import collections
    import typing

    import torch
    try:
        import omegaconf
        from omegaconf.base import ContainerMetadata, Metadata
        from omegaconf.nodes import AnyNode
    except ImportError as e:  # pragma: no cover
        raise ImportError("Apollo needs the 'separate' extra: pip install 'rikishi[separate]'") from e
    from torch.torch_version import TorchVersion

    from .apollo.model import Apollo

    safe = [omegaconf.DictConfig, omegaconf.ListConfig, ContainerMetadata, Metadata, AnyNode,
            typing.Any, collections.defaultdict, dict, list, int, TorchVersion]
    with torch.serialization.safe_globals(safe):
        conf = torch.load(weights, map_location="cpu", weights_only=True)
    if conf.get("model_name") != "Apollo":
        raise ValueError(f"{weights} is not an Apollo checkpoint")
    model = Apollo(sr=APOLLO_SR, win=20, feature_dim=256, layer=6)
    model.load_state_dict(conf["state_dict"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(dev).eval(), dev


def apollo_restore(x: np.ndarray, sr: int, weights: str | None = None, model_dir: str | None = None,
                   chunk_s: float = 10.0, overlap_s: float = 1.0, log=print) -> np.ndarray:
    """Run Apollo on x and EQ-match the result back to x's long-term tonal balance (Apollo tends to
    darken the top octave; we keep its texture repair, not its tone).

    weights: a local Apollo checkpoint; by default the official one is downloaded and verified."""
    import torch
    model, dev = _load_apollo(weights or ensure_weights(model_dir, log=log))
    y44 = resample(x, sr, APOLLO_SR).astype(np.float32)
    n44 = len(y44)
    ch, ov = int(chunk_s * APOLLO_SR), int(overlap_s * APOLLO_SR)
    out = np.zeros_like(y44, dtype=np.float64)
    wsum = np.zeros(n44)
    s = 0
    with torch.inference_mode():
        while s < n44:
            a, b = max(0, s - ov), min(n44, s + ch + ov)
            seg = torch.from_numpy(np.ascontiguousarray(y44[a:b].T))[None].to(dev)
            r = model(seg).squeeze(0).float().cpu().numpy().T[: b - a]
            r = fit_length(r, b - a)
            w = np.ones(b - a)
            fl = min(2 * ov, b - a)
            if a > 0:
                w[:fl] = np.linspace(0, 1, fl)
            if b < n44:
                w[-fl:] = np.minimum(w[-fl:], np.linspace(1, 0, fl))
            out[a:b] += r * w[:, None]
            wsum[a:b] += w
            s = n44 if s + ch >= n44 else s + ch
    y = fit_length(resample(out / np.maximum(wsum, 1e-9)[:, None], APOLLO_SR, sr), len(x))
    # tonal match back to the input (1/3 octave, +-4 dB) and drop anything above the source band
    f, Zx = stft(x, sr)
    _, Zy = stft(y, sr)
    px, py = (np.abs(Zx) ** 2).mean((0, 2)), (np.abs(Zy) ** 2).mean((0, 2))
    c = np.clip(_oct_smooth(f, np.sqrt(px / (py + 1e-20)), 1 / 3), 10 ** (-4 / 20), 10 ** (4 / 20))
    c[f > 20000] = np.minimum(c[f > 20000], 1.0)
    return istft(Zy * c[None, :, None], sr, len(x))
