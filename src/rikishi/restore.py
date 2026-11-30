"""Optional: Apollo lossy-audio restoration on the vocal (https://github.com/JusperLee/Apollo).

Apollo is licensed CC BY-SA 4.0 and is NOT bundled. To use it, clone the Apollo repository and
download its checkpoint yourself, then pass both paths. The checkpoint is loaded with
torch.load(weights_only=True) and an explicit allow-list of the config containers it contains,
so no arbitrary pickled code can run.
"""
from __future__ import annotations

import sys

import numpy as np

from .audio import fit_length, resample
from .dsp import _oct_smooth, istft, stft

APOLLO_SR = 44100


def _load_apollo(repo: str, weights: str):
    import collections
    import typing

    import torch
    sys.path.insert(0, repo)
    from look2hear.models import Apollo  # type: ignore
    import omegaconf
    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.nodes import AnyNode
    from torch.torch_version import TorchVersion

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


def apollo_restore(x: np.ndarray, sr: int, repo: str, weights: str, chunk_s: float = 10.0,
                   overlap_s: float = 1.0) -> np.ndarray:
    """Run Apollo on x and EQ-match the result back to x's long-term tonal balance (Apollo tends to
    darken the top octave; we keep its texture repair, not its tone)."""
    import torch
    model, dev = _load_apollo(repo, weights)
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
