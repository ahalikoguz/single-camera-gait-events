"""T2: small temporal convolutional network over the six keypoints (hips, knees, ankles).

Input (T, 35) at 50 Hz: scaled x, y of the six keypoints (0-11), their velocities in 1/s (12-23), presence masks
(24-29), one-hot view front / rear / side (30-32), camera height above the walking surface in m (33) and a treadmill
flag (34); missing values are 0 and carried by the masks. A fixed channel scaling (velocities x 0.25, camera height
(h - 1.4) / 0.4) is followed by a 1x1 convolution to 32 channels, five residual blocks (kernel 3, dilations
1-2-4-2-1, unpadded, dropout 0.3)

    y = x[:, :, d:-d] + W2 . Dropout(GELU(W1 *_d GELU(x)))       (W2: 1x1)

and GELU + 1x1 convolution to four logits: left IC, right IC, left FC, right FC. The receptive field is 21 samples
(+-0.2 s); 22,084 parameters per seed. At inference 10 edge-value samples are padded at both ends, the sigmoid
probabilities of the five seeds are averaged, and events are local maxima above 0.2, at least 0.5 s apart for the
same event and foot, refined by a three-point parabola.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import find_peaks

from . import WEIGHTS
from .preprocess import as_bool

DILATIONS = (1, 2, 4, 2, 1)
HALF = 10
HEADS = (("L", "IC"), ("R", "IC"), ("L", "FC"), ("R", "FC"))
VIEWS = ("front", "rear", "side")
THRESHOLD = 0.2
MIN_INTERVAL_S = 0.5


class Block(nn.Module):
    def __init__(self, width, dilation, dropout):
        super().__init__()
        self.d = int(dilation)
        self.conv = nn.Conv1d(width, width, 3, dilation=self.d, padding=0)
        self.pointwise = nn.Conv1d(width, width, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return x[:, :, self.d:-self.d] + self.pointwise(self.drop(F.gelu(self.conv(F.gelu(x)))))


class T2(nn.Module):
    """(B, T, 35) -> logits (B, T - 20, 4); output j belongs to input frame j + 10. The construction order fixes the
    initialization under ``torch.manual_seed`` and is part of the training recipe."""

    def __init__(self, width=32, dropout=0.3, n_input=35, n_output=4):
        super().__init__()
        self.config = dict(width=int(width), dropout=float(dropout), n_input=int(n_input), n_output=int(n_output),
                           dilations=list(DILATIONS), kernel=3)
        shift, scale = torch.zeros(n_input), torch.ones(n_input)
        scale[12:24] = 0.25
        shift[33], scale[33] = 1.4, 1.0 / 0.4
        self.register_buffer("shift", shift)
        self.register_buffer("scale", scale)
        self.input_conv = nn.Conv1d(n_input, width, 1)
        self.blocks = nn.ModuleList([Block(width, d, dropout) for d in DILATIONS])
        self.output_conv = nn.Conv1d(width, n_output, 1)

    def forward(self, x):
        h = self.input_conv(((x - self.shift) * self.scale).transpose(1, 2))
        for b in self.blocks:
            h = b(h)
        return self.output_conv(F.gelu(h)).transpose(1, 2)


def n_parameters(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def load_model(path):
    """One weight file (config, state, info), read with ``torch.load(weights_only=True)``."""
    z = torch.load(path, map_location="cpu", weights_only=True)
    c = z["config"]
    m = T2(c["width"], c["dropout"], c["n_input"], c["n_output"])
    m.load_state_dict(z["state"])
    return m.eval(), z.get("info", {})


def load_ensemble(name="t2", folder=WEIGHTS):
    """The five seeds of "t2" or "t2g" (or an explicit list of files)."""
    paths = name if isinstance(name, (list, tuple)) else sorted(glob.glob(os.path.join(folder, f"{name}_seed*.pt")))
    if not paths:
        raise FileNotFoundError(f"no weight files for {name!r} in {folder}")
    return [load_model(p)[0] for p in paths]


def save_model(model, path, info=None):
    """Weights as plain tensors and primitives (loadable with weights_only=True); never overwrites."""
    if os.path.exists(path):
        raise FileExistsError(path)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(dict(config=model.config, state=state, info=dict(info or {})), path)


def input_matrix(dp, view, camera_height_m, treadmill=0):
    """(T, 35) float32 input of a pre-processed sequence."""
    T = len(dp["t"])
    const = np.zeros((T, 5), np.float32)
    const[:, VIEWS.index(view)] = 1.0
    const[:, 3] = float(camera_height_m)
    const[:, 4] = float(as_bool(treadmill))
    X = np.concatenate([np.nan_to_num(dp["P"].reshape(T, 12)), np.nan_to_num(dp["V"].reshape(T, 12)),
                        dp["M"].astype(np.float32), const], axis=1)
    return X.astype(np.float32)


@torch.no_grad()
def probabilities(models, X):
    """Mean sigmoid probability (T, 4) of the ensemble; edge-value padding keeps the length T."""
    x = torch.from_numpy(np.ascontiguousarray(X, np.float32))[None]
    x = F.pad(x.transpose(1, 2), (HALF, HALF), mode="replicate").transpose(1, 2)
    p = None
    for m in models:
        q = torch.sigmoid(m(x))[0]
        p = q if p is None else p + q
    return (p / len(models)).numpy()


def find_events(p, t, threshold=THRESHOLD, min_interval_s=MIN_INTERVAL_S):
    """Peaks of one probability track: (times, scores)."""
    p = np.asarray(p, float)
    if len(p) < 3:
        return np.zeros(0), np.zeros(0)
    dt = float(np.median(np.diff(t)))
    idx, _ = find_peaks(p, height=threshold, distance=max(1, int(round(min_interval_s / dt))))
    times = []
    for i in idx:
        a, b, c = float(p[i - 1]), float(p[i]), float(p[i + 1])
        den = a - 2.0 * b + c
        off = float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)) if (den < 0 and np.isfinite(den)) else 0.0
        times.append(t[i] + off * dt)
    return np.array(times, float), p[idx]


def detect(dp, models, view, camera_height_m, treadmill=0, threshold=THRESHOLD, start=None, end=None):
    """T2 events of one pre-processed clip: (DataFrame side, event, time_s, score sorted by time, probabilities).
    Events outside [start, end] (default: the first and last raw time stamp) are dropped."""
    t = np.asarray(dp["t"], float)
    prob = probabilities(models, input_matrix(dp, view, camera_height_m, treadmill))
    rows = []
    for h, (side, event) in enumerate(HEADS):
        z, s = find_events(prob[:, h], t, threshold)
        rows += [(side, event, float(a), float(b)) for a, b in zip(z, s)]
    ev = pd.DataFrame(rows, columns=["side", "event", "time_s", "score"])
    span = dp.get("span", (t[0], t[-1]))
    lo = span[0] if start is None else float(start)
    hi = span[1] if end is None else float(end)
    ev = ev[(ev["time_s"] >= lo) & (ev["time_s"] <= hi)]
    return ev.sort_values(["time_s", "side", "event"], kind="mergesort").reset_index(drop=True), prob
