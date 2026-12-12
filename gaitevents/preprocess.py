"""Shared pre-processing of one person's 2D skeleton (the same for T0-k, T2, training and testing).

A raw sequence is a dict with ``t`` (T,) time stamps in seconds (not necessarily evenly spaced), ``P`` (T, 6, 2)
image coordinates of the left hip, right hip, left knee, right knee, left ankle and right ankle (x to the right,
y down; NaN = missing) and ``M`` (T, 6) presence. :func:`preprocess` returns the same keys on the multiples of
0.02 s inside the time range, plus ``V`` (velocity), ``center`` and ``scale``:

1. PCHIP per keypoint on the real time stamps; a gap between two valid samples (time difference minus the source
   sample step) of at most 0.2 s is bridged, a longer gap splits the track; no extrapolation.
2. Zero-phase second-order Butterworth low-pass filter at 6 Hz on every gap-free run (``filtfilt``,
   padlen = min(9, n - 1)).
3. Center = mid-hip (both hips present); scale = centered running median over 51 samples of the hip-ankle length
   (mean of both legs, or the one available); runs shorter than two samples are dropped.
4. Velocity of the scaled coordinates (``numpy.gradient`` on the time stamps, 1/s) within every valid run.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import signal
from scipy.interpolate import PchipInterpolator

FS = 50.0
DT = 1.0 / FS
MAX_GAP_S = 0.2
CUTOFF_HZ = 6.0
SCALE_WINDOW = 51
CONF_THRESHOLD = 0.3
VIEW_SIDE_THRESHOLD = 0.20
VIEW_MIN_FRAMES = 10
JOINTS = ("left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")
PASS_KEYS = ("event_side", "event_type", "event_t", "valid_intervals", "meta")


def as_bool(x):
    """True/False from a bool, 0/1 or text ("True", "false", "1", "0", "yes", "no"); anything else raises."""
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, float, np.integer, np.floating)) and x in (0, 1):
        return bool(x)
    s = str(x).strip().lower()
    if s in ("true", "t", "yes", "y", "1", "1.0"):
        return True
    if s in ("false", "f", "no", "n", "0", "0.0"):
        return False
    raise ValueError(f"not a boolean value: {x!r}")


def raw_sequence(t, P, conf=None, threshold=CONF_THRESHOLD):
    """Raw sequence from time stamps, keypoints (T, 6, 2) and optional confidences (T, 6); conf < 0.3 is missing."""
    P = np.array(P, np.float32)
    M = np.isfinite(P).all(-1)
    if conf is not None:
        M &= np.nan_to_num(np.asarray(conf, np.float32)) >= threshold
    P[~M] = np.nan
    return dict(t=np.asarray(t, np.float64), P=P, M=M)


def runs(m):
    """Boolean array -> [(start, stop)] of its runs of True."""
    d = np.diff(np.r_[0, np.asarray(m, int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def grid(t, dt=DT):
    """Multiples of ``dt`` inside [t[0], t[-1]]."""
    k0 = int(np.ceil(t[0] / dt - 1e-9))
    k1 = int(np.floor(t[-1] / dt + 1e-9))
    return np.round(np.arange(k0, k1 + 1) * dt, 10)


def resample(t, X, M, tg, max_gap_s=MAX_GAP_S):
    """PCHIP of every keypoint onto ``tg`` with the gap rule; returns (Xg, Mg)."""
    t = np.asarray(t, float)
    X = np.asarray(X, float)
    step = float(np.median(np.diff(t)))
    Xg = np.full((len(tg), X.shape[1], 2), np.nan)
    Mg = np.zeros((len(tg), X.shape[1]), bool)
    for j in range(X.shape[1]):
        idx = np.flatnonzero(M[:, j])
        if len(idx) == 0:
            continue
        tj = t[idx]
        cut = np.r_[0, np.flatnonzero(np.diff(tj) - step > max_gap_s + 1e-9) + 1, len(idx)]
        for a, b in zip(cut[:-1], cut[1:]):
            ts = tj[a:b]
            lo = int(np.searchsorted(tg, ts[0] - 1e-9, "left"))
            hi = int(np.searchsorted(tg, ts[-1] + 1e-9, "right"))
            if hi <= lo:
                continue
            xs = X[idx[a:b], j, :]
            if b - a == 1:
                Xg[lo:hi, j] = xs[0]
            else:
                Xg[lo:hi, j] = PchipInterpolator(ts, xs, axis=0, extrapolate=False)(np.clip(tg[lo:hi], ts[0], ts[-1]))
            Mg[lo:hi, j] = True
    Mg &= np.isfinite(Xg).all(axis=-1)
    Xg[~Mg] = np.nan
    return Xg, Mg


def lowpass(X, M, cutoff_hz=CUTOFF_HZ, fs=FS):
    """Zero-phase second-order Butterworth filter on every gap-free run of every keypoint."""
    b, a = signal.butter(2, cutoff_hz / (fs / 2.0))
    Y = np.array(X, float, copy=True)
    for j in range(X.shape[1]):
        for s0, s1 in runs(M[:, j]):
            if s1 - s0 >= 2:
                Y[s0:s1, j, :] = signal.filtfilt(b, a, Y[s0:s1, j, :], axis=0, padlen=min(9, s1 - s0 - 1))
    Y[~M] = np.nan
    return Y


def leg_length(X, M):
    """Hip-ankle length per frame: mean of both legs, or the one available (NaN if neither)."""
    left = np.where(M[:, 0] & M[:, 4], np.linalg.norm(X[:, 0] - X[:, 4], axis=-1), np.nan)
    right = np.where(M[:, 1] & M[:, 5], np.linalg.norm(X[:, 1] - X[:, 5], axis=-1), np.nan)
    with np.errstate(invalid="ignore"):
        both = np.isfinite(left) & np.isfinite(right)
        return np.where(both, 0.5 * (left + right), np.where(np.isfinite(left), left, right))


def center_and_scale(X, M, window=SCALE_WINDOW):
    """Mid-hip (T, 2) where both hips are present; centered running median of the leg length (T,)."""
    c = np.where((M[:, 0] & M[:, 1])[:, None], 0.5 * (X[:, 0] + X[:, 1]), np.nan)
    s = pd.Series(leg_length(X, M)).rolling(window, center=True, min_periods=1).median().to_numpy(copy=True)
    s[~(s > 0)] = np.nan
    return c, s


def normalize(X, M, c, s):
    """(X - center) / scale; frames without center or scale and valid runs shorter than two samples are masked."""
    ok = M & np.isfinite(c).all(axis=-1)[:, None] & np.isfinite(s)[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        Xn = (X - c[:, None, :]) / s[:, None, None]
    for j in range(X.shape[1]):
        for a, b in runs(ok[:, j]):
            if b - a < 2:
                ok[a:b, j] = False
    Xn[~ok] = np.nan
    return Xn, ok


def velocity(Xn, Mn, t):
    """``numpy.gradient`` with respect to time within every valid run (1/s); NaN elsewhere."""
    V = np.full(Xn.shape, np.nan)
    for j in range(Xn.shape[1]):
        for a, b in runs(Mn[:, j]):
            if b - a >= 2:
                V[a:b, j] = np.gradient(Xn[a:b, j], t[a:b], axis=0)
    return V


def assign_view(P, M, side_threshold=VIEW_SIDE_THRESHOLD, min_frames=VIEW_MIN_FRAMES):
    """Automatic view from d = (x_left_hip - x_right_hip) / leg length on frames with both hips: median |d| below the
    threshold -> "side", else median d > 0 -> "front", < 0 -> "rear". Returns (view or None, median d)."""
    P = np.asarray(P, float)
    leg = leg_length(P, M)
    ok = M[:, 0] & M[:, 1] & np.isfinite(leg) & (leg > 0)
    if ok.sum() < min_frames:
        return None, None
    d = (P[ok, 0, 0] - P[ok, 1, 0]) / leg[ok]
    if np.median(np.abs(d)) < side_threshold:
        return "side", float(np.median(d))
    return ("front" if np.median(d) > 0 else "rear"), float(np.median(d))


def preprocess(seq, extra_filter_hz=None):
    """Raw sequence -> pre-processed sequence (``extra_filter_hz``: training augmentation only). ``span`` keeps the
    first and last raw time stamp (default clip limits); events, valid intervals and meta are passed through."""
    t = np.asarray(seq["t"], float)
    tg = grid(t)
    if len(tg) < 2:
        raise ValueError("the 50-Hz grid has fewer than 2 samples")
    X, M = resample(t, seq["P"], seq["M"], tg)
    if extra_filter_hz:
        X = lowpass(X, M, float(extra_filter_hz))
    X = lowpass(X, M)
    c, s = center_and_scale(X, M)
    Pn, Mn = normalize(X, M, c, s)
    V = velocity(Pn, Mn, tg)
    out = dict(t=tg, P=Pn.astype(np.float32), M=Mn, V=V.astype(np.float32), center=c.astype(np.float32),
               scale=s.astype(np.float32), span=(float(t[0]), float(t[-1])))
    out.update({k: seq[k] for k in PASS_KEYS if k in seq})
    return out
