"""Training data and training of T2 / T2-G.

Training sequences are raw sequences (:mod:`gaitevents.preprocess`) with kinematic labels (``event_side``,
``event_type``, ``event_t``), ``valid_intervals`` (where the labels are complete) and ``meta`` (dataset, person,
trial, camera, view, camera_height_m, treadmill, is_real; virtual sequences also ``virtual`` = the camera geometry
the noise model needs). They are stored with :func:`gaitevents.pose.save_sequence`. Sources:

* real skeletons: Kuopio (OpenPose BODY_25, side view, about 1-s trials, "window" units) and DualSystem (YOLOv8n-pose
  COCO 17, frontal and side treadmill walks, "section" units); labels from the markers by the Zeni rule
  (:func:`zeni_kuopio`, :func:`zeni_treadmill`);
* virtual cameras (:func:`virtual_sequence`): joint centers of the marker data projected through random pinhole
  cameras; the fitted noise model (:func:`apply_noise`, ``configs/noise_model.json``) is drawn afresh for every
  training sample. T2 uses frontal and rear virtual sequences of Kuopio and DualSystem; T2-G adds frontal and rear
  virtual sequences of Fukuchi, Schreiber and Van Criekinge (labels by :func:`zeni_overground`).

Recipe: Gaussian targets (SD 20 ms) at every label for the four heads; weighted binary cross-entropy with a constant
pos_weight = (1 - f) / f (f = mean over sampler cells of the label mass on the un-augmented 50-Hz grids); AdamW
(lr 1e-3, weight decay 1e-4); batches of 64; 100 batches per epoch; 38 epochs; seeds 1-5. Every batch draws the
(set x view x real/virtual) cells equally, persons equally within a cell and units equally within a person. The
augmentation (time scale 0.75-1.25, frame rate 25/30 fps for real skeletons, 1 % noise, short keypoint drop-outs,
extra 3-8 Hz low-pass with probability 0.5 except for the real DualSystem skeletons, which their authors smoothed,
mirror with probability 0.5, slowly varying gain of the vertical ankle signals in frontal/rear views with
probability 0.5) is applied once to every sample of a
pre-generated bank (16,000 samples per cell); only the camera-height jitter of real samples (+-0.1 m) is redrawn
at every draw. The order of all random draws is part of the recipe.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
import zlib

import numpy as np
import pandas as pd
from scipy import signal

from . import CONFIGS
from .model import T2, input_matrix, n_parameters, save_model
from .pose import load_sequence
from .preprocess import grid, leg_length, preprocess, velocity

HALF = 10
HEADS = (("L", "IC"), ("R", "IC"), ("L", "FC"), ("R", "FC"))
VIEW_RANK = {"rear": 0, "front": 1, "side": 2}
HEIGHT = {"kuopio": 1.07, "dualsystem": 1.27}          # camera heights of the real development skeletons (m)
NEW_SETS = ("fukuchi", "schreiber", "vancriekinge")
RECIPE = dict(width=32, dropout=0.3, sigma_ms=20.0, epochs=38, batches_per_epoch=100, batch_size=64, lr=1e-3,
              weight_decay=1e-4)
NOISE_MODEL = os.path.join(CONFIGS, "noise_model.json")
SEED = 20261127


# ================================================================================================= labels
def _parabola(y, i):
    a, b, c = y[i - 1], y[i], y[i + 1]
    p = a - 2 * b + c
    return 0.5 * (a - c) / p if p != 0 else 0.0


def _fill(x, max_gap):
    """Linear filling of interior gaps of at most ``max_gap`` samples."""
    x = np.asarray(x, float).copy()
    i = np.flatnonzero(np.isfinite(x))
    for a, b in zip(i[:-1], i[1:]):
        if 1 < b - a <= max_gap + 1:
            x[a + 1:b] = np.interp(np.arange(a + 1, b), [a, b], [x[a], x[b]])
    return x


def zeni_overground(t, markers):
    """Overground Zeni rule (markers in mm at 100 Hz, Z up; LHEE, RHEE, LTOE, RTOE, LPSI, RPSI, LASI, RASI):
    4th-order 6-Hz zero-phase filter (gaps <= 10 samples filled, parts >= 30 samples), sacrum = mid-PSIS, progression
    axis = net horizontal pelvis displacement; IC = heel peak, FC = toe trough relative to the sacrum (find_peaks:
    0.5 s apart, prominence max(0.15 x 95th percentile of |x - median|, 30 mm)); parabolic refinement.
    Returns [(side, event, time_s)]."""
    t = np.asarray(t, float)
    b, a = signal.butter(4, 6.0 / 50.0)
    seg = {}
    for k in ("LHEE", "RHEE", "LTOE", "RTOE", "LPSI", "RPSI", "LASI", "RASI"):
        X = np.asarray(markers[k], float)
        Q = np.full(X.shape, np.nan)
        for j in range(3):
            y = np.full(len(X), np.nan)
            ok = np.isfinite(X[:, j])
            if ok.sum() >= 2:
                y = np.interp(np.arange(len(X)), np.flatnonzero(ok), X[ok, j])
                for s0, s1 in _runs(~ok):
                    if s1 - s0 > 10 or s0 == 0 or s1 == len(X):
                        y[s0:s1] = np.nan
            for s0, s1 in _runs(np.isfinite(y)):
                if s1 - s0 >= 30 and np.isfinite(y).sum() >= 30:
                    Q[s0:s1, j] = signal.filtfilt(b, a, y[s0:s1], padlen=min(27, s1 - s0 - 1))
        seg[k] = Q
    sacrum = 0.5 * (seg["LPSI"] + seg["RPSI"])
    pelvis = 0.25 * (seg["LPSI"] + seg["RPSI"] + seg["LASI"] + seg["RASI"])
    q = pelvis[np.isfinite(pelvis[:, :2]).all(axis=1)]
    if len(q) < 30:
        return []
    d = (q[-1, :2] - q[0, :2]) / np.linalg.norm(q[-1, :2] - q[0, :2])
    ix, ev = np.arange(len(t), dtype=float), []
    for side in ("L", "R"):
        for event, key, sign in (("IC", "HEE", 1.0), ("FC", "TOE", -1.0)):
            y = sign * ((seg[side + key][:, :2] - sacrum[:, :2]) @ d)
            ok = np.isfinite(y)
            if ok.sum() < 30:
                continue
            prom = max(0.15 * np.nanpercentile(np.abs(y - np.nanmedian(y)), 95), 30.0)
            peaks, _ = signal.find_peaks(np.nan_to_num(y, nan=np.nanmin(y[ok])), distance=50, prominence=prom)
            for i in peaks[ok[peaks]]:
                f = float(i) if (i <= 0 or i >= len(y) - 1 or not np.isfinite(y[i - 1:i + 2]).all()) else i + _parabola(y, i)
                ev.append((side, event, float(np.interp(f, ix, t))))
    return sorted(ev, key=lambda e: (e[2], e[0], e[1]))


def zeni_kuopio(heel, toe, pelvis_y, direction, fs=100.0):
    """Kuopio labels: lab Y axis times the walking sign, pelvis = mean Y of the four pelvis markers, heel = Foot1,
    toe = Foot2 (mm); gaps <= 15 samples filled, parts >= 20 samples filtered (2nd order, 7 Hz, zero phase);
    find_peaks with prominence 100 mm and distance 40 samples; extrema in the first or last 2 samples of a part
    dropped. heel, toe: {"L": (N, 3), "R": (N, 3)}. Returns kinematic stances [(side, IC time, FC time)]: each IC
    with the first FC of the same foot 0.25-1.5 s later (time from the first marker sample)."""
    b, a = signal.butter(2, 7.0 / (fs / 2))
    ev = {"IC": [], "FC": []}
    for side in ("L", "R"):
        for event, marker in (("IC", heel[side]), ("FC", toe[side])):
            s = _fill((np.asarray(marker, float)[:, 1] - pelvis_y) * direction, 15)
            for s0, s1 in _runs(np.isfinite(s)):
                if s1 - s0 < 20:
                    continue
                q = signal.filtfilt(b, a, s[s0:s1], padlen=min(15, s1 - s0 - 1))
                peaks, _ = signal.find_peaks(q if event == "IC" else -q, prominence=100, distance=40)
                ev[event] += [((s0 + k + _parabola(q, k)) / fs, side) for k in peaks if 2 <= k <= len(q) - 3]
    stances = []
    for side in ("L", "R"):
        fc = sorted(t for t, s in ev["FC"] if s == side)
        for ic in sorted(t for t, s in ev["IC"] if s == side):
            later = [f for f in fc if 0.25 < f - ic < 1.5]
            if later:
                stances.append((side, ic, later[0]))
    return stances


def zeni_treadmill(X, names, fs=120.0):
    """DualSystem treadmill labels (markers (N, M, 3), Y up, no filter): forward = mean horizontal PSIS -> ASIS
    vector, pelvis = mean of the four pelvis markers; per foot and event the signal minus its median, find_peaks with
    distance 0.6 x stride period (autocorrelation, 0.4-2.5 s) and prominence 0.3 x (95th - 5th percentile).
    Returns [(side, event, time_s)] with time = sample / fs."""
    g = {m: X[:, names.index(m)] for m in ("LASI", "RASI", "LPSI", "RPSI")}
    v = np.nanmean(0.5 * (g["LASI"] + g["RASI"]) - 0.5 * (g["LPSI"] + g["RPSI"]), axis=0)
    v[1] = 0.0
    fwd = v / np.linalg.norm(v)
    pel = np.nanmean(np.stack(list(g.values()), axis=1), axis=1)
    ev = []
    for side in ("L", "R"):
        he = (X[:, names.index(side + "HEE")] - pel) @ fwd
        x = np.nan_to_num(he - np.nanmean(he))
        f = np.fft.rfft(x, 2 * len(x))
        ac = np.fft.irfft(f * np.conj(f))[:len(x)]
        ac /= ac[0]
        period = (int(0.4 * fs) + int(np.argmax(ac[int(0.4 * fs):int(2.5 * fs)]))) / fs
        for event, s in (("IC", he), ("FC", -((X[:, names.index(side + "TOE")] - pel) @ fwd))):
            s = s - np.nanmedian(s)
            span = np.nanpercentile(s, 95) - np.nanpercentile(s, 5)
            k, _ = signal.find_peaks(np.nan_to_num(s, nan=-1e9), distance=max(1, int(0.6 * period * fs)),
                                     prominence=0.3 * span)
            ev += [(side, event, (j + _parabola(s, j)) / fs) for j in k if 1 <= j <= len(s) - 2]
    return sorted(ev, key=lambda e: (e[2], e[0], e[1]))


def _runs(m):
    d = np.diff(np.r_[0, np.asarray(m, int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


# ================================================================================================= virtual cameras
def joint_centres(markers, up=(0.0, 1.0, 0.0)):
    """Plug-in Gait markers (N, 3) in m -> joint centers (N, 6, 3): hips by the Harrington et al. (2007) regression
    on pelvis width and depth, knees and ankles 50 mm and 35 mm medial to the lateral markers; heel and toe (N, 4, 3);
    forward axis. (Kuopio provides functional joint centers in its C3D files.)"""
    up = np.asarray(up, float)
    unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)  # noqa: E731
    g = {k: np.asarray(v, float) for k, v in markers.items()}
    asi, psi = 0.5 * (g["LASI"] + g["RASI"]), 0.5 * (g["LPSI"] + g["RPSI"])
    z = unit(g["RASI"] - g["LASI"])
    x = unit((asi - psi) - np.sum((asi - psi) * z, axis=1, keepdims=True) * z)
    y = np.cross(z, x)
    pw = float(np.nanmedian(np.linalg.norm(g["RASI"] - g["LASI"], axis=1))) * 1000.0
    pd_ = float(np.nanmedian(np.linalg.norm(asi - psi, axis=1))) * 1000.0
    hx, hy, hz = (-0.24 * pd_ - 9.9) / 1000.0, (-0.30 * pw - 10.9) / 1000.0, (0.33 * pw + 7.3) / 1000.0
    right = unit(z - np.sum(z * up, axis=1, keepdims=True) * up)
    JC = np.stack([asi + hx * x + hy * y - hz * z, asi + hx * x + hy * y + hz * z, g["LKNE"] + 0.05 * right,
                   g["RKNE"] - 0.05 * right, g["LANK"] + 0.035 * right, g["RANK"] - 0.035 * right], axis=1)
    F = np.stack([g["LHEE"], g["RHEE"], g["LTOE"], g["RTOE"]], axis=1)
    fwd = np.nanmean(asi - psi, axis=0)
    fwd = fwd - (fwd @ up) * up
    return JC, F, fwd / np.linalg.norm(fwd)


SEED_VIEW = {"front": "on", "rear": "arka", "side": "yan"}     # view codes in the generator keys of the study


def generator(*parts):
    """Per-sequence random generator from (seed, parts...): order independent and reproducible. The study's keys:
    ("ku", person, trial, SEED_VIEW[view], i) for the two Kuopio cameras i = 1, 2; ("ds", person, walk,
    SEED_VIEW[view], c) for the 40 DualSystem sections c = 0..39; ("t2g", set, person, trial, SEED_VIEW[view], i)
    for the T2-G sources."""
    return np.random.default_rng([SEED, zlib.crc32("|".join(map(str, parts)).encode("utf-8"))])


def _rotate(v, axis, angle):
    k = axis / np.linalg.norm(axis)
    return v * np.cos(angle) + np.cross(k, v) * np.sin(angle) + k * (k @ v) * (1 - np.cos(angle))


def _camera(C, target, up, pan_deg, pitch_deg, f_px):
    z = (target - C) / np.linalg.norm(target - C)
    z = _rotate(z, up, np.deg2rad(pan_deg))
    x = np.cross(z, up) / np.linalg.norm(np.cross(z, up))
    z = _rotate(z, x, np.deg2rad(pitch_deg))
    return dict(C=np.asarray(C, float), R=np.stack([x, np.cross(z, x), z]), f=float(f_px), cx=960.0, cy=540.0)


def project(X, cam):
    """World points (..., 3) -> pixels (..., 2) and depth (...)."""
    Pc = (np.asarray(X, float) - cam["C"]) @ cam["R"].T
    with np.errstate(invalid="ignore", divide="ignore"):
        uv = np.stack([cam["f"] * Pc[..., 0] / Pc[..., 2] + cam["cx"], cam["f"] * Pc[..., 1] / Pc[..., 2] + cam["cy"]], -1)
    return uv, Pc[..., 2]


def _interpolate(t, X, tk):
    tk = np.clip(tk, t[0], t[-1])
    j = np.clip(np.searchsorted(t, tk, side="right") - 1, 0, len(t) - 2)
    w = (tk - t[j]) / (t[j + 1] - t[j])
    out = X[j] * (1 - w)[:, None, None] + X[j + 1] * w[:, None, None]
    out[w <= 1e-9] = X[j[w <= 1e-9]]
    out[w >= 1 - 1e-9] = X[j[w >= 1 - 1e-9] + 1]
    return out


def frame_times(t0, t1, fps, phase):
    tk = t0 + (phase + np.arange(max(int(np.floor((t1 - t0) * fps - phase)) + 1, 0))) / fps
    return tk[tk <= t1]


def sample_camera(rng, view, source, tk):
    """Random pinhole camera: azimuth +-10 deg around the view (side: left or right), height 0.7-2.1 m above the
    walking surface, distance 2-8 m (overground front/rear, nearest point; limited by the walked path), 3-6 m
    (overground side, perpendicular) or 2-4 m (treadmill), pan and pitch +-5 deg, 25 or 30 fps with random phase,
    1920 x 1080 sensor, person height 0.30-0.80 of the image height (reduced to keep 2 % margins)."""
    up, fw = np.asarray(source["up"], float), np.asarray(source["forward"], float)
    JCk = _interpolate(source["t"], source["JC"], tk)
    pel = 0.5 * (JCk[:, 0] + JCk[:, 1])
    pel = pel[np.isfinite(pel).all(axis=1)]
    p_mean, ground = pel.mean(axis=0), float(source["ground"])
    horiz = lambda p: p - (p @ up)[..., None] * up if np.ndim(p) > 1 else p - (p @ up) * up  # noqa: E731
    dev = rng.uniform(-10.0, 10.0)
    base = {"front": 0.0, "rear": 180.0}.get(view)
    if base is None:
        base = 90.0 if rng.random() < 0.5 else -90.0
    direction = np.cos(np.deg2rad(base + dev)) * fw + np.sin(np.deg2rad(base + dev)) * np.cross(up, fw)
    ph, pelh = horiz(p_mean), horiz(pel)
    path = float(np.ptp(pelh @ fw))
    if int(source["treadmill"]):
        D = rng.uniform(2.0, 4.0)
    elif view == "side":
        D = rng.uniform(3.0, 6.0) / max(np.cos(np.deg2rad(dev)), 1e-6)
    else:
        near, lo, hi = rng.uniform(2.0, max(2.0, 8.0 - path)), 0.0, 50.0
        for _ in range(60):          # bisection for the distance giving the nearest approach ``near``
            D = 0.5 * (lo + hi)
            lo, hi = (D, hi) if np.min(np.linalg.norm(ph + D * direction - pelh, axis=1)) < near else (lo, D)
        D = 0.5 * (lo + hi)
    h = rng.uniform(0.7, 2.1)
    C = ph + D * direction + (ground + h) * up
    pan, pitch = rng.uniform(-5.0, 5.0), rng.uniform(-5.0, 5.0)
    fps, phase = int(rng.choice([25, 30])), float(rng.random())
    cam = _camera(C, p_mean, up, pan, pitch, 1.0)
    H = (float(np.median(pel @ up)) - ground) / 0.53
    bottom = ph + ground * up
    (_, v0), _ = project(bottom, cam)
    (_, v1), _ = project(bottom + H * up, cam)
    f_px = rng.uniform(0.30, 0.80) * 1080 / max(abs(v0 - v1), 1e-9)
    Fk = _interpolate(source["t"], source["F"], tk) if source.get("F") is not None else np.zeros((len(tk), 0, 3))
    head = horiz(0.5 * (JCk[:, 0] + JCk[:, 1])) + (ground + H) * up
    pts = np.concatenate([JCk, Fk, head[:, None]], axis=1).reshape(-1, 3)
    Pc = (pts[np.isfinite(pts).all(axis=1)] - cam["C"]) @ cam["R"].T
    front = Pc[:, 2] > 0.1
    if not np.isfinite(cam["C"]).all() or front.sum() < 3:
        raise ValueError("invalid camera (points not in front of the camera)")
    xn, yn = Pc[front, 0] / Pc[front, 2], Pc[front, 1] / Pc[front, 2]
    mx, my = (0.5 - 0.02) * 1920, (0.5 - 0.02) * 1080
    cam["f"] = float(min(f_px, min(mx / max(np.abs(xn).max(), 1e-9), my / max(np.abs(yn).max(), 1e-9))))
    cam.update(view=view, height_m=float(h), fps=fps, phase=phase)
    return cam


def virtual_sequence(source, view, rng, **meta):
    """Noise-free virtual sequence of a marker source in a random camera (None if shorter than 10 frames).
    source: t (N,), JC (N, 6, 3) joint centers, optional F (N, 4, 3) heel/toe, up and forward unit vectors, ground
    level along up, treadmill flag, t0 / t1 (part used), events [(side, event, t)], valid_intervals [(a, b)]."""
    t = np.asarray(source["t"], float)
    cam = sample_camera(rng, view, source, t[(t >= source["t0"]) & (t <= source["t1"])])
    tk = frame_times(source["t0"], source["t1"], cam["fps"], cam["phase"])
    if len(tk) < 10:
        return None
    JCk = _interpolate(source["t"], source["JC"], tk)
    P, z = project(JCk, cam)
    M = np.isfinite(P).all(axis=2) & (z > 0.1) & (P[..., 0] >= 0) & (P[..., 0] < 1920) & (P[..., 1] >= 0) & (P[..., 1] < 1080)
    P = P.astype(np.float32)
    P[~M] = np.nan
    ev = sorted([e for e in source["events"] if tk[0] <= e[2] <= tk[-1]], key=lambda e: (e[2], e[0], e[1]))
    vi = [(max(a, tk[0]), min(b, tk[-1])) for a, b in source.get("valid_intervals", [(tk[0], tk[-1])])
          if min(b, tk[-1]) > max(a, tk[0])]
    pel = np.nanmean(0.5 * (JCk[:, 0] + JCk[:, 1]), axis=0)
    (ua, _), _ = project(pel, cam)
    (ub, _), _ = project(pel + 0.2 * np.asarray(source["forward"], float), cam)
    geometry = dict(fps=cam["fps"], view=view, walking_x_sign=int(np.sign(ub - ua)) if np.isfinite(ub - ua) else 0,
                    near_side="L" if np.nanmean(z[:, 0]) < np.nanmean(z[:, 1]) else "R",
                    left_hip_in_image="right" if np.nanmean(P[:, 0, 0]) > np.nanmean(P[:, 1, 0]) else "left")
    meta = dict(meta, view=view, camera_height_m=round(cam["height_m"], 4), treadmill=int(source["treadmill"]),
                is_real=0, skeleton="virtual", virtual=geometry)
    return dict(t=tk.astype(np.float64), P=P, M=M, event_side=np.array([e[0] for e in ev], "U1"),
                event_type=np.array([e[1] for e in ev], "U2"), event_t=np.array([e[2] for e in ev], float),
                valid_intervals=np.asarray(vi, float).reshape(-1, 2), meta=meta)


# ================================================================================================= noise model
def load_noise_model(path=NOISE_MODEL):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def apply_noise(d, model, rng):
    """Noisy copy of a noise-free virtual sequence: per keypoint and axis a constant bias plus AR(1) noise (in units
    of the person scale), left-right swaps of hip, knee and ankle pairs and missing-keypoint episodes, with the
    profile of the view (side: Kuopio or DualSystem at random; front and rear: DualSystem frontal)."""
    s, view = d["meta"].get("virtual", {}), d["meta"]["view"]
    names = list(model["views"][view]["profiles"])
    w = np.array([model["views"][view]["profiles"][a] for a in names], float)
    pr = model["profiles"][names[int(rng.choice(len(names), p=w / w.sum()))]]
    t = np.asarray(d["t"], float)
    fps = float(s.get("fps", 1.0 / np.median(np.diff(t))))
    P, M, n = np.asarray(d["P"], float).copy(), np.asarray(d["M"], bool).copy(), len(t)
    L = 0.5 * (np.linalg.norm(P[:, 0] - P[:, 4], axis=1) + np.linalg.norm(P[:, 1] - P[:, 5], axis=1))
    sc = np.array([np.median(L[(t >= ti - 0.5) & (t <= ti + 0.5) & np.isfinite(L)])
                   if ((t >= ti - 0.5) & (t <= ti + 0.5) & np.isfinite(L)).any() else np.nan for ti in t])
    sc = np.where(np.isfinite(sc), sc, np.nanmedian(sc))
    if view == "side":                   # model order: near/far legs, x along the walking direction
        order = np.array([0, 1, 2, 3, 4, 5]) if s.get("near_side", "L") == "L" else np.array([1, 0, 3, 2, 5, 4])
        xs = np.full(6, float(s.get("walking_x_sign", 1) or 1))
    else:                                # anatomical order, x outward
        order, out = np.arange(6), 1.0 if s.get("left_hip_in_image", "right") == "right" else -1.0
        xs = np.array([out, -out] * 3)
    bias_m, bias_sd = np.array(pr["bias"]["mean"]), np.array(pr["bias"]["sd"])
    sig, tau, rho30 = np.array(pr["ar1"]["sigma"]), np.array(pr["ar1"]["tau_s"], float), np.array(pr["ar1"]["rho30"], float)
    noise = np.zeros((n, 6, 2))
    for m in range(6):
        for a in range(2):
            rho = np.exp(-(1.0 / fps) / tau[m, a]) if np.isfinite(tau[m, a]) else max(rho30[m, a], 0.0) ** (30.0 / fps)
            bias = rng.normal(bias_m[m, a], bias_sd[m, a])
            e = np.empty(n)
            e[0] = rng.normal(0, sig[m, a])
            step = rng.normal(0, sig[m, a] * np.sqrt(max(1 - rho * rho, 0.0)), n)
            for k in range(1, n):
                e[k] = rho * e[k - 1] + step[k]
            noise[:, m, a] = bias + e
    for m in range(6):
        P[:, order[m], 0] += noise[:, m, 0] * xs[m] * sc
        P[:, order[m], 1] += noise[:, m, 1] * sc
    dur = float(t[-1] - t[0]) + 1.0 / fps
    for (a, b), name in zip(((0, 1), (2, 3), (4, 5)), ("hip", "knee", "ankle")):
        sw = pr["swaps"][name]
        if not sw["durations_s"] or sw["onset_rate_per_s"] <= 0:
            continue
        for _ in range(rng.poisson(sw["onset_rate_per_s"] * dur)):
            s0 = rng.uniform(t[0], t[0] + dur)
            sl = (t >= s0) & (t < s0 + sw["durations_s"][int(rng.integers(0, len(sw["durations_s"])))])
            if sl.any():
                P[np.ix_(sl, [a, b])] = P[np.ix_(sl, [b, a])]
                M[np.ix_(sl, [a, b])] = M[np.ix_(sl, [b, a])]
    ms = pr["missing"]
    if ms["episodes"] and ms["onset_rate_per_s"] > 0:
        for _ in range(rng.poisson(ms["onset_rate_per_s"] * dur)):
            pattern, length = ms["episodes"][int(rng.integers(0, len(ms["episodes"])))]
            s0 = rng.uniform(t[0], t[0] + dur)
            sl = (t >= s0) & (t < s0 + length)
            for m in range(6):
                if pattern[m]:
                    M[sl, order[m]] = False
    P[~M] = np.nan
    P = P.astype(np.float32)
    M &= np.isfinite(P).all(-1)
    P[~M] = np.nan
    return dict(d, P=P, M=M)


# ================================================================================================= augmentation
def _crop(d, idx):
    """Frames ``idx`` of a raw sequence; labels and valid intervals restricted to the new time range."""
    t = np.asarray(d["t"])[idx].astype(np.float64)
    ta, tb = float(t[0]), float(t[-1])
    ok = (d["event_t"] >= ta - 1e-9) & (d["event_t"] <= tb + 1e-9)
    g = np.asarray(d["valid_intervals"], float).reshape(-1, 2)
    g = np.c_[np.maximum(g[:, 0], ta), np.minimum(g[:, 1], tb)]
    return dict(d, t=t, P=np.asarray(d["P"])[idx], M=np.asarray(d["M"])[idx], event_side=d["event_side"][ok],
                event_type=d["event_type"][ok], event_t=d["event_t"][ok], valid_intervals=g[g[:, 1] > g[:, 0]])


def augment(d, rng, fps_options=(25.0, 30.0), time_scale=(0.75, 1.25)):
    """One augmented, pre-processed training sample of a raw sequence; returns (sequence, record of the draws)."""
    k = float(rng.uniform(*time_scale))
    t0 = float(d["t"][0])
    d = dict(d, t=t0 + (np.asarray(d["t"], float) - t0) * k, event_t=t0 + (np.asarray(d["event_t"], float) - t0) * k,
             valid_intervals=t0 + (np.asarray(d["valid_intervals"], float) - t0) * k)
    fps = float(rng.choice(fps_options))
    phase = float(rng.uniform(0.0, 1.0 / fps))
    t = d["t"]
    if t[-1] - t[0] <= phase:
        raise ValueError("sequence shorter than the frame phase")
    target = t[0] + phase + np.arange(0, int(np.floor((t[-1] - t[0] - phase) * fps + 1e-9)) + 1) / fps
    j = np.clip(np.searchsorted(t, target), 1, len(t) - 1)
    d = _crop(d, np.unique(np.where(np.abs(t[j - 1] - target) <= np.abs(t[j] - target), j - 1, j)))
    scale = np.nanmedian(leg_length(np.asarray(d["P"], float), d["M"]))
    if np.isfinite(scale):            # 1 % of the person scale, before filtering as in testing
        P = np.asarray(d["P"], np.float32) + rng.normal(0.0, 0.01 * scale, size=np.shape(d["P"])).astype(np.float32)
        P[~d["M"]] = np.nan
        d = dict(d, P=P)
    t, M = d["t"], np.array(d["M"], copy=True)
    for j in range(M.shape[1]):       # Poisson drop-outs of 0.04-0.30 s (0.1 per second and keypoint)
        for _ in range(rng.poisson(0.1 * (t[-1] - t[0]))):
            a = rng.uniform(t[0], t[-1])
            M[(t >= a) & (t <= a + rng.uniform(0.04, 0.30)), j] = False
    P = np.array(d["P"], copy=True)
    P[~M] = np.nan
    d = dict(d, P=P, M=M)
    extra = float(rng.uniform(3.0, 8.0)) if d["meta"].get("dataset") != "dualsystem" and rng.uniform() < 0.5 else None
    dp = preprocess(d, extra_filter_hz=extra)
    mirror = bool(rng.uniform() < 0.5)
    if mirror:
        o = [1, 0, 3, 2, 5, 4]
        P, V = dp["P"][:, o].copy(), dp["V"][:, o].copy()
        P[..., 0], V[..., 0] = -P[..., 0], -V[..., 0]
        side = dp["event_side"]
        dp = dict(dp, P=P, V=V, M=dp["M"][:, o].copy(),
                  event_side=np.where(side == "L", "R", "L").astype("U1") if len(side) else side.copy())
    gain = None
    if dp["meta"]["view"] in ("front", "rear") and rng.uniform() < 0.5:
        g0, g1 = (float(np.exp(rng.uniform(np.log(0.5), np.log(2.0)))) for _ in range(2))
        t = dp["t"]
        g = g0 + (g1 - g0) * (t - t[0]) / max(t[-1] - t[0], 1e-9)
        P, both = np.array(dp["P"], np.float64, copy=True), dp["M"][:, 4] & dp["M"][:, 5]
        mid = 0.5 * (P[:, 4, 1] + P[:, 5, 1])
        for j in (4, 5):
            P[both, j, 1] = mid[both] + g[both] * (P[both, j, 1] - mid[both])
        P = P.astype(np.float32)
        dp = dict(dp, P=P, V=velocity(P.astype(np.float64), dp["M"], t).astype(np.float32))
        gain = (g0, g1)
    if dp["meta"].get("camera_height_m") is not None:
        rng.uniform(-0.1, 0.1)        # height jitter of the original chain (redrawn later at batch assembly)
    return dp, dict(time_scale=k, fps=fps, extra_filter_hz=extra, mirror=mirror, gain=gain)


def targets(t, side, etype, et, sigma_s):
    Y = np.zeros((len(t), 4), np.float32)
    for h, (sd, tp) in enumerate(HEADS):
        e = et[(side == sd) & (etype == tp)]
        if len(e):
            dd = (np.asarray(t, float)[:, None] - e[None, :]) / sigma_s
            Y[:, h] = np.exp(-0.5 * np.min(dd * dd, axis=1))
    return Y


def interval_mask(t, intervals, margin=0.1):
    t = np.asarray(t, float)
    m = np.zeros(len(t), bool)
    for lo, hi in np.asarray(intervals, float).reshape(-1, 2):
        m |= (t >= lo + margin - 1e-9) & (t <= hi - margin + 1e-9)
    return m


def loss_mask(t, intervals, margin=0.1):
    t = np.asarray(t, float)
    return (t >= t[0] + margin - 1e-9) & (t <= t[-1] - margin + 1e-9) & interval_mask(t, intervals, margin)


def make_sample(d, kind, height_m, rng, noise_model=None):
    """One bank sample of a training sequence: (X, W, (side, event, time from the first output frame), record).

    "window" (Kuopio trial): the whole trial is augmented; no padding, loss where the full receptive field is inside
    (output length T - 20). "section" (long sequences): a time scale k and a final length of 2-6 s are drawn, a raw
    section of L / k s is augmented as a whole and padded with 10 edge samples at both ends (output length T), so its
    edges behave like clip edges in testing; loss at least 100 ms inside the section and the valid intervals; labels
    of the parent sequence up to 0.5 s outside the section are used."""
    if noise_model is not None:
        d = apply_noise(d, noise_model, rng)
    virtual = d["meta"].get("skeleton") == "virtual" or int(d["meta"].get("is_real", 1)) == 0
    fps_options = (1000.0,) if virtual else (25.0, 30.0)      # virtual sequences are already at 25/30 fps
    if kind == "window":
        dp, rec = augment(d, rng, fps_options)
        side, etype, et = dp["event_side"], dp["event_type"], np.asarray(dp["event_t"], float)
    else:
        t = np.asarray(d["t"], float)
        k = float(rng.uniform(0.75, 1.25))
        final = k * float(t[-1] - t[0])
        L = (final if final <= 2.0 else float(rng.uniform(2.0, min(6.0, final)))) / k
        a = float(rng.uniform(t[0], t[-1] - L)) if t[-1] - L > t[0] else float(t[0])
        x = _crop(d, np.flatnonzero((t >= a - 1e-9) & (t <= a + L + 1e-9)))
        dp, rec = augment(x, rng, fps_options, time_scale=(k, k))
        t0x, t1x = float(x["t"][0]), float(x["t"][-1])
        et = np.asarray(d["event_t"], float)
        s = (et >= t0x - 0.5) & (et <= t1x + 0.5)
        side, etype, et = d["event_side"][s], d["event_type"][s], t0x + (et[s] - t0x) * k
        if rec["mirror"]:
            side = np.where(side == "L", "R", "L")
    t = dp["t"]
    X = input_matrix(dp, d["meta"]["view"], height_m, d["meta"]["treadmill"])
    if kind == "window":
        if len(t) <= 2 * HALF:
            return X, np.zeros(0, np.float32), None, rec
        return X, interval_mask(t, dp["valid_intervals"])[HALF:-HALF].astype(np.float32), (side, etype, et - t[HALF]), rec
    X = np.concatenate([np.repeat(X[:1], HALF, 0), X, np.repeat(X[-1:], HALF, 0)])
    return X, loss_mask(t, dp["valid_intervals"]).astype(np.float32), (side, etype, et - t[0]), rec


# ================================================================================================= units
def training_sequence(path):
    """Training view of a stored sequence: kinematic labels only; whole range valid if no intervals are stored."""
    d = load_sequence(path)
    keep = np.ones(len(d["event_t"]), bool) if "event_source" not in d else d["event_source"] == "zeni"
    out = dict(t=d["t"], P=d["P"], M=d["M"], event_side=d["event_side"][keep], event_type=d["event_type"][keep],
               event_t=np.asarray(d["event_t"], float)[keep], meta=d["meta"],
               valid_intervals=d.get("valid_intervals", np.array([[d["t"][0], d["t"][-1]]], float)))
    return out


def unit_row(path, d, sigma_ms=RECIPE["sigma_ms"]):
    m = d["meta"]
    real = int(m.get("is_real", 1))
    set_ = m["dataset"].replace("virtual_", "")
    kind = "window" if m["dataset"] == "kuopio" else "section"
    h = float(m["camera_height_m"]) if m.get("camera_height_m") is not None else HEIGHT[set_]
    tg = grid(np.asarray(d["t"], float))
    Y = targets(tg, d["event_side"], d["event_type"], np.asarray(d["event_t"], float), sigma_ms / 1000.0)
    if kind == "window":
        W = interval_mask(tg, d["valid_intervals"])
        W[:HALF], W[len(W) - HALF:] = False, False
    else:
        W = loss_mask(tg, d["valid_intervals"])
    return dict(dataset=m["dataset"], set=set_, person=str(m["person"]), person_key=f"{set_}/{m['person']}",
                trial=str(m["trial"]), camera=str(m["camera"]), view=m["view"], is_real=real, kind=kind,
                base_height_m=h, file=os.path.basename(path), path=path,
                cell=f"{set_}|{m['view']}|{'real' if real else 'virtual'}",
                pos_sum=float((W.astype(float)[:, None] * Y).sum()), pos_n=float(W.astype(float).sum() * 4))


BLOCK = {"kuopio": 0, "dualsystem": 1, "virtual_kuopio": 2, "virtual_dualsystem": 3, "virtual_fukuchi": 4,
         "virtual_schreiber": 5, "virtual_vancriekinge": 6}


def build_units(real_paths, virtual_paths=()):
    """Unit table in the canonical order (part of the recipe): real Kuopio, real DualSystem (side before frontal),
    virtual Kuopio, DualSystem, Fukuchi, Schreiber, Van Criekinge; then person and file name. Invalid virtual trials
    (meta.invalid) are skipped."""
    rows = [unit_row(p, training_sequence(p)) for p in real_paths]
    for p in virtual_paths:
        d = training_sequence(p)
        if not int(d["meta"].get("invalid", 0) or 0):
            rows.append(unit_row(p, d))
    key = lambda r: (BLOCK.get(r["dataset"], len(BLOCK)), r["dataset"] if r["dataset"] not in BLOCK else "",  # noqa: E731
                     (0 if r["view"] == "side" else 1) if (r["is_real"] and r["dataset"] == "dualsystem") else 0,
                     r["person"], r["file"])
    return pd.DataFrame(sorted(rows, key=key))


def unit_mask(units, model="T2"):
    """T2: every real unit + frontal/rear virtual units of Kuopio and DualSystem; T2-G adds the frontal/rear virtual
    units of Fukuchi, Schreiber and Van Criekinge."""
    new = units["set"].isin(NEW_SETS).to_numpy() if model == "T2-G" else np.zeros(len(units), bool)
    real = (units["is_real"] == 1).to_numpy()
    front_rear = units["view"].isin(["front", "rear"]).to_numpy()
    old = ~units["set"].isin(NEW_SETS).to_numpy()
    return real | (~real & front_rear & (old | new))


def pos_weight(units, idx):
    acc = {}
    for i in idx:
        a = acc.setdefault(units["cell"].iat[int(i)], [0.0, 0.0])
        a[0] += float(units["pos_sum"].iat[int(i)])
        a[1] += float(units["pos_n"].iat[int(i)])
    f = float(np.mean([a / b for a, b in acc.values() if b > 0]))
    return (1.0 - f) / f, f


class Sampler:
    """Balanced draws: cells equal (ordered by set, view rear/front/side, real before virtual; the cell order decides
    which cells receive remainder draws), persons equal within a cell, units equal within a person."""

    def __init__(self, cells, persons):
        self.tree = {}
        for i, (c, p) in enumerate(zip(cells, persons)):
            self.tree.setdefault(c, {}).setdefault(p, []).append(i)
        self.cells = sorted(self.tree, key=lambda c: (c.split("|")[0], VIEW_RANK[c.split("|")[1]], c.split("|")[2] != "real"))

    def draw(self, n, rng):
        counts = np.full(len(self.cells), n // len(self.cells))
        if n % len(self.cells):
            counts[rng.choice(len(self.cells), n % len(self.cells), replace=False)] += 1
        out = []
        for c, k in zip(self.cells, counts):
            persons = sorted(self.tree[c])
            for _ in range(int(k)):
                units = self.tree[c][persons[int(rng.integers(len(persons)))]]
                out.append(units[int(rng.integers(len(units)))])
        out = np.asarray(out)
        rng.shuffle(out)
        return out


# ================================================================================================= sample bank
_W = {}


def _init_worker(units, noise_path):
    _W.update(units=units, noise=load_noise_model(noise_path), cache={})
    np.seterr(all="ignore")


def _bank_task(task):
    i, seed = task
    u, rng, err = _W["units"][i], np.random.default_rng(seed), None
    if i not in _W["cache"]:
        if len(_W["cache"]) > 96:
            _W["cache"].pop(next(iter(_W["cache"])))
        _W["cache"][i] = training_sequence(u["path"])
    for _ in range(3):                # three attempts with the same generator
        try:
            X, W, ev, rec = make_sample(_W["cache"][i], u["kind"], u["h"], rng, _W["noise"] if u["noise"] else None)
            if ev is not None and W.sum() > 0:
                return i, X.astype(np.float16), (W > 0).astype(np.uint8), ev, None
            err = "no frame enters the loss"
        except Exception as e:  # noqa: BLE001
            err = repr(e)
    return i, None, None, None, err


def generate_bank(units, folder, n_per_cell=16000, seed=20261128, mask=None, workers=4, noise_path=NOISE_MODEL):
    """Sample bank in a new folder (X.f16, W.u8, index.csv, events.npz). Units are drawn by the balanced sampler with
    ``default_rng([seed, 777])``; sample j uses ``default_rng([seed, 777, j])``. T2 bank: all units, seed 20261128;
    T2-G: a second bank of the frontal/rear units of the new sets, seed 20261129."""
    os.makedirs(folder, exist_ok=False)
    idx = np.arange(len(units)) if mask is None else np.flatnonzero(mask)
    sampler = Sampler(units["cell"].to_numpy()[idx], units["person_key"].to_numpy()[idx])
    sel = idx[sampler.draw(int(n_per_cell) * len(sampler.cells), np.random.default_rng([int(seed), 777]))]
    tasks = [(int(u), [int(seed), 777, j]) for j, u in enumerate(sel)]
    info = [dict(kind=r.kind, h=float(r.base_height_m), path=r.path, noise=not r.is_real) for r in units.itertuples()]
    rows, ev_rows, xo, wo, errors, t0 = [], [], 0, 0, 0, time.time()
    with open(os.path.join(folder, "X.f16"), "xb") as fx, open(os.path.join(folder, "W.u8"), "xb") as fw, \
            mp.get_context("spawn").Pool(int(workers), _init_worker, (info, noise_path)) as pool:
        for j, (i, X, W, ev, err) in enumerate(pool.imap(_bank_task, tasks, chunksize=16)):
            if err is not None:
                errors += 1
                continue
            fx.write(X.tobytes())
            fw.write(W.tobytes())
            u = units.iloc[i]
            n = len(rows)
            rows.append(dict(sample=n, unit=i, dataset=u.dataset, file=u.file, person_key=u.person_key, cell=u.cell,
                             is_real=int(u.is_real), x_start=xo, x_length=len(X), w_start=wo, w_length=len(W)))
            xo, wo = xo + len(X), wo + len(W)
            ev_rows += [(n, HEADS.index((str(a), str(b))), float(c)) for a, b, c in zip(*ev)]
            if (j + 1) % 5000 == 0:
                print(f"  {j + 1}/{len(tasks)} samples, {time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(folder, "index.csv"), index=False)
    e = np.array(ev_rows, float).reshape(-1, 3)
    np.savez_compressed(os.path.join(folder, "events.npz"), sample=e[:, 0].astype(np.int64), head=e[:, 1].astype(np.int8),
                        t=e[:, 2])
    print(f"bank {folder}: {len(rows)} samples, {errors} not generated, {time.time() - t0:.0f} s")


def load_banks(folders):
    """One or more banks under one index (the T2-G training uses the T2 bank first, then the new-set bank)."""
    parts, index = [], []
    for k, folder in enumerate(folders):
        D = pd.read_csv(os.path.join(folder, "index.csv"), dtype={"person_key": str, "file": str})
        z = np.load(os.path.join(folder, "events.npz"))
        o = np.argsort(z["sample"], kind="stable")
        s, h, t = z["sample"][o], z["head"][o], z["t"][o]
        lo, hi = np.searchsorted(s, np.arange(len(D)), "left"), np.searchsorted(s, np.arange(len(D)), "right")
        parts.append(dict(X=np.memmap(os.path.join(folder, "X.f16"), np.float16, "r").reshape(-1, 35),
                          W=np.memmap(os.path.join(folder, "W.u8"), np.uint8, "r"),
                          pos=D[["x_start", "x_length", "w_start", "w_length", "is_real"]].to_numpy(np.int64),
                          events=[(h[a:b], t[a:b]) for a, b in zip(lo, hi)]))
        index.append(D.assign(_bank=k, _local=np.arange(len(D))))
    index = pd.concat(index, ignore_index=True)
    return dict(parts=parts, index=index, where=index[["_bank", "_local"]].to_numpy(np.int64))


def bank_sample(bank, j, sigma_s, rng):
    """(X, Y, W) of bank sample j; the camera height of real samples is jittered by U(-0.1, 0.1) m."""
    k, local = bank["where"][j]
    b = bank["parts"][k]
    xs, xl, ws, wl, real = b["pos"][local]
    X = np.array(b["X"][xs:xs + xl], np.float32)
    if real == 1:
        X[:, 33] += float(rng.uniform(-0.1, 0.1))
    W = np.asarray(b["W"][ws:ws + wl], np.float32)
    Y = np.zeros((len(W), 4), np.float32)
    heads, times = b["events"][local]
    tc = 0.02 * np.arange(len(W))
    for h in range(4):
        e = times[heads == h]
        if len(e):
            dd = (tc[:, None] - e[None, :]) / sigma_s
            Y[:, h] = np.exp(-0.5 * np.min(dd * dd, axis=1))
    return X, Y, W


def collate(samples):
    """Right zero padding to the longest sample; padded frames have W = 0."""
    L = max(len(x) for x, _, _ in samples)
    Xb = np.zeros((len(samples), L, 35), np.float32)
    Yb = np.zeros((len(samples), L - 2 * HALF, 4), np.float32)
    Wb = np.zeros((len(samples), L - 2 * HALF), np.float32)
    for i, (X, Y, W) in enumerate(samples):
        Xb[i, :len(X)], Yb[i, :len(Y)], Wb[i, :len(W)] = X, Y, W
    return Xb, Yb, Wb


# ================================================================================================= training
def train(units, bank, seed, model="T2", recipe=None, threads=4, log=print):
    """Train one seed. Returns dict(model, history, pos_weight, positive_fraction, n_units)."""
    import torch
    import torch.nn.functional as F
    a = dict(RECIPE, **(recipe or {}))
    torch.set_num_threads(int(threads))
    torch.manual_seed(int(seed))
    mask = unit_mask(units, model)
    idx = np.flatnonzero(mask)
    allowed = set(zip(units["dataset"][mask], units["file"][mask]))
    bi = bank["index"]
    bidx = np.flatnonzero([k in allowed for k in zip(bi["dataset"], bi["file"])])
    sampler = Sampler(bi["cell"].to_numpy()[bidx], bi["person_key"].to_numpy()[bidx])
    if sampler.cells != Sampler(units["cell"].to_numpy()[idx], units["person_key"].to_numpy()[idx]).cells:
        raise ValueError("the bank cells differ from the training cells")
    pw, f = pos_weight(units, idx)
    net = T2(a["width"], a["dropout"])
    opt = torch.optim.AdamW(net.parameters(), lr=a["lr"], weight_decay=a["weight_decay"])
    pwt = torch.full((4,), float(pw))
    log(f"{model} seed {seed}: {n_parameters(net)} parameters, {len(idx)} units, cells {sampler.cells}, "
        f"pos_weight {pw:.4f}")
    history = []
    for epoch in range(1, int(a["epochs"]) + 1):
        net.train()
        t0, losses = time.time(), []
        sel = bidx[sampler.draw(a["batches_per_epoch"] * a["batch_size"], np.random.default_rng([int(seed), epoch]))]
        rj = np.random.default_rng([int(seed), epoch, 1])
        for b0 in range(0, len(sel), a["batch_size"]):
            Xb, Yb, Wb = (torch.from_numpy(v) for v in collate([bank_sample(bank, int(j), a["sigma_ms"] / 1000.0, rj)
                                                                  for j in sel[b0:b0 + a["batch_size"]]]))
            per_frame = F.binary_cross_entropy_with_logits(net(Xb), Yb, pos_weight=pwt, reduction="none").mean(-1)
            n = Wb.sum(1)
            ok = n > 0
            if ok.any():
                loss = ((per_frame * Wb).sum(1)[ok] / n[ok]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                losses.append(float(loss.detach()))
        history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)) if losses else np.nan,
                            duration_s=time.time() - t0))
        log(f"  epoch {epoch}: loss {history[-1]['train_loss']:.6f} ({history[-1]['duration_s']:.1f} s)")
    net.eval()
    return dict(model=net, history=history, pos_weight=float(pw), positive_fraction=f, n_units=int(len(idx)))


def save(result, path, model, seed, recipe=None):
    a = dict(RECIPE, **(recipe or {}))
    save_model(result["model"], path, info=dict(model=model, seed=int(seed), threshold=0.2, **a,
                                                pos_weight=result["pos_weight"],
                                                positive_fraction=result["positive_fraction"],
                                                n_training_units=result["n_units"]))
