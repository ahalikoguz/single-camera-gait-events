"""T0-k: calibrated geometric event rule (no learned weights; frozen constants per camera layout and view).

Input: a pre-processed sequence (:func:`gaitevents.preprocess.preprocess`: hip-centered, divided by the person scale,
y down). Signals, with s = +1 for frontal and -1 for rear views:

* side view: a_L, a_R = (x_ankle - x_mid_hip) * d, d = walking direction (+1 / -1); IC = peak, FC = trough.
* front / rear: SINGLE_L, SINGLE_R = y_ankle - y_mid_hip; DIFF = y_left_ankle - y_right_ankle.
  IC_L = peak of s*SINGLE_L (or peak of s*DIFF), IC_R = peak of s*SINGLE_R (or trough of s*DIFF),
  FC_L = trough of s*SINGLE_L (or trough of s*DIFF), FC_R = trough of s*SINGLE_R (or peak of s*DIFF).

Extrema are searched in every gap-free run of at least 5 samples: 10 edge-value samples are padded at both ends
(padding and the first and last real sample are never extrema), an extremum needs a rise and fall of at least the
hysteresis h (person-scale units) on both sides, extrema of the same kind closer than 0.5 s keep the more extreme one,
and times are refined by a three-point parabola (at most +-0.5 sample).

Walking direction (side view): the knee lies on the walking side of the hip-ankle line; d is the sign of the
majority of its perpendicular deviations. On overground clips the slope of the mid-hip x position (>= 0.25 leg
lengths per second) is a second check; a conflict sets the direction warning.

Offset: corrected time = raw time - shift, with shift = a (constant) or a + b * T, T = stride time from the clip's own
ICs (median same-foot IC interval within 0.6-2.5 s, else twice the median opposite-foot interval within 0.3-1.25 s,
else the layout's default stride).
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import CONFIGS
from .preprocess import as_bool

LAYOUTS_PATH = os.path.join(CONFIGS, "t0k_layouts.json")
PAD = 10
MIN_SEGMENT = 5
MIN_INTERVAL_S = 0.5
TRANSLATION_THRESHOLD = 0.25
SAME_FOOT_S = (0.6, 2.5)
OPPOSITE_FOOT_S = (0.3, 1.25)
COLUMNS = ["side", "event", "time_s"]


def candidates(view):
    """{(event, side, signal): (base signal, +1 peak / -1 trough)}."""
    if view == "side":
        return {("IC", "L", "ANKLE"): ("a_L", 1), ("IC", "R", "ANKLE"): ("a_R", 1),
                ("FC", "L", "ANKLE"): ("a_L", -1), ("FC", "R", "ANKLE"): ("a_R", -1)}
    s = 1 if view == "front" else -1
    return {("IC", "L", "SINGLE"): ("single_L", s), ("IC", "R", "SINGLE"): ("single_R", s),
            ("IC", "L", "DIFF"): ("diff", s), ("IC", "R", "DIFF"): ("diff", -s),
            ("FC", "L", "SINGLE"): ("single_L", -s), ("FC", "R", "SINGLE"): ("single_R", -s),
            ("FC", "L", "DIFF"): ("diff", -s), ("FC", "R", "DIFF"): ("diff", s)}


def base_signals(dp, view, d=0):
    P = np.asarray(dp["P"], float)
    if view == "side":
        return {"a_L": P[:, 4, 0] * d, "a_R": P[:, 5, 0] * d}
    return {"single_L": P[:, 4, 1].copy(), "single_R": P[:, 5, 1].copy(), "diff": P[:, 4, 1] - P[:, 5, 1]}


def walking_direction(dp, treadmill=0):
    """(d, warning): d = +1 toward +x, -1 toward -x, 0 undecided; warning = knee and translation rules disagree."""
    P = np.asarray(dp["P"], float)
    M = np.asarray(dp["M"], bool)
    devs = []
    for kh, kk, ka in ((0, 2, 4), (1, 3, 5)):
        ok = M[:, kh] & M[:, kk] & M[:, ka]
        u = P[ok, ka] - P[ok, kh]
        w = P[ok, kk] - P[ok, kh]
        with np.errstate(invalid="ignore", divide="ignore"):
            dev = -(u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]) / np.hypot(u[:, 0], u[:, 1])
        devs.append(dev[(u[:, 1] > 0) & np.isfinite(dev)])
    dev = np.concatenate(devs)
    dev = dev[np.abs(dev) > 0.0]
    frac = float(np.mean(dev > 0)) if dev.size else 0.5
    d_knee = 1 if frac > 0.5 else (-1 if frac < 0.5 else 0)
    d_tr = None
    t = np.asarray(dp["t"], float)
    if not as_bool(treadmill) and dp.get("center") is not None and dp.get("scale") is not None:
        c = np.asarray(dp["center"], float)
        s = np.asarray(dp["scale"], float)
        ok = np.isfinite(c[:, 0]) & np.isfinite(s) & (s > 0)
        if ok.sum() >= 5 and np.ptp(t[ok]) > 0:
            slope = float(np.polyfit(t[ok], c[ok, 0], 1)[0] / np.median(s[ok]))
            d_tr = int(np.sign(slope)) if abs(slope) >= TRANSLATION_THRESHOLD else 0
    warning = bool(d_tr not in (None, 0) and d_knee != 0 and d_tr != d_knee)
    d = d_knee if d_knee != 0 else (d_tr if d_tr not in (None, 0) else 0)
    return int(d), warning


def _zigzag(y, h):
    """Alternating extrema confirmed by a change of at least h, plus the last unconfirmed candidate."""
    confirmed, i_max, i_min, mode, cand = [], 0, 0, 0, 0
    for i in range(1, len(y)):
        v = y[i]
        if mode == 0:
            if v > y[i_max]:
                i_max = i
            if v < y[i_min]:
                i_min = i
            if v - y[i_min] >= h:
                confirmed.append((i_min, -1))
                mode, cand = 1, i_min + int(np.argmax(y[i_min:i + 1]))
            elif y[i_max] - v >= h:
                confirmed.append((i_max, 1))
                mode, cand = -1, i_max + int(np.argmin(y[i_max:i + 1]))
        elif mode == 1:
            if v > y[cand]:
                cand = i
            elif y[cand] - v >= h:
                confirmed.append((cand, 1))
                mode, cand = -1, i
        else:
            if v < y[cand]:
                cand = i
            elif v - y[cand] >= h:
                confirmed.append((cand, -1))
                mode, cand = 1, i
    return confirmed + ([(cand, mode)] if mode != 0 else [])


def parabolic_offset(y, i):
    a, b, c = float(y[i - 1]), float(y[i]), float(y[i + 1])
    p = a - 2.0 * b + c
    return 0.0 if (p == 0.0 or not np.isfinite(p)) else float(np.clip(0.5 * (a - c) / p, -0.5, 0.5))


def extrema(y, t, h):
    """[(time, +1 peak / -1 trough, value)] of a signal (NaN = missing) with hysteresis h > 0."""
    y = np.asarray(y, float)
    t = np.asarray(t, float)
    out = []
    for a, b in runs_of_finite(y):
        ys, ts, n = y[a:b], t[a:b], b - a
        dt = float(np.median(np.diff(ts)))
        yp = np.r_[np.full(PAD, ys[0]), ys, np.full(PAD, ys[-1])]
        items = _zigzag(yp, h) if len(yp) >= 3 else []
        if not items:
            continue
        val = yp[[i for i, _ in items]]
        step = np.abs(np.diff(val))
        before = np.r_[abs(val[0] - yp[0]), step]
        after = np.r_[step, abs(val[-1] - yp[-1])]
        for k, (i, kind) in enumerate(items):
            if i <= PAD or i >= PAD + n - 1 or before[k] < h or after[k] < h:
                continue
            out.append((ts[0] + (i - PAD + parabolic_offset(yp, i)) * dt, kind, val[k]))
    return out


def runs_of_finite(y, min_len=MIN_SEGMENT):
    d = np.diff(np.r_[0, np.isfinite(y).astype(np.int8), 0])
    return [(int(a), int(b)) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if b - a >= min_len]


def keep_apart(ev, min_s=MIN_INTERVAL_S):
    """Among extrema of the same kind closer than ``min_s``, keep the more extreme; result sorted by time."""
    if not ev:
        return ev
    tt, kk, vv = (np.array([e[j] for e in ev]) for j in range(3))
    keep = np.zeros(len(ev), bool)
    for u in (1, -1):
        ii = np.flatnonzero(kk == u)
        ti, taken = tt[ii], []
        for k in np.argsort(-(vv[ii] * u), kind="mergesort"):
            if all(abs(ti[k] - ti[j]) >= min_s - 1e-9 for j in taken):
                taken.append(k)
        keep[ii[np.array(taken, int)]] = True
    sel = np.flatnonzero(keep)
    return [ev[i] for i in sel[np.argsort(tt[sel], kind="mergesort")]]


def stride_time(ic_left, ic_right):
    """Stride time (s) from the rule's own ICs, or NaN."""
    ic_left, ic_right = np.sort(np.asarray(ic_left, float)), np.sort(np.asarray(ic_right, float))
    same = []
    for x in (ic_left, ic_right):
        d = np.diff(x)
        same.extend(d[(d >= SAME_FOOT_S[0]) & (d <= SAME_FOOT_S[1])].tolist())
    if same:
        return float(np.median(same))
    both = sorted([(v, 0) for v in ic_left] + [(v, 1) for v in ic_right])
    d = [b[0] - a[0] for a, b in zip(both, both[1:]) if a[1] != b[1]]
    d = [x for x in d if OPPOSITE_FOOT_S[0] <= x <= OPPOSITE_FOOT_S[1]]
    return 2.0 * float(np.median(d)) if d else float("nan")


def shift_ms(model, stride_s=float("nan")):
    if model is None or model["type"] == "none":
        return 0.0
    if model["type"] == "constant":
        return float(model["a_ms"])
    T = float(stride_s) if np.isfinite(stride_s) else float(model["default_stride_s"])
    return float(model["a_ms"]) + float(model["b_ms_per_s"]) * T


def detect(dp, layout, view, treadmill=None, start=None, end=None, shift=True, direction=None):
    """T0-k events of one pre-processed clip with the frozen settings of ``layout`` (a name or a layout dict).

    Returns (DataFrame side, event, time_s sorted by time, info dict). Events outside [start, end] (default: the
    first and last raw time stamp) are dropped.
    ``shift=False`` gives the uncalibrated rule (T0); ``direction`` = precomputed (d, warning) for side views.
    """
    lay = get_layout(layout) if isinstance(layout, str) else layout
    if view not in lay["views"]:
        raise ValueError(f"layout has no {view!r} view (views: {sorted(lay['views'])})")
    treadmill = lay["treadmill"] if treadmill is None else int(as_bool(treadmill))
    if treadmill != lay["treadmill"]:
        raise ValueError("treadmill flag of the recording differs from the layout")
    settings = lay["views"][view]
    t = np.asarray(dp["t"], float)
    d, warning = (walking_direction(dp, treadmill) if direction is None else direction) if view == "side" else (0, False)
    rows, cache = [], {}
    if not (view == "side" and d == 0):
        sig = base_signals(dp, view, d)
        for event in ("IC", "FC"):
            name, h = settings[event][0], float(settings[event][1])
            for side in ("L", "R"):
                base, kind = candidates(view)[(event, side, name)]
                if (base, h) not in cache:
                    cache[(base, h)] = keep_apart(extrema(sig[base], t, h))
                rows += [(side, event, e[0]) for e in cache[(base, h)] if e[1] == kind]
    ev = pd.DataFrame(rows, columns=["side", "event", "raw_time_s"])
    T = stride_time(ev.loc[(ev.event == "IC") & (ev.side == "L"), "raw_time_s"].to_numpy(float),
                    ev.loc[(ev.event == "IC") & (ev.side == "R"), "raw_time_s"].to_numpy(float))
    k = np.zeros(len(ev))
    for event in ("IC", "FC"):
        k[(ev["event"] == event).to_numpy()] = shift_ms(settings[event][2], T) if shift else 0.0
    ev["time_s"] = ev["raw_time_s"].astype(float) - k / 1000.0
    span = dp.get("span", (t[0], t[-1]))
    lo = span[0] if start is None else float(start)
    hi = span[1] if end is None else float(end)
    ev = ev[(ev["time_s"] >= lo) & (ev["time_s"] <= hi)]
    ev = ev.sort_values(["time_s", "side", "event"], kind="mergesort").reset_index(drop=True)[COLUMNS]
    return ev, dict(direction=d, direction_warning=warning, stride_s=T,
                    unstable=[e for e in settings.get("unstable", [])])


# ------------------------------------------------------------------------------------------------- layouts
_LAYOUTS = {}


def load_layouts(path=LAYOUTS_PATH):
    if path not in _LAYOUTS:
        with open(path, encoding="utf-8") as f:
            _LAYOUTS[path] = json.load(f)["layouts"]
    return _LAYOUTS[path]


def get_layout(name, path=LAYOUTS_PATH):
    lay = load_layouts(path)
    if name not in lay:
        raise KeyError(f"unknown layout {name!r}; available: {sorted(lay)}")
    return lay[name]


def nearest_layout(view, treadmill, camera_height_m, path=LAYOUTS_PATH):
    """Layout with the same view and walking surface and the nearest camera height (middle of its documented range)."""
    cand = [(abs(d["t2_camera_height_m"] - float(camera_height_m)), d["order"], name)
            for name, d in load_layouts(path).items() if d["treadmill"] == int(as_bool(treadmill)) and view in d["views"]]
    if not cand:
        raise KeyError(f"no layout for view {view}, treadmill={treadmill}")
    return min(cand)[2]


# ------------------------------------------------------------------------------------------------- calibration
def estimate_shift(offsets, stride, window_s=0.4, min_events=5, stratum_diff_ms=20.0):
    """Shift model of one view and event type from development clips, in the layout-file format.

    offsets: DataFrame with clip, person, stratum, side, ref_s (reference events outside the 100-ms edge bands and
    inside the valid intervals) and rule_s (nearest raw rule event of the same clip, side and type, NaN if none
    within +-``window_s``; see :func:`nearest_rule_events`). stride: {clip: stride time of the rule's own ICs}.
    The offset (rule - reference, ms) is summarized per person (median, >= 5 events) and then over persons. If the
    stratum offsets differ by more than 20 ms, shift = a + b * T is fitted by least squares over person x stratum
    medians (T = median stride time of the person's clips in the stratum); otherwise the shift is a constant.
    """
    f = offsets.assign(diff_ms=(offsets["rule_s"] - offsets["ref_s"]) * 1000.0).dropna(subset=["diff_ms"])

    def over_persons(g):
        m = g.groupby("person")["diff_ms"].agg(["median", "size"])
        m = m[m["size"] >= min_events]
        return float(m["median"].median()) if len(m) else np.nan

    strata = {s: over_persons(g) for s, g in f.groupby("stratum")}
    vals = [v for v in strata.values() if np.isfinite(v)]
    Ts = np.array(list(stride.values()), float)
    T_default = float(np.median(Ts[np.isfinite(Ts)])) if np.isfinite(Ts).any() else 1.1
    if len(vals) >= 2 and max(vals) - min(vals) > stratum_diff_ms:
        pts = [(np.nanmedian([stride.get(c, np.nan) for c in g["clip"].unique()]), g["diff_ms"].median())
               for _, g in f.groupby(["person", "stratum"]) if len(g) >= min_events]
        x, y = np.array(pts, float).T if pts else (np.zeros(0), np.zeros(0))
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() >= 3 and np.ptp(x[ok]) >= 0.05:
            b, a = np.polyfit(x[ok], y[ok], 1)
            return dict(type="linear", a_ms=float(a), b_ms_per_s=float(b), default_stride_s=T_default)
    a = over_persons(f)
    return dict(type="constant", a_ms=a if np.isfinite(a) else 0.0)


def nearest_rule_events(refs, rule, window_s=0.4):
    """For every reference (clip, side, event, time_s) the nearest rule event of the same clip, side and type."""
    by = ["clip", "side", "event"]
    r = refs.assign(ref_s=refs["time_s"].astype(float)).sort_values("time_s", kind="mergesort")
    a = rule[by + ["time_s"]].assign(rule_s=rule["time_s"].astype(float)).sort_values("time_s", kind="mergesort")
    for c in by:
        r[c], a[c] = r[c].astype(str), a[c].astype(str)
    return pd.merge_asof(r, a, on="time_s", by=by, direction="nearest", tolerance=window_s)
