"""Evaluation: event matching and F1, person-level paired comparison, cadence and the warning rule.

Tables (pandas):
  clips  clip, person, view, clip_start_s, clip_end_s [, valid_intervals as JSON "[[a, b], ...]"; empty = whole clip]
  refs   clip, side (L/R), event (IC/FC), time_s [, eligible]
  preds  clip, side, event, time_s

Matching, per clip, side and event type: one-to-one and order preserving (no crossing); a dynamic program first
maximizes the number of pairs and then minimizes the summed |prediction - reference|. Differences are rounded to
integer ms (after rounding to 1e-6 ms; halves away from zero) for the decision only; |difference| <= tolerance
matches.

Edge band and valid intervals. In every dataset, references and predictions less than ``edge_ms`` (default 100 ms)
from either end of a clip lie in the edge band (exactly 100 ms does not). Events outside the valid intervals of a
clip (``valid_intervals``) are treated like the band, and ``interval_margin_ms`` applies the same band inside the
limits of every valid interval. The default margin is 0 (GPJATK, KOA_KAM); references with interior observation
gaps (OpenCap, Riglet) were scored with ``interval_margin_ms=100``. References in the band are censored; predictions
there count as TP when matched to a counted reference and are otherwise ignored; an unmatched prediction within
tolerance of a censored reference is also ignored. TP = matched, FN = unmatched counted reference, FP = other
prediction; F1 = 2TP / (2TP + FP + FN).
"""
from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm

from .preprocess import as_bool, assign_view
from .rule import walking_direction

SEED = 20261127


# ------------------------------------------------------------------------------------------------- matching
def round_ms(diff_s):
    x = np.round(np.asarray(diff_s, float) * 1000.0, 6)
    return (np.sign(x) * np.floor(np.abs(x) + 0.5)).astype(np.int64)


def _ms(x):
    return np.round(np.asarray(x, float) * 1000.0, 6)


def match_events(ref_t, pred_t, tolerance_ms=50.0):
    """Indices (ref, pred) of the matched pairs and their integer-ms differences."""
    r0, p0 = np.asarray(ref_t, float).ravel(), np.asarray(pred_t, float).ravel()
    n, m = r0.size, p0.size
    tol = int(math.floor(float(tolerance_ms) + 1e-9))
    none = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64))
    if n == 0 or m == 0:
        return none
    ro, po = np.argsort(r0, kind="mergesort"), np.argsort(p0, kind="mergesort")
    d = round_ms(p0[po][None, :] - r0[ro][:, None])
    allowed = np.abs(d) <= tol
    if not allowed.any():
        return none
    w = (tol + 1) * (min(n, m) + 1) - np.abs(d)      # one pair outweighs any summed difference
    D = np.zeros((n + 1, m + 1), np.int64)
    for i in range(1, n + 1):
        A = D[i - 1].copy()
        if allowed[i - 1].any():
            cand = D[i - 1, :-1] + w[i - 1]
            A[1:] = np.where(allowed[i - 1] & (cand > A[1:]), cand, A[1:])
        np.maximum.accumulate(A, out=D[i])
    i, j, ri, pj = n, m, [], []
    while i > 0 and j > 0:
        if D[i, j] == D[i, j - 1]:
            j -= 1
        elif D[i, j] == D[i - 1, j]:
            i -= 1
        else:
            ri.append(i - 1)
            pj.append(j - 1)
            i, j = i - 1, j - 1
    ri, pj = np.array(ri[::-1], np.int64), np.array(pj[::-1], np.int64)
    return ro[ri], po[pj], d[ri, pj]


def parse_intervals(value):
    """valid_intervals cell -> (K, 2) array, or None (whole clip valid); a pair that is not finite or has
    start >= end raises ValueError."""
    if value is None or (np.ndim(value) == 0 and not isinstance(value, str) and pd.isna(value)):
        return None
    if isinstance(value, str):
        if value.strip().lower() in ("", "nan", "none", "null"):
            return None
        value = json.loads(value)
    iv = np.asarray(value, float).reshape(-1, 2)
    if not np.isfinite(iv).all() or not (iv[:, 0] < iv[:, 1]).all():
        raise ValueError(f"valid_intervals must be finite [start, end] pairs with start < end, got {iv.tolist()}")
    return iv


def _region(t, start, end, intervals, edge_ms, margin_ms):
    """0 = scored, 1 = edge band (or outside the clip), 2 = outside the valid intervals."""
    code = np.zeros(t.size, np.int8)
    code[(_ms(t - start) < edge_ms) | (_ms(end - t) < edge_ms)] = 1
    if intervals is not None:
        inside = np.zeros(t.size, bool)
        for a, b in intervals:
            inside |= (_ms(t - a) >= margin_ms) & (_ms(b - t) >= margin_ms)
        code[~inside & (code == 0)] = 2
    return code


def _events(df, name):
    missing = [c for c in ("clip", "side", "event", "time_s") if c not in df.columns]
    if missing:
        raise ValueError(f"{name} lacks columns {missing}")
    o = df.copy().reset_index(drop=True)
    o["clip"] = o["clip"].astype(str)
    o["side"] = o["side"].astype(str).str.strip().str.upper()
    o["event"] = o["event"].astype(str).str.strip().str.upper()
    o["time_s"] = pd.to_numeric(o["time_s"], errors="raise").astype(float)
    if not (o["side"].isin(["L", "R"]).all() and o["event"].isin(["IC", "FC"]).all()):
        raise ValueError(f"{name}: side must be L/R and event IC/FC")
    if not np.isfinite(o["time_s"].to_numpy()).all():
        raise ValueError(f"{name}: non-finite time_s")
    return o


def _clip_table(clips):
    """Clip table with text keys; person defaults to the clip and view to "all" when the columns are absent."""
    cl = clips.copy()
    cl["clip"] = cl["clip"].astype(str)
    cl["person"] = cl["person"].astype(str) if "person" in cl.columns else cl["clip"]
    if "view" not in cl.columns:
        cl["view"] = "all"
    return cl


def score(refs, preds, clips, tolerance_ms=50.0, edge_ms=100.0, interval_margin_ms=0.0,
          edge_predictions="count_if_matched"):
    """Counts per clip, side and event type, and the matched pairs. Every clip of ``clips`` is scored: a clip without
    predictions counts its references as FN. ``edge_predictions="ignore"`` drops predictions in the bands entirely.
    Clip limits must be finite with clip_start_s < clip_end_s (ValueError otherwise); a positive
    ``interval_margin_ms`` without any valid_intervals in the clip table has no effect and gives a warning."""
    if edge_predictions not in ("count_if_matched", "ignore"):
        raise ValueError("edge_predictions must be 'count_if_matched' or 'ignore'")
    cl = _clip_table(clips)
    if cl["clip"].duplicated().any():
        raise ValueError("duplicated clip in the clip table")
    info = {r["clip"]: (float(r["clip_start_s"]), float(r["clip_end_s"]), parse_intervals(r.get("valid_intervals")))
            for r in cl.to_dict("records")}
    bad = sorted(c for c, (s, e, _) in info.items() if not (np.isfinite(s) and np.isfinite(e) and s < e))
    if bad:
        raise ValueError(f"{len(bad)} clips lack finite limits with clip_start_s < clip_end_s, e.g. {bad[:3]}")
    if interval_margin_ms > 0 and all(iv is None for _, _, iv in info.values()):
        warnings.warn("interval_margin_ms > 0 but no clip has valid_intervals; the margin has no effect", stacklevel=2)
    refs, preds = _events(refs, "refs"), _events(preds, "preds")
    for o, name in ((refs, "refs"), (preds, "preds")):
        unknown = sorted(set(o["clip"]) - set(info))
        if unknown:
            raise ValueError(f"{name}: {len(unknown)} clips not in the clip table, e.g. {unknown[:3]}")
    ok = (np.array([as_bool(x) for x in refs["eligible"]], bool) if "eligible" in refs.columns
          else np.ones(len(refs), bool))
    rt, pt = refs["time_s"].to_numpy(), preds["time_s"].to_numpy()
    for o, t, name in ((refs, rt, "references"), (preds, pt, "predictions")):
        lim = np.array([info[c][:2] for c in o["clip"]], float).reshape(-1, 2)
        n_out = int(((t < lim[:, 0]) | (t > lim[:, 1])).sum())
        if n_out:
            warnings.warn(f"{n_out} {name} lie outside their clip limits (treated as edge band)", stacklevel=2)
    rg = refs.groupby(["clip", "side", "event"]).indices if len(refs) else {}
    pg = preds.groupby(["clip", "side", "event"]).indices if len(preds) else {}
    none = np.zeros(0, np.int64)
    rows, pairs = [], []
    for key in sorted(set(rg) | set(pg)):
        start, end, iv = info[key[0]]
        tol = float(tolerance_ms)
        ri, pi = np.asarray(rg.get(key, none)), np.asarray(pg.get(key, none))
        counted = (_region(rt[ri], start, end, iv, edge_ms, interval_margin_ms) == 0) & ok[ri]
        pcode = _region(pt[pi], start, end, iv, edge_ms, interval_margin_ms)
        cand = pcode == 0 if edge_predictions == "ignore" else np.ones(pi.size, bool)
        rc, pc, pcode_c = ri[counted], pi[cand], pcode[cand]
        a, b, dint = match_events(rt[rc], pt[pc], tol)
        rest = np.ones(pc.size, bool)
        rest[b] = False
        free = rest & (pcode_c == 0)
        censored = rt[ri[~counted]]
        near = np.zeros(pc.size, bool)
        if censored.size and free.any():
            near[free] = (np.abs(round_ms(pt[pc[free]][:, None] - censored[None, :])) <= math.floor(tol + 1e-9)).any(1)
        tp, fp = int(a.size), int((free & ~near).sum())
        rows.append(dict(clip=key[0], side=key[1], event=key[2], TP=tp, FP=fp, FN=int(counted.sum()) - tp,
                         censored=int((~counted).sum()), ignored=int(pi.size - tp - fp), n_ref=int(ri.size),
                         n_pred=int(pi.size)))
        for x, y, z in zip(rc[a], pc[b], dint):
            pairs.append(dict(clip=key[0], side=key[1], event=key[2], ref_s=rt[x], pred_s=pt[y],
                              diff_ms=(pt[y] - rt[x]) * 1000.0, diff_ms_int=int(z)))
    groups = pd.DataFrame(rows, columns=["clip", "side", "event", "TP", "FP", "FN", "censored", "ignored", "n_ref",
                                         "n_pred"])
    groups = groups.merge(cl[["clip", "person", "view"]], on="clip", how="left")
    return groups, pd.DataFrame(pairs, columns=["clip", "side", "event", "ref_s", "pred_s", "diff_ms", "diff_ms_int"])


def f1(tp, fp, fn):
    tp, den = np.asarray(tp, float), 2.0 * np.asarray(tp, float) + np.asarray(fp, float) + np.asarray(fn, float)
    out = np.full(np.shape(den), np.nan)
    np.divide(2.0 * tp, den, out=out, where=den > 0)
    return out


def person_table(groups, clips, event, views=None):
    """Person F1 of one event type: counts summed over a person's clips and both feet per view; a view without
    counted references is not evaluable (NaN); person F1 = mean over ``views`` (NaN if one is not evaluable)."""
    cl = _clip_table(clips)
    views = sorted(set(cl["view"])) if views is None else list(views)
    g = groups[groups["event"] == event]
    counts = g.groupby(["person", "view"])[["TP", "FP", "FN"]].sum()
    rows = []
    for person in sorted(set(cl["person"])):
        row, vals = dict(person=person, event=event), []
        for v in views:
            c = counts.loc[(person, v)] if (person, v) in counts.index else pd.Series(dict(TP=0, FP=0, FN=0))
            evaluable = ((cl["person"] == person) & (cl["view"] == v)).any() and c["TP"] + c["FN"] > 0
            row[f"F1_{v}"] = float(f1(c["TP"], c["FP"], c["FN"])) if evaluable else np.nan
            vals.append(row[f"F1_{v}"])
            for k in ("TP", "FP", "FN"):
                row[k] = row.get(k, 0) + int(c[k])
        row["F1"] = float(np.mean(vals)) if np.isfinite(vals).all() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------- statistics
def bootstrap_bca(values, B=10_000, seed=SEED, confidence=0.95):
    """Mean of person-level values with a BCa interval (person-clustered: each value is one person).
    Indices are drawn in one call, ``default_rng(seed).integers(0, n, (B, n))``, so the result depends on the order
    of the values (:func:`compare` sorts persons by identifier as text); acceleration from the jackknife."""
    x = np.asarray(values, float).ravel()
    if x.size < 3 or np.isnan(x).any():
        raise ValueError("at least 3 finite values required")
    n = x.size
    boot = x[np.random.default_rng(seed).integers(0, n, size=(B, n))].mean(axis=1)
    theta, jack = float(x.mean()), (x.sum() - x) / (n - 1)
    alpha = (1.0 - confidence) / 2.0
    frac = (np.sum(boot < theta) + 0.5 * np.sum(boot == theta)) / B
    if frac <= 0.0 or frac >= 1.0:
        warnings.warn("BCa: estimate at the edge of the bootstrap distribution", stacklevel=2)
        frac = min(max(frac, 0.5 / B), 1.0 - 0.5 / B)
    z0 = float(norm.ppf(frac))
    u = jack.mean() - jack
    den = float((u ** 2).sum())
    acc = float((u ** 3).sum() / (6.0 * den ** 1.5)) if den > 0 else 0.0

    def level(z):
        q = 1.0 - acc * (z0 + z)
        if q <= 0:
            warnings.warn("BCa: acceleration correction undefined; extreme percentile used", stacklevel=3)
            return 1.0 if z > 0 else 0.0
        return float(norm.cdf(z0 + (z0 + z) / q))

    lo, hi = np.quantile(boot, [level(norm.ppf(alpha)), level(norm.ppf(1.0 - alpha))])
    return dict(estimate=theta, lower=float(lo), upper=float(hi), z0=z0, acceleration=acc,
                se_boot=float(boot.std(ddof=1)), B=int(B), n=int(n))


def sign_flip_test(differences, exact_up_to=20, M=100_000, seed=SEED):
    """Two-sided sign-flip test of the mean difference: exact for n <= 20, else M random sign vectors with
    p = (1 + b) / (M + 1). Ties use a tolerance relative to the scale of the differences (1e-9 x sum |d|)."""
    d = np.asarray(differences, float).ravel()
    if d.size == 0 or np.isnan(d).any():
        raise ValueError("differences must be non-empty and finite")
    t_obs = abs(d.sum())
    tol = 1e-9 * float(np.abs(d).sum())
    if d.size <= exact_up_to:
        total = np.zeros(1)
        for x in d:
            total = np.concatenate([total + x, total - x])
        count = int(np.sum(np.abs(total) >= t_obs - tol))
        return dict(p=count / total.size, method="exact", n=int(d.size))
    rng = np.random.default_rng(seed)
    count, left = 0, int(M)
    while left > 0:
        k = min(10_000, left)
        s = rng.integers(0, 2, size=(k, d.size), dtype=np.int8) * 2 - 1
        count += int(np.sum(np.abs(s @ d) >= t_obs - tol))
        left -= k
    return dict(p=(count + 1) / (M + 1), method="monte_carlo", n=int(d.size))


def compare(person_a, person_b, B=10_000, seed=SEED):
    """Paired person-level difference F1(a) - F1(b) with BCa interval (None below three persons) and sign-flip p;
    persons without F1 in either table (not evaluable) are removed and reported. The bootstrap draws depend on the
    order of the persons: they are sorted by their identifier as text (p1, p10, p11, ..., p2), the order that
    reproduces the published intervals."""
    a = person_a[["person", "F1"]].assign(person=lambda x: x["person"].astype(str))
    b = person_b[["person", "F1"]].assign(person=lambda x: x["person"].astype(str))
    m = a.merge(b, on="person", how="outer", suffixes=("_a", "_b"))
    removed = m.loc[m["F1_a"].isna() | m["F1_b"].isna(), "person"].tolist()
    m = m.dropna(subset=["F1_a", "F1_b"]).sort_values("person", kind="mergesort").reset_index(drop=True)
    m["delta"] = m["F1_a"] - m["F1_b"]
    d = m["delta"].to_numpy()
    return dict(differences=m, removed_persons=removed, mean_difference=float(d.mean()) if d.size else np.nan,
                interval=bootstrap_bca(d, B, seed) if d.size >= 3 else None,
                sign_flip=sign_flip_test(d, seed=seed) if d.size else None)


def holm(p):
    """Holm step-down adjusted p values (input order kept)."""
    p = np.asarray(p, float)
    order = np.argsort(p, kind="mergesort")
    out = np.empty(p.size)
    out[order] = np.minimum(1.0, np.maximum.accumulate((p.size - np.arange(p.size)) * p[order]))
    return out


# ------------------------------------------------------------------------------------------------- cadence, warnings
def cadence(ic_times, min_ic=4, min_span_s=1.5):
    """Cadence = 60 / median interval of successive ICs (both feet, steps/min); sufficient output = at least four ICs
    spanning at least 1.5 s; cv = SD / mean of the intervals."""
    t = np.sort(np.asarray(ic_times, float).ravel())
    iv = np.diff(t)
    span = float(t[-1] - t[0]) if t.size >= 2 else 0.0
    cad = 60.0 / float(np.median(iv)) if t.size >= min_ic and np.median(iv) > 0 else np.nan
    cv = float(iv.std(ddof=1) / iv.mean()) if iv.size >= 2 and iv.mean() > 0 else np.nan
    return dict(n_ic=int(t.size), span_s=span, cadence_spm=cad, cv_ic=cv,
                sufficient=bool(t.size >= min_ic and _ms(span) >= min_span_s * 1000.0))


def unit_summary(dp, ic_times, view, treadmill=0, start=None, end=None, include_end=True,
                 max_missing=0.5, max_cv=0.40):
    """Cadence and warning of one unit (default: the whole pre-processed clip, both ends included).

    A unit is flagged when more than half of the six lower-limb keypoints are missing, the coefficient of variation
    of successive IC intervals exceeds 0.40, the automatic view differs from the given view, or (side view) the two
    walking-direction rules disagree; usable = sufficient output and no warning. confidence = cv + missing fraction
    (lower is better)."""
    t = np.asarray(dp["t"], float)
    start = t[0] if start is None else float(start)
    end = t[-1] if end is None else float(end)

    def inside(x):
        return (x >= start) & ((x <= end) if include_end else (x < end))
    sel = inside(t)
    z = np.sort(np.asarray(ic_times, float))
    out = cadence(z[inside(z)])
    M = np.asarray(dp["M"], bool)[:, :6]
    missing = float(1.0 - M[sel].mean()) if sel.any() else np.nan
    v = assign_view(np.asarray(dp["P"], float)[sel], np.asarray(dp["M"], bool)[sel])[0] if sel.any() else None
    conflict = False
    if view == "side" and sel.any():
        sub = {k: np.asarray(dp[k])[sel] for k in ("t", "P", "M", "center", "scale") if dp.get(k) is not None}
        conflict = walking_direction(sub, treadmill)[1]
    cv = out["cv_ic"]
    flags = dict(missing=bool(np.isfinite(missing) and missing > max_missing),
                 cv=bool(np.isfinite(cv) and cv > max_cv),
                 view=bool(v is not None and v != view), direction=bool(conflict))
    out.update(start_s=start, end_s=end, missing_fraction=missing, view_assigned=v or "",
               warning=any(flags.values()), reason="+".join(k for k, f in flags.items() if f),
               confidence=cv + missing if np.isfinite(cv) and np.isfinite(missing) else np.nan)
    out["usable"] = bool(out["sufficient"] and not out["warning"])
    return out


def pieces(dp, length_s=10.0):
    """Consecutive non-overlapping [start, end) pieces of ``length_s`` from the first grid sample (continuous
    recordings); an incomplete last piece is dropped."""
    t = np.asarray(dp["t"], float)
    n = int(math.floor(float(_ms(t[-1] - t[0])) / (length_s * 1000.0) + 1e-9))
    return [(t[0] + k * length_s, t[0] + (k + 1) * length_s) for k in range(n)]


def cadence_category(pred_ic, ref_ic, flagged, relative=0.10):
    """not_eligible (reference output not sufficient), no_output, flagged, silent_failure (|cadence error| > 10% of
    the reference cadence) or within_tolerance."""
    ref, pred = cadence(ref_ic), cadence(pred_ic)
    if not ref["sufficient"]:
        return "not_eligible"
    if not pred["sufficient"]:
        return "no_output"
    if flagged:
        return "flagged"
    err = abs(pred["cadence_spm"] - ref["cadence_spm"])
    return "silent_failure" if err > relative * ref["cadence_spm"] else "within_tolerance"
