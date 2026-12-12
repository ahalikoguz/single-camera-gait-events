"""Score predicted events against reference events and compare two methods person by person.

    python scripts/evaluate.py --refs refs.csv --clips results/clips.csv \
        --pred T2=results/events.csv --pred T0-k=results/events.csv --event IC --views front,side --out evaluation

refs:  clip, side (L/R), event (IC/FC), time_s [, eligible]
clips: clip, person, view, clip_start_s, clip_end_s [, valid_intervals as JSON]
--pred NAME=PATH: a CSV (or a folder of CSVs) with clip, side, event, time_s; rows of other methods are skipped
when a ``method`` column is present. Every clip of the clip table is scored for every method (a clip without
predictions counts its references as false negatives). Predictions or references of clips missing from the clip
table are reported and left out. --views restricts the person F1 and the summary counts (TP, FP, FN, pooled F1) to
the clips of the listed views (a view absent from the clip table is an error); the *_groups.csv and *_pairs.csv
files keep all clips. An undefined F1 (nothing counted) is written as null in summary.json. With two methods, the
person-level difference (first - second) is given with a BCa interval (10,000 resamples, seed 20261127; persons
sorted by identifier as text) and a two-sided sign-flip test.

Edge band: in every dataset, references and predictions less than --edge-ms (100 ms) from either end of a clip lie
in the band. --interval-margin-ms applies the same band at the limits of every valid interval of the clip table: 0 by
default (GPJATK, KOA_KAM), 100 for references with interior observation gaps (OpenCap, Riglet).
"""
import argparse
import glob
import json
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from gaitevents import evaluate as ev  # noqa: E402

COLUMNS = ["clip", "side", "event", "time_s"]


def read_events(path, name=None):
    files = sorted(glob.glob(os.path.join(path, "*.csv"))) if os.path.isdir(path) else [path]
    parts = [pd.read_csv(f, dtype={"clip": str}) for f in files]
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)
    if name is not None and "method" in df.columns:
        df = df.loc[df["method"].astype(str).to_numpy() == name]
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = pd.Series(dtype=float if c == "time_s" else str)
    return df.reset_index(drop=True)


def known(df, clips, what):
    """Rows whose clip is in the clip table; the others are reported, not silently dropped."""
    keep = df["clip"].astype(str).isin(set(clips["clip"].astype(str))).to_numpy()
    if (~keep).any():
        bad = sorted(set(df.loc[~keep, "clip"].astype(str)))
        print(f"WARNING: {int((~keep).sum())} {what} rows of {len(bad)} clips not in the clip table were left out, "
              f"e.g. {bad[:5]}", file=sys.stderr)
    return df.loc[keep].reset_index(drop=True)


def strict(x):
    """Undefined values (NaN, infinity) -> None, so that summary.json is strict JSON (null instead of NaN)."""
    if isinstance(x, dict):
        return {k: strict(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [strict(v) for v in x]
    if isinstance(x, (float, np.floating)) and not np.isfinite(x):
        return None
    return x


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--refs", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--pred", action="append", required=True, help="NAME=PATH (repeat for a second method)")
    ap.add_argument("--event", default="IC", choices=("IC", "FC"))
    ap.add_argument("--views", default="", help="views averaged per person, e.g. front,side (default: all); the "
                                                "summary counts use the same views")
    ap.add_argument("--tolerance-ms", type=float, default=50.0,
                    help="tolerance in integer ms; a non-integer value is floored (KOA_KAM in the study: 67)")
    ap.add_argument("--edge-ms", type=float, default=100.0,
                    help="band at both ends of every clip, all datasets (default 100): references there are censored, "
                         "predictions count only when matched to a counted reference")
    ap.add_argument("--interval-margin-ms", type=float, default=0.0,
                    help="the same band at the limits of every valid interval (default 0); 100 for references with "
                         "interior observation gaps (OpenCap, Riglet)")
    ap.add_argument("--shift-ms", default="", help="added to predictions, e.g. IC=20.7,FC=1.5")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    warnings.simplefilter("always")
    clips = pd.read_csv(a.clips, dtype={"clip": str, "person": str})
    refs = known(read_events(a.refs), clips, "reference")
    shift = {k.strip().upper(): float(v) for k, v in (p.split("=") for p in a.shift_ms.split(",") if p.strip())}
    views = [v.strip() for v in a.views.split(",") if v.strip()] or None
    if views is not None:
        present = set(clips["view"].astype(str)) if "view" in clips.columns else {"all"}
        unknown = sorted(set(views) - present)
        if unknown:
            ap.error(f"--views {','.join(unknown)} not in the clip table (views present: {', '.join(sorted(present))})")
    os.makedirs(a.out, exist_ok=True)
    persons, report = {}, {}
    for spec in a.pred:
        name, path = spec.split("=", 1)
        pred = known(read_events(path, name), clips, f"{name} prediction")
        if shift and len(pred):
            pred["time_s"] = pred["time_s"].astype(float) + pred["event"].str.upper().map(shift).fillna(0.0) / 1000.0
        groups, pairs = ev.score(refs, pred, clips, a.tolerance_ms, a.edge_ms, a.interval_margin_ms)
        persons[name] = ev.person_table(groups, clips, a.event, views)
        tag = name.replace("-", "").lower()
        groups.to_csv(os.path.join(a.out, f"{tag}_groups.csv"), index=False)
        pairs.to_csv(os.path.join(a.out, f"{tag}_pairs.csv"), index=False)
        persons[name].to_csv(os.path.join(a.out, f"{tag}_persons.csv"), index=False)
        g = groups[groups["event"] == a.event]
        if views is not None:                    # the same clips as the person F1
            g = g[g["view"].isin(views)]
        report[name] = dict(TP=int(g.TP.sum()), FP=int(g.FP.sum()), FN=int(g.FN.sum()),
                            pooled_F1=float(ev.f1(g.TP.sum(), g.FP.sum(), g.FN.sum())),
                            cohort_F1=float(np.nanmean(persons[name]["F1"])) if persons[name]["F1"].notna().any() else None,
                            n_persons=int(persons[name]["F1"].notna().sum()))
        print(f"{name} {a.event}: cohort F1 {report[name]['cohort_F1']}, TP {report[name]['TP']}, "
              f"FP {report[name]['FP']}, FN {report[name]['FN']}")
    names = list(persons)
    if len(names) >= 2:
        c = ev.compare(persons[names[0]], persons[names[1]])
        c["differences"].to_csv(os.path.join(a.out, "differences.csv"), index=False)
        n = len(c["differences"])
        report["comparison"] = dict(a=names[0], b=names[1], n_persons=n, removed_persons=c["removed_persons"],
                                    mean_difference=c["mean_difference"], interval=c["interval"],
                                    sign_flip=c["sign_flip"])
        ci, sf = c["interval"], c["sign_flip"]
        text = f"{names[0]} - {names[1]} = {c['mean_difference']:.4f} (n = {n} persons)"
        if ci is not None:
            text += f", 95% BCa [{ci['lower']:.4f}, {ci['upper']:.4f}]"
        if sf is not None:
            text += f", sign-flip p = {sf['p']:.4g} ({sf['method']})"
        print(text + ("" if ci is not None else "; no interval below three persons"))
    report["settings"] = dict(event=a.event, views=views, tolerance_ms=a.tolerance_ms, edge_ms=a.edge_ms,
                              interval_margin_ms=a.interval_margin_ms, shift_ms=shift)
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(strict(report), f, indent=1, default=float, allow_nan=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
