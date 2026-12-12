"""Detect initial and final contact in walking videos or skeleton files with T0-k and T2.

One input:
    python scripts/detect.py walk.mp4 --view side --camera-height 1.2 --out results
    python scripts/detect.py walk_pose.npz --view front --camera-height 1.4 --fps 25 --out results
Several inputs (manifest CSV, one row per clip):
    python scripts/detect.py --manifest clips.csv --out results

Manifest columns: input (video, pose npz, sequence npz or OpenPose JSON folder), view (front, rear, side or auto),
camera_height_m (above the walking surface) and optionally clip (identifier; default = file name), person, fps
(needed when the file stores no time stamps), treadmill (0/1, true/false), layout (T0-k layout; default = nearest
camera height for the view and walking surface), clip_start_s, clip_end_s, piece_s (e.g. 10 for continuous
recordings: cadence and warnings per piece), rotate (videos: 0, 90, 180, 270 or auto).

Outputs in --out: events.csv (clip, method, side, event, time_s, score), summary.csv (cadence and warning per clip
or piece and method) and clips.csv (the clip table for scripts/evaluate.py).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from gaitevents import evaluate, model, pose, preprocess, rule  # noqa: E402


def blank(x):
    return x is None or (isinstance(x, float) and np.isnan(x)) or str(x).strip() == ""


def run_clip(r, models, methods, threshold):
    rotate = "auto" if str(r.get("rotate")).strip() == "auto" else (0 if blank(r.get("rotate")) else int(float(r["rotate"])))
    seq, info = pose.load(r["input"], fps=None if blank(r.get("fps")) else float(r["fps"]), rotate=rotate)
    treadmill = 0 if blank(r.get("treadmill")) else int(preprocess.as_bool(r["treadmill"]))
    view = str(r.get("view") or "auto").strip()
    if view == "auto":
        view = preprocess.assign_view(seq["P"], seq["M"])[0] or "side"
    if view not in ("front", "rear", "side"):
        raise ValueError(f"{r['input']}: view must be front, rear, side or auto")
    layout = None if blank(r.get("layout")) else str(r["layout"])
    height = None if blank(r.get("camera_height_m")) else float(r["camera_height_m"])
    if height is None and layout is None:
        raise ValueError(f"{r['input']}: give camera_height_m (or a T0-k layout)")
    layout = layout or rule.nearest_layout(view, treadmill, height)
    height = height if height is not None else rule.get_layout(layout)["t2_camera_height_m"]
    dp = preprocess.preprocess(seq)
    start = seq["t"][0] if blank(r.get("clip_start_s")) else float(r["clip_start_s"])
    end = seq["t"][-1] if blank(r.get("clip_end_s")) else float(r["clip_end_s"])
    events, summary = [], []
    for m in methods:
        if m in ("T0-k", "T0"):
            ev, _ = rule.detect(dp, layout, view, treadmill, start, end, shift=(m == "T0-k"))
            ev["score"] = np.nan
        else:
            ev, _ = model.detect(dp, models[m], view, height, treadmill, threshold, start, end)
        events.append(ev.assign(clip=r["clip"], method=m))
        ic = ev.loc[ev["event"] == "IC", "time_s"].to_numpy()
        units = [(None, None, True)] if blank(r.get("piece_s")) else \
            [(a, b, False) for a, b in evaluate.pieces(dp, float(r["piece_s"]))]
        for a, b, incl in units:
            s = evaluate.unit_summary(dp, ic, view, treadmill, a, b, incl)
            summary.append(dict(clip=r["clip"], method=m, view=view, layout=layout, camera_height_m=height, **s))
    clip = dict(clip=r["clip"], person=r.get("person") or r["clip"], view=view, clip_start_s=start, clip_end_s=end,
                fps=info.get("source_fps"))
    return events, summary, clip


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("input", nargs="?")
    ap.add_argument("--manifest")
    ap.add_argument("--view", default="auto")
    ap.add_argument("--camera-height", type=float)
    ap.add_argument("--fps", type=float)
    ap.add_argument("--treadmill", default="0")
    ap.add_argument("--layout")
    ap.add_argument("--piece-s", type=float)
    ap.add_argument("--rotate", default="0", help="videos: 0, 90, 180, 270 or auto")
    ap.add_argument("--methods", default="T0-k,T2", help="any of T0-k, T0, T2, T2-G")
    ap.add_argument("--threshold", type=float, default=model.THRESHOLD)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(a.threads)
    if a.manifest:
        rows = pd.read_csv(a.manifest, dtype=str, keep_default_na=False).to_dict("records")
    elif a.input:
        rows = [dict(input=a.input, view=a.view, camera_height_m=a.camera_height, fps=a.fps, treadmill=a.treadmill,
                     layout=a.layout, piece_s=a.piece_s, rotate=a.rotate)]
    else:
        ap.error("give an input or --manifest")
    for r in rows:
        r["clip"] = r.get("clip") or os.path.splitext(os.path.basename(os.path.normpath(r["input"])))[0]
    methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    models = {m: model.load_ensemble({"T2": "t2", "T2-G": "t2g"}[m]) for m in methods if m in ("T2", "T2-G")}
    events, summary, clips = [], [], []
    for r in rows:
        e, s, c = run_clip(r, models, methods, a.threshold)
        events += e
        summary += s
        clips.append(c)
        print(f"{r['clip']}: " + ", ".join(f"{m} {len(x)} events" for m, x in zip(methods, e)), flush=True)
    os.makedirs(a.out, exist_ok=True)
    cols = ["clip", "method", "side", "event", "time_s", "score"]
    pd.concat(events, ignore_index=True)[cols].to_csv(os.path.join(a.out, "events.csv"), index=False)
    pd.DataFrame(summary).to_csv(os.path.join(a.out, "summary.csv"), index=False)
    pd.DataFrame(clips).to_csv(os.path.join(a.out, "clips.csv"), index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
