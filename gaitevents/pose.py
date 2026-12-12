"""From video or keypoint files to one person's raw skeleton sequence (see :mod:`gaitevents.preprocess`).

* :func:`extract_video` runs the study's pose extraction: RTMDet-nano person boxes (letterbox 320 x 320, score > 0.3,
  at most three persons; a box tracker keeps a person's box for up to 10 frames when the detector misses it) and
  RTMPose-m in the Halpe 26-keypoint layout through rtmlib and onnxruntime (optional dependencies). Frame times are
  the container presentation time stamps (ffprobe) when available, otherwise frame / fps.
* :func:`select_person` is rule R2: tracklets linked by hip-center continuity are scored by the equally weighted
  mean of continuity, ankle confidence, image size and proximity to the image center; the best tracklet is chained
  with compatible broken parts of the same person.
* Readers: multi-person pose npz (``frame``, ``kp`` (T, P, K, 2), ``conf`` (T, P, K), ``n_persons``, ``width``,
  ``fps`` and optional ``pts``; Halpe 26, COCO 17, MediaPipe 33 or BODY_25 keypoint order), OpenPose BODY_25 JSON
  folders (frame numbers taken from the file names), keypoint CSV files (frame, person, keypoint, x, y, confidence)
  and sequence npz files (``t``, ``P``, ``M`` [, ``meta``]).
Keypoints with confidence below 0.3 are treated as missing.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import subprocess
import warnings

import numpy as np

# hip L/R, knee L/R, ankle L/R in each keypoint layout (by number of keypoints)
LAYOUTS = {26: [11, 12, 13, 14, 15, 16], 17: [11, 12, 13, 14, 15, 16], 133: [11, 12, 13, 14, 15, 16],
           33: [23, 24, 25, 26, 27, 28], 25: [12, 9, 13, 10, 14, 11]}
DETECTOR_URL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                "rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e.zip")
POSE_URL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
            "rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip")
SHA256 = {"rtmdet_nano": "8297e829ccc5590c8e2d32d5a211f322a0585fb7467eec85eb12c9525b0b95d6",
          "rtmpose_m": "26f3a19e61304a600dfb82d1001d41d24343b89fc70a33ffc84657e0b0bf2ecf"}
PERSONS, DET_SCORE, TRACK_MAX_AGE, TRACK_IOU, ENLARGE = 3, 0.3, 10, 0.3, 1.25
DEFAULT_WIDTH = 1920
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mpg", ".mpeg", ".wmv")


def raw_sequence(t, P, conf=None):
    # imported here so that extract_video also runs in a minimal pose environment (numpy, OpenCV, onnxruntime, rtmlib)
    from .preprocess import raw_sequence as make
    return make(t, P, conf)


# ------------------------------------------------------------------------------------------------- rule R2
def _tracklets(hip, leg, valid, t):
    """Greedy linking of person candidates by hip continuity (in leg lengths per frame)."""
    active, finished = [], []
    for i in range(valid.shape[0]):
        cands = list(np.flatnonzero(valid[i]))
        keep = []
        for tr in active:
            (finished if t[i] - t[tr["frames"][-1]] > 0.5 else keep).append(tr)
        active, pairs = keep, []
        for ii, tr in enumerate(active):
            j0, p0 = tr["frames"][-1], tr["persons"][-1]
            for c in cands:
                d = np.linalg.norm(hip[i, c] - hip[j0, p0]) / max(leg[j0, p0], 30.0)
                if d <= min(0.25 + 0.05 * (i - j0 - 1), 0.75):
                    pairs.append((d, ii, c))
        used_i, used_c = set(), set()
        for d, ii, c in sorted(pairs):
            if ii not in used_i and c not in used_c:
                active[ii]["frames"].append(i)
                active[ii]["persons"].append(int(c))
                used_i.add(ii)
                used_c.add(c)
        active += [dict(frames=[i], persons=[int(c)]) for c in cands if c not in used_c]
    return finished + active


def select_person(hip, ankle_conf, leg, valid, t, width, centrality=True):
    """Selected person per frame (-1 = none). hip (T, P, 2) px, ankle_conf (T, P), leg (T, P) px (vertical
    hip-ankle distance, >= 30 px), valid (T, P), t (T,) s; ``centrality=False`` is rule R1."""
    n = valid.shape[0]
    sel = np.full(n, -1, int)
    tracks = _tracklets(hip, leg, valid, t)
    if not tracks:
        return sel
    leg_max = np.max(np.where(valid, leg, 0.0), axis=1)
    for tr in tracks:
        fr, pe = np.array(tr["frames"]), np.array(tr["persons"])
        tr.update(fr=fr, pe=pe, conf=float(np.nanmean(ankle_conf[fr, pe])))
        tr["parts"] = [len(fr) / n, None, float(np.mean(leg[fr, pe] / np.maximum(leg_max[fr], 1e-6)))]
        if centrality:
            tr["parts"].append(max(float(1 - np.mean(np.abs(hip[fr, pe, 0] - width / 2.0)) / (width / 2.0)), 0.0))
    c_max = max(max(tr["conf"] for tr in tracks), 1e-6)
    for tr in tracks:
        tr["parts"][1] = max(tr["conf"], 0.0) / c_max
        tr["score"] = float(np.mean(tr["parts"]))
    tracks.sort(key=lambda q: -q["score"])
    chain, filled, changed = [tracks[0]], np.zeros(n, bool), True
    filled[tracks[0]["fr"]] = True
    while changed:            # append broken parts of the same person (no time overlap, plausible movement)
        changed = False
        for tr in tracks:
            if any(tr is z for z in chain) or filled[tr["fr"]].sum() > 5:
                continue
            ok = False
            for z in chain:
                for a_fr, a_pe, b_fr, b_pe in ((z["fr"], z["pe"], tr["fr"], tr["pe"]), (tr["fr"], tr["pe"], z["fr"], z["pe"])):
                    gap = t[b_fr[0]] - t[a_fr[-1]]
                    if 0 <= gap <= 2.0:
                        d = (np.linalg.norm(hip[b_fr[0], b_pe[0]] - hip[a_fr[-1], a_pe[-1]])
                             / max(leg[a_fr[-1], a_pe[-1]], 30.0))
                        ok |= bool(d <= 0.5 + 0.35 * gap)
            if ok:
                chain.append(tr)
                filled[tr["fr"]] = True
                changed = True
                break
    for tr in reversed(chain):        # the higher-scored tracklet is written last
        sel[tr["fr"]] = tr["pe"]
    return sel


def pose_sequence(z, fps=None, width=None, centrality=True):
    """Multi-person pose dict -> (raw sequence of the target person, info). Time: ``pts`` - pts[0] when the file
    stores presentation time stamps, otherwise frame / fps."""
    kp, conf = np.asarray(z["kp"]), np.asarray(z["conf"])
    idx = LAYOUTS[kp.shape[2]]
    frame = np.asarray(z["frame"], int)
    if z.get("pts") is not None:
        t = np.asarray(z["pts"], float)
        if len(t) != len(frame) or not np.all(np.diff(t) > 0):
            raise ValueError("pts must have one strictly increasing value per frame")
        t = t - t[0]
    else:
        f = fps if fps is not None else z.get("fps")
        if f is None:
            raise ValueError("no time stamps: pass fps")
        t = frame / float(f)
    if width is None:
        width = z.get("width")
    if width is None:
        warnings.warn(f"image width unknown; {DEFAULT_WIDTH} px assumed for the centrality term", stacklevel=2)
        width = DEFAULT_WIDTH
    P = kp.astype(float)
    C = conf.astype(float)
    present = np.arange(P.shape[1])[None, :] < np.asarray(z["n_persons"], int)[:, None]
    hx, hy = 0.5 * (P[:, :, idx[0], 0] + P[:, :, idx[1], 0]), 0.5 * (P[:, :, idx[0], 1] + P[:, :, idx[1], 1])
    ya = 0.5 * (P[:, :, idx[4], 1] + P[:, :, idx[5], 1])
    valid = np.isfinite(hx) & np.isfinite(ya) & present
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        leg = np.nan_to_num(np.maximum(np.abs(ya - hy), 30.0), nan=30.0)
        sel = select_person(np.stack([np.nan_to_num(hx), np.nan_to_num(hy)], -1),
                            np.nan_to_num(0.5 * (C[:, :, idx[4]] + C[:, :, idx[5]])), leg, valid, t, int(width),
                            centrality)
    rows, m = np.arange(len(t)), sel >= 0
    P6 = np.full((len(t), 6, 2), np.nan, np.float32)
    C6 = np.zeros((len(t), 6), np.float32)
    P6[m] = kp[rows[m]][:, :, idx][np.arange(m.sum()), sel[m]]
    C6[m] = np.nan_to_num(conf[rows[m]][:, :, idx][np.arange(m.sum()), sel[m]])
    seq = raw_sequence(t, P6, C6)
    step = np.median(np.diff(t)) if len(t) > 1 else np.nan
    return seq, dict(frames=len(t), selected_frames=int(m.sum()), source_fps=float(1.0 / step))


# ------------------------------------------------------------------------------------------------- readers
def read_pose_npz(path):
    with np.load(path, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    for k in ("frame", "kp", "conf", "n_persons"):
        if k not in z:
            raise KeyError(f"{os.path.basename(path)} has no '{k}'")
    for k in ("fps", "width"):
        z[k] = z[k].item() if k in z else None
    return z


def read_openpose(folder, fps, t0=0.0):
    """OpenPose BODY_25 JSON folder -> (raw sequence, info). The frame number of every file comes from its name
    (``..._<frame>_keypoints.json``), so missing files leave gaps in time instead of shifting later frames. Per frame
    the person with the largest vertical extent among persons with at least 4 keypoints of confidence > 0.05 is
    used; keypoints with confidence <= 0 are missing."""
    files = glob.glob(os.path.join(folder, "*_keypoints.json"))
    if not files:
        raise FileNotFoundError(f"no *_keypoints.json files in {folder}")
    numbers = []
    for f in files:
        m = re.search(r"(\d+)_keypoints\.json$", os.path.basename(f))
        if m is None:
            raise ValueError(f"no frame number in the file name {os.path.basename(f)}")
        numbers.append(int(m.group(1)))
    order = np.argsort(numbers, kind="stable")
    frames = np.asarray(numbers)[order]
    if len(np.unique(frames)) != len(frames):
        raise ValueError("duplicated frame numbers in " + folder)
    K = np.full((len(frames), 25, 3), np.nan, np.float32)
    for i, j in enumerate(order):
        with open(files[j], encoding="utf-8") as f:
            people = json.load(f).get("people") or []
        best, extent = None, -1.0
        for person in people:
            k = np.asarray(person.get("pose_keypoints_2d", []), float)
            if k.size != 75:
                continue
            k = k.reshape(25, 3)
            good = k[:, 2] > 0.05
            if good.sum() >= 4 and np.ptp(k[good, 1]) > extent:
                extent, best = np.ptp(k[good, 1]), k.copy()
        if best is not None:
            best[best[:, 2] <= 0] = np.nan
            K[i] = best
    missing = int(frames[-1] - frames[0] + 1 - len(frames))
    if missing:
        warnings.warn(f"{folder}: {missing} frame numbers missing; their time is left empty", stacklevel=2)
    idx = LAYOUTS[25]
    seq = raw_sequence(t0 + frames / float(fps), K[:, idx, :2], K[:, idx, 2])
    return seq, dict(frames=len(frames), missing_frames=missing, source_fps=float(fps))


def read_keypoint_csv(path, fps, fill_confidence=None):
    """Keypoint CSV with columns frame, person, keypoint, x, y, confidence (COCO 17 order; e.g. the YOLOv8 pose
    output of DualSystem) -> (raw sequence of the smallest person id, info); t = frame / fps. ``fill_confidence``
    (DualSystem: 0.7, written for keypoints filled by smoothing) and (0, 0) points count as missing."""
    import pandas as pd
    c = pd.read_csv(path, usecols=["frame", "person", "keypoint", "x", "y", "confidence"])
    c = c[c.person == c.person.min()]
    K = np.full((int(c.frame.max()) + 1, 17, 3), np.nan)
    K[c.frame.to_numpy(int), c.keypoint.to_numpy(int)] = c[["x", "y", "confidence"]].to_numpy(float)
    P, C = K[:, LAYOUTS[17], :2], K[:, LAYOUTS[17], 2]
    if fill_confidence is not None:
        C = np.where(np.abs(C - fill_confidence) < 1e-9, 0.0, C)
    C = np.where((P[..., 0] == 0) & (P[..., 1] == 0), 0.0, C)
    seq = raw_sequence(np.arange(len(K)) / float(fps), P, C)
    return seq, dict(frames=len(K), source_fps=float(fps))


def save_sequence(path, seq):
    """Sequence dict -> compressed npz; ``meta`` (dict) is stored as JSON text."""
    out = {k: (np.array(json.dumps(v)) if isinstance(v, dict) else np.asarray(v)) for k, v in seq.items()}
    np.savez_compressed(path, **out)


def load_sequence(path):
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    if "meta" in d:
        d["meta"] = json.loads(str(d["meta"]))
    return d


def load(path, fps=None, width=None, **extract_options):
    """Any supported input -> (raw sequence, info): a video (pose extraction), a multi-person pose npz, a sequence
    npz (``t``, ``P``, ``M``) or an OpenPose JSON folder (fps required)."""
    if os.path.isdir(path):
        if fps is None:
            raise ValueError("OpenPose JSON folders need fps")
        return read_openpose(path, fps)
    if path.lower().endswith(VIDEO_EXT):
        return pose_sequence(extract_video(path, **extract_options), fps=fps, width=width)
    with np.load(path, allow_pickle=False) as f:
        names = set(f.files)
    if {"t", "P", "M"} <= names:
        seq = load_sequence(path)
        step = np.median(np.diff(seq["t"]))
        return seq, dict(frames=len(seq["t"]), source_fps=float(1.0 / step))
    return pose_sequence(read_pose_npz(path), fps=fps, width=width)


# ------------------------------------------------------------------------------------------------- video
def _iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lo, hi = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.maximum(hi - lo, 0), axis=-1)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-6)


class BoxTracker:
    """Detector boxes completed by boxes from the previous frame's keypoints (enlarged 1.25x) that overlap no new
    detection (IoU < 0.3) and are at most 10 frames old; the youngest first, up to three boxes."""

    def __init__(self, persons=PERSONS):
        self.persons = persons
        self.track, self.age, self._age = np.zeros((0, 4), np.float32), np.zeros(0, int), np.zeros(0, int)

    def boxes(self, det, scores):
        o = np.argsort(-np.nan_to_num(scores, nan=-1.0))[:self.persons]
        det, scores = det[o], scores[o]
        keep = (_iou(self.track, det).max(axis=1) < TRACK_IOU) if len(det) and len(self.track) else np.ones(len(self.track), bool)
        tr, age = self.track[keep], self.age[keep] + 1
        tr, age = tr[age <= TRACK_MAX_AGE], age[age <= TRACK_MAX_AGE]
        s = np.argsort(age)[:max(self.persons - len(det), 0)]
        self._age = np.r_[np.zeros(len(det), int), age[s]]
        return np.concatenate([det, tr[s]]).astype(np.float32), np.r_[scores, np.full(len(s), np.nan)].astype(np.float32)

    def update(self, kp):
        if len(kp) == 0:
            self.track, self.age = np.zeros((0, 4), np.float32), np.zeros(0, int)
            return
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lo, hi = np.nanmin(kp, axis=1), np.nanmax(kp, axis=1)
        c = 0.5 * (lo + hi)
        new = np.concatenate([c - (c - lo) * ENLARGE, c + (hi - c) * ENLARGE], axis=1).astype(np.float32)
        good = np.isfinite(new).all(axis=1)
        self.track, self.age = new[good], self._age[:len(new)][good]


def _model_file(name, path):
    if path is None:
        from rtmlib.tools.file import download_checkpoint
        path = download_checkpoint(DETECTOR_URL if name == "rtmdet_nano" else POSE_URL)
    with open(path, "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != SHA256[name]:
            warnings.warn(f"{path} differs from the study's {name} file", stacklevel=3)
    return path


def video_pts(path):
    """Presentation time stamps (s) of the video stream from ffprobe (discarded packets dropped, sorted), or None."""
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time,flags",
                            "-of", "csv=p=0", path], capture_output=True, text=True, timeout=1800)
    except (OSError, subprocess.SubprocessError):
        return None
    pts = []
    for line in r.stdout.splitlines():
        q = line.strip().split(",")
        if q and q[0] and not (len(q) > 1 and "D" in q[1]):
            try:
                pts.append(float(q[0]))
            except ValueError:
                pass
    return np.sort(np.array(pts)) if pts else None


def extract_video(path, out=None, detector=None, pose=None, device="cpu", rotate=0, use_pts=True, threads=None):
    """RTMDet-nano + RTMPose-m (Halpe 26) on every frame of a video -> pose dict (saved to ``out`` if given).
    ``detector`` / ``pose``: local ONNX files (default: rtmlib downloads the study's models). ``rotate``: 0, 90,
    180, 270 or "auto" (phones: the rotation whose detector score is clearly best on five frames). ``threads``:
    intra-op threads of the onnxruntime sessions (default: onnxruntime's choice). The dict records
    ``n_decoded_frames``, ``n_pts`` (presentation time stamps from ffprobe) and ``time_base`` ("pts": the first
    n_decoded_frames time stamps; "fps": frame / fps); a warning is given when the two counts differ or the time
    stamps are unusable."""
    import cv2
    import onnxruntime as ort
    from rtmlib import RTMPose
    options = ort.SessionOptions()
    if threads:
        options.intra_op_num_threads, options.inter_op_num_threads = int(threads), 1
    providers = ["CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"]
    det_sess = ort.InferenceSession(_model_file("rtmdet_nano", detector), sess_options=options, providers=providers)
    rtm = RTMPose(_model_file("rtmpose_m", pose), model_input_size=(192, 256), backend="onnxruntime", device=device)
    if threads:
        rtm.session = ort.InferenceSession(rtm.onnx_model, sess_options=options, providers=providers)
    codes = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}

    def boxes(bgr):
        r = min(320 / bgr.shape[0], 320 / bgr.shape[1])
        h, w = int(bgr.shape[0] * r), int(bgr.shape[1] * r)
        canvas = np.full((320, 320, 3), 114, np.uint8)
        canvas[:h, :w] = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        x = (canvas.astype(np.float32) - np.array([103.53, 116.28, 123.675], np.float32)) / np.array(
            [57.375, 57.12, 58.395], np.float32)
        res = det_sess.run(None, {det_sess.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})
        d, cls = res[0][0], (res[1][0] if len(res) > 1 else np.zeros(len(res[0][0]), int))
        m = (d[:, 4] > DET_SCORE) & (cls == 0)
        o = np.argsort(-d[m, 4])[:PERSONS]
        return (d[m, :4] / r)[o].astype(np.float32), d[m, 4][o].astype(np.float32)

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError("cannot open " + path)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps, n_header = float(cap.get(cv2.CAP_PROP_FPS)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if rotate == "auto":
        want, score, i = {int((k + 0.5) / 5 * n_header) for k in range(5)}, {a: [] for a in (0, 90, 180, 270)}, 0
        while i <= max(want) and cap.grab():
            ok, bgr = cap.retrieve() if i in want else (False, None)
            for a in score if ok else ():
                s = boxes(bgr if a == 0 else cv2.rotate(bgr, codes[a]))[1]
                score[a].append(float(s.max()) if len(s) else 0.0)
            i += 1
        score = {a: float(np.mean(v)) if v else 0.0 for a, v in score.items()}
        best = max(score, key=lambda a: (score[a], -a))
        rotate = best if best != 0 and score[best] >= 0.5 and score[best] - score[0] >= 0.2 else 0
        cap.release()
        cap = cv2.VideoCapture(path)
    if rotate in (90, 270):
        width, height = height, width
    tracker, kps, confs, n_persons = BoxTracker(), [], [], []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if rotate:
            bgr = cv2.rotate(bgr, codes[rotate])
        b, s = tracker.boxes(*boxes(bgr))
        kp, cf = np.full((PERSONS, 26, 2), np.nan, np.float32), np.full((PERSONS, 26), np.nan, np.float32)
        if len(b):
            k, c = rtm(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), bboxes=list(b))
            tracker.update(k.astype(np.float32))
            kp[:len(b)], cf[:len(b)] = k[:PERSONS], c[:PERSONS]
        else:
            tracker.update(np.zeros((0, 26, 2), np.float32))
        kps.append(kp)
        confs.append(cf)
        n_persons.append(min(len(b), PERSONS))
    cap.release()
    z = dict(frame=np.arange(len(kps), dtype=np.int32), kp=np.array(kps), conf=np.array(confs),
             n_persons=np.array(n_persons, np.int8), width=width, height=height, fps=fps, rotation_deg=int(rotate))
    pts = video_pts(path) if use_pts else None
    n_pts = 0 if pts is None else len(pts)
    use = pts is not None and n_pts >= len(kps) and bool(np.all(np.diff(pts[:len(kps)]) > 0))
    if use:
        z["pts"] = pts[:len(kps)]
    z.update(n_decoded_frames=len(kps), n_pts=n_pts, time_base="pts" if use else "fps")
    if use_pts and (n_pts != len(kps) or not use):
        issue = ("no presentation time stamps (ffprobe unavailable or failed)" if pts is None else
                 f"{n_pts} presentation time stamps for {len(kps)} decoded frames" if n_pts != len(kps) else
                 "presentation time stamps not strictly increasing")
        warnings.warn(f"{path}: {issue}; time base: {z['time_base']}", stacklevel=2)
    if out:
        np.savez_compressed(out, **z)
    return z
