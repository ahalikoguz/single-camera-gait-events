"""Write a synthetic side-view walk (8 s, 25 fps, one person, Halpe 26 keypoint order) and its true events.

Kinematic model in image pixels (y down): the mid-hip moves to the right at 120 px/s; each foot stays on the floor
during stance (60 % of a 1.1-s gait cycle; the right foot half a cycle later) and swings to its next floor position
on a cosine profile with a 12-px lift; knees follow from a two-segment leg (58 px + 58 px) bending forward. The
reference events follow the kinematic (Zeni) definition: IC = most anterior and FC = most posterior position of the
foot relative to the hip, found on the noise-free trajectory sampled at 1 kHz. Keypoint noise SD 0.5 px;
confidence 0.9; the other 20 keypoints are missing.

    python examples/make_example.py      ->  examples/walk_side_pose.npz, examples/walk_side_refs.csv
"""
import os

import numpy as np
import pandas as pd
from scipy import signal

FPS, DURATION, CYCLE, STANCE, SPEED = 25.0, 8.0, 1.1, 0.6, 120.0
HIP_Y, THIGH, LIFT = 400.0, 58.0, 12.0


def foot_x(t, phase):
    """Foot position: fixed during stance (from half a stance length ahead of the hip at IC to half behind at FC),
    cosine transition to the next floor position during swing."""
    c = (t / CYCLE + phase) % 1.0
    n = np.floor(t / CYCLE + phase)
    stride = SPEED * CYCLE
    start = n * stride + 0.5 * STANCE * stride
    swing = np.clip((c - STANCE) / (1 - STANCE), 0, 1)
    x = start + stride * 0.5 * (1 - np.cos(np.pi * swing)) * (c >= STANCE)
    y = HIP_Y + 100.0 - LIFT * np.sin(np.pi * swing) * (c >= STANCE)
    return x - SPEED * phase * CYCLE + 160.0, y


def knee(hip, ankle):
    d = ankle - hip
    L = np.linalg.norm(d, axis=1, keepdims=True)
    along = 0.5 * L
    out = np.sqrt(np.maximum(THIGH ** 2 - along ** 2, 0))
    u = d / L
    forward = np.stack([u[:, 1], -u[:, 0]], axis=1)      # perpendicular, pointing to +x for a leg pointing down
    forward *= np.sign(forward[:, :1] + 1e-12)
    return hip + u * along + forward * out


def main(folder=os.path.dirname(os.path.abspath(__file__))):
    rng = np.random.default_rng(7)
    t = np.arange(int(DURATION * FPS)) / FPS
    hip = np.stack([160.0 + SPEED * t, np.full_like(t, HIP_Y)], axis=1)
    kp = np.full((len(t), 1, 26, 2), np.nan, np.float32)
    conf = np.zeros((len(t), 1, 26), np.float32)
    refs = []
    for side, phase, (ih, ik, ia) in (("L", 0.0, (11, 13, 15)), ("R", 0.5, (12, 14, 16))):
        fx, fy = foot_x(t, phase)
        ankle = np.stack([fx, fy], axis=1)
        h = hip + np.array([-3.0 if side == "L" else 3.0, 0.0])
        for i, p in ((ih, h), (ik, knee(h, ankle)), (ia, ankle)):
            kp[:, 0, i] = p + rng.normal(0, 0.5, p.shape)
            conf[:, 0, i] = 0.9
        tf = np.arange(0.0, DURATION, 0.001)
        rel = foot_x(tf, phase)[0] - (160.0 + SPEED * tf)
        for event, sign in (("IC", 1.0), ("FC", -1.0)):
            peaks, _ = signal.find_peaks(sign * rel, prominence=10.0)
            refs += [(side, event, tf[i]) for i in peaks]
    np.savez_compressed(os.path.join(folder, "walk_side_pose.npz"), frame=np.arange(len(t), dtype=np.int32), kp=kp,
                        conf=conf, n_persons=np.ones(len(t), np.int8), width=np.array(1280), height=np.array(720),
                        fps=np.array(FPS))
    r = pd.DataFrame(refs, columns=["side", "event", "time_s"])
    r = r[(r.time_s >= 0) & (r.time_s <= t[-1])].sort_values(["time_s", "side", "event"])
    r.insert(0, "clip", "walk_side_pose")
    r.to_csv(os.path.join(folder, "walk_side_refs.csv"), index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
