"""gaitevents: initial and final contact from single-camera walking video via 2D pose.

Modules: pose (video and keypoint files -> one person's skeleton), preprocess (shared pre-processing), rule (T0-k),
model (T2 network), train (training data and T2 / T2-G training), evaluate (matching, F1, statistics, cadence and
warnings).
"""
import os

__version__ = "2.0.0"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = os.path.join(ROOT, "configs")
WEIGHTS = os.path.join(ROOT, "weights")
