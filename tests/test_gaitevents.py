"""Focused tests on synthetic inputs and the shipped weights:  python -m unittest discover -s tests -v"""
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gaitevents import evaluate, model, pose, preprocess, rule  # noqa: E402

spec = importlib.util.spec_from_file_location("evaluate_script", os.path.join(ROOT, "scripts", "evaluate.py"))
evaluate_script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate_script)

CLIPS = pd.DataFrame(dict(clip=["c1"], person=["p1"], view=["side"], clip_start_s=[0.0], clip_end_s=[10.0]))


def events(times, side="L", event="IC", clip="c1"):
    return pd.DataFrame(dict(clip=clip, side=side, event=event, time_s=np.asarray(times, float)))


def not_json(constant):
    raise ValueError(f"{constant} in summary.json is not valid JSON")


def run_evaluate(refs, preds, clips, *options):
    """scripts/evaluate.py with one method (T2) on the given tables: summary (read as strict JSON), groups and persons
    tables."""
    with tempfile.TemporaryDirectory() as folder:
        paths = []
        for name, table in (("refs", refs), ("preds", preds), ("clips", clips)):
            paths.append(os.path.join(folder, name + ".csv"))
            table.to_csv(paths[-1], index=False)
        out = os.path.join(folder, "out")
        with contextlib.redirect_stdout(io.StringIO()):
            evaluate_script.main(["--refs", paths[0], "--clips", paths[2], "--pred", "T2=" + paths[1], "--out", out,
                                  *options])
        with open(os.path.join(out, "summary.json"), encoding="utf-8") as f:
            summary = json.load(f, parse_constant=not_json)
        return (summary, pd.read_csv(os.path.join(out, "t2_groups.csv")),
                pd.read_csv(os.path.join(out, "t2_persons.csv")))


class TestGaitEvents(unittest.TestCase):

    def test_matching_and_f1_hand_worked(self):
        # 1.0504 s: 50.4 ms -> 50 (match); 2.0505 s: 50.5 ms -> 51 (no match); 3.0 takes 3.01 (10 ms) rather than
        # 2.96 (40 ms); the reference at 0.05 s is censored (edge band) and the prediction at 0.06 s next to it is
        # ignored, as is the unmatched prediction at 9.95 s in the end band.
        refs = events([0.05, 1.0, 2.0, 3.0])
        preds = events([0.06, 1.0504, 2.0505, 2.96, 3.01, 9.95])
        groups, pairs = evaluate.score(refs, preds, CLIPS)
        g = groups.iloc[0]
        self.assertEqual((g.TP, g.FP, g.FN, g.censored, g.ignored), (2, 2, 1, 1, 2))
        self.assertEqual(pairs["diff_ms_int"].tolist(), [50, 10])
        self.assertAlmostEqual(float(evaluate.f1(g.TP, g.FP, g.FN)), 4 / 7)
        persons = evaluate.person_table(groups, CLIPS, "IC")
        self.assertAlmostEqual(persons["F1"].iat[0], 4 / 7)

    def test_empty_predictions_give_all_false_negatives(self):
        refs = events([1.0, 2.0, 3.0])
        empty = evaluate_script.known(pd.DataFrame(columns=evaluate_script.COLUMNS), CLIPS, "prediction")
        self.assertEqual(list(empty.columns), evaluate_script.COLUMNS)
        groups, _ = evaluate.score(refs, empty, CLIPS)
        self.assertEqual(groups[["TP", "FP", "FN"]].iloc[0].tolist(), [0, 0, 3])

    def test_boolean_parsing(self):
        for x, y in (("False", False), ("True", True), ("0", False), ("1", True), (0, False), (1.0, True),
                     (True, True), (" false ", False), (np.int64(1), True)):
            self.assertIs(preprocess.as_bool(x), y)
        self.assertRaises(ValueError, preprocess.as_bool, "maybe")
        refs = events([1.0, 2.0]).assign(eligible=["False", "1"])
        groups, _ = evaluate.score(refs, events([]), CLIPS)
        self.assertEqual(groups[["FN", "censored"]].iloc[0].tolist(), [1, 1])

    def test_views_restrict_summary_counts(self):
        # frontal and side clips detected exactly, rear clip missed: with --views front,side the summary counts, like
        # the person F1, leave the rear clip out; the groups file still lists every clip
        clips = pd.DataFrame(dict(clip=["f", "s", "r"], person="p1", view=["front", "side", "rear"],
                                  clip_start_s=0.0, clip_end_s=5.0))
        refs = pd.concat([events([1.0, 2.2, 3.4], "L", clip=c) for c in "fsr"] +
                         [events([1.6, 2.8, 4.0], "R", clip=c) for c in "fsr"], ignore_index=True)
        summary, groups, persons = run_evaluate(refs, refs[refs["clip"] != "r"], clips, "--views", "front,side")
        t2 = summary["T2"]
        self.assertEqual((t2["TP"], t2["FP"], t2["FN"]), (12, 0, 0))
        self.assertEqual((t2["pooled_F1"], t2["cohort_F1"], t2["n_persons"]), (1.0, 1.0, 1))
        self.assertEqual(persons["F1"].tolist(), [1.0])
        self.assertEqual(int(groups.loc[groups["clip"] == "r", "FN"].sum()), 6)

    def test_interval_margin_at_valid_interval_limits(self):
        # clip 0-5 s with the valid reference interval 1-4 s; reference and prediction at 1.05 s, 50 ms inside the
        # interval: counted with the default margin 0; censored (prediction ignored) with --interval-margin-ms 100,
        # the setting for references with interior observation gaps
        clips = CLIPS.assign(clip_end_s=5.0, valid_intervals="[[1.0, 4.0]]")
        refs = events([1.05])
        summary, groups, _ = run_evaluate(refs, refs, clips)
        self.assertEqual(summary["T2"]["TP"], 1)
        self.assertEqual(groups[["TP", "FP", "FN", "censored"]].iloc[0].tolist(), [1, 0, 0, 0])
        summary, groups, _ = run_evaluate(refs, refs, clips, "--interval-margin-ms", "100")
        self.assertEqual(summary["T2"]["TP"], 0)
        self.assertEqual(groups[["TP", "FP", "FN", "censored", "ignored"]].iloc[0].tolist(), [0, 0, 0, 1, 1])

    def test_invalid_intervals_and_clip_limits_raise(self):
        # valid intervals must be finite pairs with start < end and clip limits finite with start < end; anything
        # else raises instead of being scored silently
        self.assertIsNone(evaluate.parse_intervals(""))
        np.testing.assert_array_equal(evaluate.parse_intervals("[[1.0, 4.0]]"), [[1.0, 4.0]])
        for bad in ("[[4.0, 1.0]]", "[[2.0, 2.0]]", "[[1.0, NaN]]", "[[1.0, 4.0], [5.0, Infinity]]"):
            self.assertRaises(ValueError, evaluate.parse_intervals, bad)
        refs = events([1.0])
        self.assertRaises(ValueError, evaluate.score, refs, refs, CLIPS.assign(valid_intervals="[[4.0, 1.0]]"))
        for start, end in ((np.nan, 10.0), (0.0, np.inf), (10.0, 10.0), (10.0, 0.0)):
            self.assertRaises(ValueError, evaluate.score, refs, refs, CLIPS.assign(clip_start_s=start, clip_end_s=end))

    def test_interval_margin_without_valid_intervals_warns(self):
        # a positive margin has no effect when no clip has valid intervals: one warning, none in the other two calls
        refs = events([1.0, 2.0])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            evaluate.score(refs, refs, CLIPS, interval_margin_ms=100)
            evaluate.score(refs, refs, CLIPS)
            evaluate.score(refs, refs, CLIPS.assign(valid_intervals="[[0.5, 9.5]]"), interval_margin_ms=100)
        self.assertEqual(sum("no clip has valid_intervals" in str(x.message) for x in w), 1)

    def test_undefined_f1_written_as_null(self):
        # the only reference lies in the edge band and there are no predictions, so no F1 is defined: summary.json,
        # read by a strict parser, holds null instead of NaN
        summary, _, persons = run_evaluate(events([0.05]), events([]), CLIPS)
        self.assertIsNone(summary["T2"]["pooled_F1"])
        self.assertIsNone(summary["T2"]["cohort_F1"])
        self.assertTrue(persons["F1"].isna().all())

    def test_unknown_view_is_an_argument_error(self):
        # a view absent from the clip table stops the script (exit code 2) instead of giving an undefined F1
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as stop:
            run_evaluate(events([1.0]), events([1.0]), CLIPS, "--views", "sideways")
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("sideways", err.getvalue())

    def test_tolerance_floored_to_integer_ms(self):
        # a prediction 67 ms after its reference matches with --tolerance-ms 67 but not with 66.7 (floored to 66)
        for tolerance, tp in (("67", 1), ("66.7", 0)):
            summary, _, _ = run_evaluate(events([1.0]), events([1.067]), CLIPS, "--tolerance-ms", tolerance)
            self.assertEqual(summary["T2"]["TP"], tp)

    def test_t2_forward_shape_and_determinism(self):
        models = model.load_ensemble("t2")
        self.assertEqual(len(models), 5)
        self.assertEqual(model.n_parameters(models[0]), 22084)
        X = np.random.default_rng(0).normal(size=(120, 35)).astype(np.float32)
        p1, p2 = model.probabilities(models, X), model.probabilities(models, X)
        self.assertEqual(p1.shape, (120, 4))
        self.assertTrue(np.array_equal(p1, p2))
        self.assertTrue(((p1 > 0) & (p1 < 1)).all())
        import torch
        with torch.no_grad():
            self.assertEqual(tuple(models[0](torch.from_numpy(X)[None]).shape), (1, 100, 4))

    def test_rule_on_periodic_signal(self):
        # frontal view: vertical ankle position below the mid-hip, period 1.1 s, feet in antiphase
        t = np.arange(0, 6.0, 0.02)
        P = np.zeros((len(t), 6, 2), np.float32)
        P[:, 0, 0], P[:, 1, 0] = 0.1, -0.1
        P[:, 4, 1] = 1.0 + 0.1 * np.sin(2 * np.pi * t / 1.1)
        P[:, 5, 1] = 1.0 + 0.1 * np.sin(2 * np.pi * t / 1.1 + np.pi)
        dp = dict(t=t, P=P, M=np.ones((len(t), 6), bool))
        raw, _ = rule.detect(dp, "gpjatk_front", "front", shift=False)
        ic_left = raw[(raw.side == "L") & (raw.event == "IC")].time_s.to_numpy()
        expected = 1.1 * (np.arange(6) + 0.25)
        expected = expected[(expected > 0.25) & (expected < 5.75)]
        np.testing.assert_allclose(ic_left, expected, atol=2e-3)
        cal, _ = rule.detect(dp, "gpjatk_front", "front")
        a_ms = rule.get_layout("gpjatk_front")["views"]["front"]["IC"][2]["a_ms"]
        np.testing.assert_allclose(cal[(cal.side == "L") & (cal.event == "IC")].time_s.to_numpy(),
                                   ic_left - a_ms / 1000.0, atol=1e-12)

    def test_preprocessing_resampling(self):
        t = np.arange(0, 4.0, 1 / 30)
        P = np.zeros((len(t), 6, 2), np.float32)
        P[:, :, 0] = (100.0 + 50.0 * t)[:, None]                  # everybody moves right at 50 px/s
        P[:, 0:2, 1], P[:, 2:4, 1], P[:, 4:6, 1] = 300.0, 350.0, 400.0
        P[:, 4:6, 0] += 5.0                                         # ankles 5 px ahead of the hips
        leg = np.hypot(100.0, 5.0)
        conf = np.ones((len(t), 6))
        conf[(t > 1.0) & (t < 1.1), 4] = 0.1                       # 0.1-s gap: bridged
        conf[(t > 2.0) & (t < 2.5), 5] = 0.1                       # 0.5-s gap: left empty
        dp = preprocess.preprocess(preprocess.raw_sequence(t, P, conf))
        self.assertTrue(np.allclose(dp["t"] / 0.02, np.round(dp["t"] / 0.02)))
        self.assertTrue(dp["t"][0] >= t[0] and dp["t"][-1] <= t[-1])
        self.assertTrue(dp["M"][(dp["t"] > 1.0) & (dp["t"] < 1.1), 4].all())
        self.assertFalse(dp["M"][(dp["t"] > 2.1) & (dp["t"] < 2.4), 5].any())
        inner = (dp["t"] > 0.3) & (dp["t"] < 3.7)
        np.testing.assert_allclose(dp["scale"][inner], leg, rtol=1e-4)
        np.testing.assert_allclose(dp["P"][inner, 4, 0], 5.0 / leg, atol=1e-4)
        np.testing.assert_allclose(dp["P"][inner, 4, 1], 100.0 / leg, atol=1e-4)
        np.testing.assert_allclose(dp["V"][inner & dp["M"][:, 4], 4, 0], 0.0, atol=1e-2)

    def test_sign_flip_with_tiny_constant_differences(self):
        d = np.full(10, 1e-12)
        self.assertAlmostEqual(evaluate.sign_flip_test(d)["p"], 2 / 1024)
        x = np.random.default_rng(1).normal(0.05, 0.1, 12)
        self.assertEqual(evaluate.sign_flip_test(x)["p"], evaluate.sign_flip_test(x * 1e-12)["p"])
        self.assertEqual(evaluate.sign_flip_test(np.zeros(5))["p"], 1.0)

    def test_openpose_frame_numbers_from_file_names(self):
        with tempfile.TemporaryDirectory() as folder:
            for k in (0, 1, 2, 5, 6):                                 # frames 3 and 4 have no file
                person = np.zeros((25, 3))
                person[:, 0], person[:, 1], person[:, 2] = 100.0 + k, np.arange(25) * 10.0, 0.9
                with open(os.path.join(folder, f"walk_{k:012d}_keypoints.json"), "w", encoding="utf-8") as f:
                    json.dump({"people": [{"pose_keypoints_2d": person.ravel().tolist()}]}, f)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                seq, info = pose.read_openpose(folder, fps=25.0)
            np.testing.assert_allclose(seq["t"], np.array([0, 1, 2, 5, 6]) / 25.0)
            self.assertEqual(info["missing_frames"], 2)
            self.assertTrue(any("missing" in str(x.message) for x in w))
            np.testing.assert_allclose(seq["P"][:, 0, 0], 100.0 + np.array([0, 1, 2, 5, 6]))


if __name__ == "__main__":
    unittest.main()
