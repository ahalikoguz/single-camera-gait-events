# Single-camera gait events

Detection of initial contact (IC) and final contact (FC) of each foot in walking video filmed by one camera, from a
2D pose skeleton. Two detectors share the same skeleton and pre-processing:

* **T0-k**, a calibrated geometric rule: no learned weights; its signal choice, hysteresis and timing offsets are
  constants per camera layout (`configs/t0k_layouts.json`);
* **T2**, a small temporal convolutional network (22,084 parameters per seed) used as a five-seed ensemble;
  **T2-G** is the same architecture trained with additional virtual-camera data.

For every clip the code returns the events, the cadence and a warning flag. The repository accompanies the article
"Same walk, different view: a paired benchmark of learned and rule-based gait-event detection from
single-camera video" (submitted to Computer Methods and Programs in Biomedicine).

The repository contains the source code (pose extraction and person selection, shared pre-processing, the T0-k rule
with its calibrated layouts, T2 and T2-G training and ensemble inference, and the scorer with the paired statistics,
cadence and warning rule), the trained T2 and T2-G weights (five seeds each), configuration files, a synthetic example
and unit tests:

```
gaitevents/   pose.py        pose extraction (RTMPose-m via rtmlib), person selection (rule R2), keypoint file formats
              preprocess.py  shared pre-processing (50-Hz grid, gap filling, 6-Hz filter, centering, scaling, view)
              rule.py        T0-k rule
              model.py       T2 network, ensemble inference, peak picking
              train.py       training data (labels, virtual cameras, noise model, augmentation) and T2 / T2-G training
              evaluate.py    scorer: matching and event F1, paired statistics, cadence and warning rule
scripts/      detect.py, evaluate.py, train_t2.py
configs/      t0k_layouts.json, t2.json, noise_model.json, training_sequences.csv
weights/      t2_seed1-5.pt, t2g_seed1-5.pt
examples/     synthetic walk (make_example.py), its reference events and the expected output
tests/        test_gaitevents.py
```

**Not included:** dataset readers (marker, force and label files, reference builders, clip lists), the post hoc
synchronization driver (OpenCap and Riglet), the T0-k calibration driver that produced the layouts
(`rule.estimate_shift` estimates the offset of a new layout) and the figure scripts; nor any data: no raw data, video,
pose or reference files of any dataset. The datasets must be obtained from their providers under their terms.

## Installation

Python 3.12 and `pip install -r requirements.txt` (numpy, scipy, pandas, PyTorch; CPU is enough). Video input needs in
addition `rtmlib` and `onnxruntime` (the RTMDet-nano and RTMPose-m models are downloaded by rtmlib on first use) and,
for frame time stamps, `ffprobe` on the PATH. Run the scripts from the repository root.

## Quick start

The example is a synthetic side-view walk (8 s, 25 fps) written by `examples/make_example.py`; it is not derived from
any dataset.

```
python scripts/detect.py examples/walk_side_pose.npz --view side --camera-height 1.2 --out results
python scripts/evaluate.py --refs examples/walk_side_refs.csv --clips results/clips.csv \
    --pred T2=results/events.csv --pred T0-k=results/events.csv --event IC --out evaluation
```

`examples/expected/` holds the output of the first command (`events.csv`, `summary.csv`, `clips.csv`) and the summary
of the second (`evaluation_summary.json`; IC event F1 = 1.0 for both methods, cadence about 109 steps/min as
constructed).
A video goes through the same command:

```
python scripts/detect.py walk.mp4 --view auto --camera-height 1.3 --out results
```

In Python:

```python
from gaitevents import pose, preprocess, rule, model, evaluate
seq, info = pose.load("walk.mp4")                       # or a pose npz, a sequence npz, an OpenPose folder (fps=...)
dp = preprocess.preprocess(seq)
layout = rule.nearest_layout("side", treadmill=0, camera_height_m=1.3)
ev_rule, _ = rule.detect(dp, layout, "side", treadmill=0)
ev_t2, prob = model.detect(dp, model.load_ensemble("t2"), "side", camera_height_m=1.3, treadmill=0)
print(evaluate.unit_summary(dp, ev_t2.time_s[ev_t2.event == "IC"], "side"))
```

## Input

* **Video** (`.mp4`, `.avi`, `.mov`, ...): `pose.extract_video` runs RTMDet-nano person boxes (score > 0.3, up to three
  persons, a box tracker bridging missed detections) and RTMPose-m in the Halpe 26-keypoint layout on every frame;
  `--rotate auto` turns phone videos upright when the detector scores clearly favor a rotation.
* **Pose npz** with `frame`, `kp` (T, P, K, 2) pixels, `conf` (T, P, K), `n_persons`, `width`, `fps` and optionally
  `pts`; keypoint order Halpe 26, COCO 17, MediaPipe 33 or BODY_25 (recognized from K). When several persons are
  present, rule R2 picks the target: tracklets linked by hip continuity, scored by the equally weighted mean of
  continuity, ankle confidence, image size and proximity to the image center.
* **OpenPose BODY_25 JSON folder** (`--fps` required); the frame number of each file is read from its name, so missing
  files leave gaps in time.
* **Sequence npz** with `t` (s), `P` (T, 6, 2: left/right hip, knee, ankle; x right, y down) and `M` (T, 6).

Time stamps: the stored presentation time stamps (`pts`) when present, otherwise frame / fps. For a video the pose
dict records `n_decoded_frames`, `n_pts` and `time_base` (`pts` or `fps`), and a warning is given when the two counts
differ or the time stamps are unusable. Keypoints with confidence below 0.3 are missing. Each clip also needs its
**view** (`front`: the person walks toward the camera, `rear`, `side` or `auto`), the **camera height above the
walking surface** (m), a **treadmill** flag and optionally a **T0-k layout** (default: the layout with the same view
and surface and the nearest camera height). Several clips go in a manifest (file names below are invented):

```
input,clip,person,view,camera_height_m,fps,treadmill,layout,piece_s
videos/s01_walk1_front.avi,s01_walk1_front,s01,front,1.36,25,0,,
videos/s01_walk1_side.avi,s01_walk1_side,s01,side,1.36,25,0,,
videos/s02_walk1_front.avi,s02_walk1_front,s02,front,1.36,25,0,,
pose/patient07_rear.npz,patient07_rear,patient07,rear,0.90,30,1,koa_kam_rear_0p90,10
```

```
python scripts/detect.py --manifest clips.csv --out results
```

`piece_s` splits a continuous recording into consecutive pieces for cadence and warnings. `clip_start_s` and
`clip_end_s` columns restrict the events to part of a clip.

## Output

* `events.csv`: clip, method, side (L/R), event (IC/FC), time_s (clip clock) and score (T2 probability).
* `summary.csv`, one row per clip (or piece) and method: n_ic, span_s, cadence_spm (60 / median interval between
  successive ICs of both feet), cv_ic, sufficient (at least four ICs spanning at least 1.5 s), missing_fraction,
  view_assigned, warning and its reason, usable (sufficient and not flagged), confidence (cv_ic + missing fraction; lower
  is better).
* `clips.csv`: the clip table for `scripts/evaluate.py`.

The warning rule is the same for all methods: a unit is flagged when more than half of the six lower-limb keypoints are
missing, the coefficient of variation of successive IC intervals exceeds 0.40, the automatic view (from the
horizontal hip separation) differs from the given view, or, in side views, the two walking-direction rules disagree.

## Method in brief

**Pre-processing.** PCHIP onto multiples of 0.02 s (50 Hz) on the real time stamps; gaps up to 0.2 s are filled,
longer gaps split the track; zero-phase second-order Butterworth filter at 6 Hz; centering on the mid-hip and division
by the running median (51 samples) of the hip-ankle length; velocities.

**T0-k.** Side view: peaks (IC) and troughs (FC) of the ankle position relative to the mid-hip along the walking
direction (Zeni-type rule). Frontal and rear views: the vertical position of each ankle relative to the mid-hip
(SINGLE) or the vertical difference of the ankles (DIFF). Extrema need a hysteresis in both directions and lie at
least 0.5 s apart; times are refined parabolically and corrected by the layout's offset, a constant or a linear
function of the clip's own stride time. `configs/t0k_layouts.json` holds the 15 frozen layouts; `rule.estimate_shift`
estimates an offset for a new layout from development clips with reference events.

**T2.** 35 input channels at 50 Hz (scaled positions and velocities of the six keypoints, presence masks, one-hot
view, camera height, treadmill flag); 1 x 1 convolution to 32 channels, five residual blocks (kernel 3, dilations
1-2-4-2-1, dropout 0.3) and a 1 x 1 convolution to four outputs (left/right IC/FC); receptive field 21 samples
(+-0.2 s). The probabilities of the five seeds are averaged; events are local maxima above 0.2, at least 0.5 s apart
for the same event and foot, refined parabolically.

## Evaluation

`scripts/evaluate.py` (and `gaitevents.evaluate`) matches predictions to references one to one for each clip, side
and event type, without crossing: a dynamic program first maximizes the number of matched pairs and then minimizes the
summed absolute time difference. Differences are rounded to integer milliseconds (halves away from zero) for the
matching decision only; the tolerance is +-50 ms by default (limit included) and is applied in integer milliseconds: a
non-integer value is floored, so KOA_KAM is scored with `--tolerance-ms 67` (66.7 would be floored to 66). A matched
event is a TP, an unmatched reference a FN and any other prediction a FP; event F1 = 2TP / (2TP + FP + FN). A clip
without predictions counts all its references as FN.

In every dataset, references and predictions less than 100 ms from either end of a clip are in the edge band
(`--edge-ms 100`, the default). Where the clip table gives valid reference intervals, events outside them are treated
in the same way, and `--interval-margin-ms` applies the 100-ms band also at the limits of every valid interval: 0 by
default (GPJATK, KOA_KAM) and 100 for references with interior observation gaps (OpenCap, Riglet); a positive margin
without any valid intervals in the clip table has no effect and gives a warning. References in the band are censored;
predictions there count as TPs when matched to a counted reference and are otherwise ignored, as is an unmatched
prediction within tolerance of a censored reference.

A person's event F1 sums the counts over the person's clips and both feet per view; with several views (e.g.
`--views front,side`) the person's event F1 is their mean, and a view without counted references is not evaluable.
`--views` also restricts the summary counts (TP, FP, FN, pooled F1) and must name views of the clip table (otherwise
the script stops with an argument error); the `*_groups.csv` and `*_pairs.csv` files keep every clip. An undefined F1
(nothing counted) is written as null in `summary.json`. Two methods are compared by the mean person-level difference
with a person-clustered BCa interval (10,000 resamples, seed 20261127) and a two-sided sign-flip test (exact up to 20
persons, otherwise 100,000 random sign vectors, p = (1 + b) / (M + 1)). The bootstrap draws depend on the order of
the persons, which are sorted by identifier as text (p1, p10, p11, ..., p2); this order reproduces the published
intervals (a numeric order gives slightly different ones). `--shift-ms IC=20.7,FC=1.5` adds these values to the
predicted times (predictions are shifted later); they are the mean force-minus-kinematic differences measured on
Kuopio plate contacts.

Reference files have the columns clip, side, event, time_s and optionally eligible (true/false, 1/0); the clip table
has clip, person, view, clip_start_s, clip_end_s and optionally valid_intervals as JSON (`[[a, b], ...]`); without a
person or view column each clip counts as its own person and all clips as one view. Clip limits must be finite with
clip_start_s < clip_end_s and every valid interval finite with a < b; otherwise the scorer stops with an error. The
clip table written by `scripts/detect.py` has no valid_intervals column: for datasets with interior observation gaps
(OpenCap and Riglet in the article) the user must add it. The scoring of the article, on the clock of the distributed
data:

```
# GPJATK: primary test (IC, frontal + side); tests 2-4 with --event FC, --views front and --views side
python scripts/evaluate.py --refs refs.csv --clips clips.csv --pred T2=results/events.csv \
    --pred T0-k=results/events.csv --event IC --views front,side --tolerance-ms 50 --edge-ms 100 \
    --interval-margin-ms 0 --out gpjatk_ic
# KOA_KAM: test 1 (rear view, force reference, predictions shifted, +-67 ms)
python scripts/evaluate.py --refs refs.csv --clips clips.csv --pred T2=results/events.csv \
    --pred T0-k=results/events.csv --event IC --views rear --tolerance-ms 67 --shift-ms IC=20.7,FC=1.5 \
    --edge-ms 100 --interval-margin-ms 0 --out koa_kam_ic
# OpenCap and Riglet: references with interior observation gaps (valid_intervals added to clips.csv; add --views
# to score one camera group)
python scripts/evaluate.py --refs refs.csv --clips clips.csv --pred T2=results/events.csv \
    --pred T0-k=results/events.csv --event IC --tolerance-ms 50 --edge-ms 100 --interval-margin-ms 100 \
    --out opencap_ic
```

## Training

The released weights were trained on development data only. To rebuild the training data and retrain:

1. **Real skeletons with labels** (`configs/training_sequences.csv` lists the 2,829 units). Kuopio
   (doi:10.5281/zenodo.10559503): `pose.read_openpose(folder, fps=100, t0=first_marker_frame / 100)` per trial, labels
   from the markers with `train.zeni_kuopio` (heel = Foot1, toe = Foot2, pelvis = mean of Pelvis1-4, walking sign
   `direction_lab_y`; kinematic stances of 0.25-1.5 s), valid where all four Zeni signals are defined; camera height
   1.07 m. DualSystem (Zenodo record 19720803): `pose.read_keypoint_csv(csv, fps=30, fill_confidence=0.7)` per walk,
   labels from the TRC markers with `train.zeni_treadmill`, moved to the video clock by subtracting
   `marker_offset_s`, valid where heel, toe and pelvis markers are present; camera height 1.27 m, treadmill.
2. **Virtual sequences** from the marker data: joint centers (Kuopio: the functional joint centers stored in its C3D
   files; Plug-in Gait marker sets: `train.joint_centres`), ground level (median over stances of the lowest foot
   marker), kinematic events and valid intervals form a source dict (see `train.virtual_sequence`). Kuopio: two
   cameras per trial and view on the longest gap-free part (>= 1 s) of the joint centers; DualSystem: 40 sections of
   2-6 s per walk and view; the random generator of every sequence is `train.generator(...)` with the keys given in
   its docstring. T2 uses the frontal and rear virtual sequences; T2-G adds frontal and rear virtual sequences of the
   Fukuchi (doi:10.6084/m9.figshare.5722711), Schreiber and Moissenet (figshare item 7734767, version 8) and Van
   Criekinge (doi:10.6084/m9.figshare.c.6503791) marker data, labeled by `train.zeni_overground`.
3. Store every sequence with `pose.save_sequence` (keys `t`, `P`, `M`, `event_side`, `event_type`, `event_t`,
   `valid_intervals` and `meta` with dataset, person, trial, camera, view, camera_height_m, treadmill, is_real;
   virtual sequences carry `meta["virtual"]` from `train.virtual_sequence`), then

```
python scripts/train_t2.py units --real real_sequences/ --virtual virtual_sequences/ --out units.csv
python scripts/train_t2.py bank --units units.csv --out bank_t2 --seed 20261128
python scripts/train_t2.py fit --units units.csv --bank bank_t2 --model T2 --out weights_new
```

For T2-G, add the new virtual sequences to the unit table, write a second bank of their frontal and rear units
(`--sets fukuchi,schreiber,vancriekinge --views front,rear --seed 20261129 --out bank_new`) and run
`fit --model T2-G --bank bank_t2,bank_new`. The recipe (`configs/t2.json`): Gaussian targets with SD 20 ms at every
label, binary cross-entropy weighted by the inverse label frequency, AdamW (learning rate 1e-3, weight decay 1e-4),
batches of 64, 100 batches per epoch, 38 epochs, seeds 1-5; cells (set x view x real/virtual) are drawn equally in
every batch, persons equally within a cell. Virtual sequences receive the fitted noise model (`configs/noise_model.json`)
afresh for every sample; the augmentation (time scale 0.75-1.25, 25/30 fps, 1 % noise, keypoint drop-outs, optional
3-8 Hz low-pass, mirroring, gain of the vertical ankle signals) is applied once to each of the 16,000 bank samples per
cell. With the same sequences the bank is reproduced sample by sample, and retraining seed 1 from the study's bank
gave weights within 1e-5 of the released ones (floating-point differences of the thread count); one seed takes
about 7 minutes on four CPU threads.

## Weights

The T2 and T2-G weights are released under the MIT License. T2 was trained on data derived from the Kuopio gait
dataset (Lavikainen et al., 2024; CC BY 4.0) and the DualSystem dataset (Guo et al., 2026; CC BY 4.0), and T2-G
additionally on virtual-camera projections of marker data from Fukuchi et al. (2018; CC BY 4.0), Schreiber and
Moissenet (2019; figshare version 8, CC BY 4.0) and Van Criekinge et al. (2023; CC0 1.0); no test-set data entered
training, and users should credit these sources. The weights contain no raw data or images, and the MIT License does
not extend to the source datasets or to the third-party pose estimators whose outputs formed the training skeletons
(OpenPose, non-commercial research license; YOLOv8, AGPL-3.0), whose terms users must observe.

Each file holds `config`, `state` and `info` (seed, threshold, recipe) and is read with
`torch.load(..., weights_only=True)`.

## Tests

```
python -m unittest discover -s tests -v
```

Tested with Python 3.12.10, numpy 1.26.4, pandas 2.2.3, scipy 1.14.1 and PyTorch 2.6.0 (CPU).

## Citation

If you use this code or the weights, please cite the article (reference to be added on publication) and the
repository: https://github.com/ahalikoguz/single-camera-gait-events

## License

Code and weights: MIT (`LICENSE`); see Weights for the terms of the source datasets and pose estimators.
