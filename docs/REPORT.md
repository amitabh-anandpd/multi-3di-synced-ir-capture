# Two synchronised Ultraleap 3Di cameras: 3D hand labels, and a correction that beats Ultraleap's own tracking

*Project report, 2026-12-02. Every number here is measured; the full record, in the order it was measured, is
[STATUS.md](STATUS.md). People are pseudonymous (P01–P03).*

## Summary

Two Ultraleap 3Di cameras record the same hand from two sides, frame-synchronised. From their infrared stereo images
the pipeline builds a fused 3D point cloud of the hand in every frame and fits the MANO hand model to it. The result is
a labelled dataset: **71 recordings of 3 people (both hands, 13 poses each), 39,695 frames** with 3D hand joints. Those
labels are **10.6 mm** from joints clicked by hand in both cameras, where Ultraleap's own tracking is **19.1 mm** away.

On top of that dataset, a small network learns to **correct Ultraleap's tracking**. Tested on people it never saw,
it brings Ultraleap from **17.1 to 10.0 mm** from the labels (−42 %), and from **19.1 to 12.0 mm** from the
hand-clicked joints, which never involved Ultraleap or the training. For recordings, averaging it with a second correction that also reads the fused point cloud lowers this to **9.87 mm** (12.15 mm against the clicks), better for every person. It is better for every person and, on the
median, for every one of the 13 poses (least for grasping an object: 69 % of frames better), runs in about 1 ms per
frame, and works live (`tools/live_correct.py`).

A model that predicts the hand from the infrared images alone does not get there (32.7 mm against Ultraleap's 18.9 mm
on the same metric). Fed into the correction as extra inputs, the images and the point cloud are memorised rather
than learned with three people; the point cloud helps only as a second, separate model averaged with the first (above).
More people is the next step.

## 1. Setup

| | |
|---|---|
| Cameras | 2 × Ultraleap 3Di, each a stereo pair of infrared imagers (4 images per frame), ~88 frames per second |
| Arrangement | facing the hand from two sides; the left hand faces cam_A, the right hand cam_B |
| Software | Ultraleap SDK (LeapC) for images and its own hand tracking; Python, OpenCV, PyTorch, MANO |
| Compute | a Windows laptop for capture and processing; Kaggle (GPU) for MANO fitting; the IIIT Ada cluster for training |

## 2. Pipeline: from two cameras to 3D labels

1. **Capture and sync** (`capture_multi.py`, `pair_frames.py`). Both cameras stream at once; frames are paired by
   device timestamp, keeping pairs within half a frame (5.55 ms). At full rate 99.3–99.6 % of frames pair, with a
   median gap of about 0 ms. A physical test (a hand slapping a desk seen by both) put 5 of 5 events in the same or
   the adjacent frame pair.
2. **Calibration.** Each camera's own stereo pair (`calib_unit.py`) and the rig between the two cameras from a
   checkerboard (`calib_rig.py`), recorded at the start and end of every sitting.
3. **Depth and segmentation** (`depth.py`, `segment.py`). Stereo depth per camera, cut to the hand using Ultraleap's
   rough joints as a guide.
4. **Fusion** (`fuse.py`). Both cameras' hand points in one frame: a cloud of ~30,000 points per frame.
5. **MANO fit** (`fit_mano.py`, `fit_batch.py` on Kaggle). The MANO hand model, with a per-person hand shape measured
   from clicked joints, is fitted to each frame's cloud and smoothed over time. Median distance from the fitted surface
   to the cloud: **2.37 mm** (per session).
6. **Dataset** (`finish.py`, `dataset.py`). Each recording is packed with its images and labels; frozen manifests
   (`dataset_v1_1.json`, `dataset_v2.json`) fix exactly which recordings a result used.

**Dataset v2:** P01 25 recordings / 13,375 frames, P02 24 / 13,468, P03 22 / 12,852; every person both hands and the
same 13 poses (stills, slow and fast motion, pinches, finger counting, wrist rotation, grasping an object, edge of view).

### How good are the labels?

There is no motion-capture ground truth, so joints were **clicked by hand** in both cameras' images and triangulated
(74 moments, 1,212 joints, `tools/click_joints.py`, `tools/eval_clicks.py`). Median 3D distance to the clicks:

| joint | MANO labels | Ultraleap |
|---|---|---|
| fingertip | **9.4** | 31.3 |
| end joint | **9.0** | 20.3 |
| middle joint | **10.7** | 16.3 |
| knuckle | **11.2** | 17.6 |
| wrist | 20.6 | 19.6 |
| **all** | **10.6** | **19.1** |

The wrist is about 20 mm for both: the clicked wrist (where the hand meets the arm in the image) is a different point
from either model's wrist joint, so it is a landmark difference rather than an error of one method.

## 3. Models

**Evaluation protocol.** Leave one person out: train on two people, test on the third, for each of the three. The
checkpoint is chosen on the training people's last 20 % in time; the test person is never seen before the end. Frames
within one fitted step of a palm/back flip of the labels are dropped. Error = distance between predicted and label
joints; the headline is the median per test session of each frame's median over the 21 joints, the same way Ultraleap
was scored in the manifest. Every method is compared on the same frames with the same metric.

### 3.1 Image model (does not beat Ultraleap)

A ResNet-18 reading the four infrared images (256 × 256), trained on dataset v1.1 on Ada (`train_kaggle_v1.ipynb`).
Mean over joints and sessions, people never trained on:

| | P01 | P02 | P03 | mean |
|---|---|---|---|---|
| baseline | 39.1 | 34.3 | 36.3 | 36.6 |
| wrist-relative output + augmentation | 32.3 | 29.8 | 35.9 | 32.7 |
| Ultraleap, same frames and metric | 18.3 | 18.5 | 19.9 | 18.9 |

On held-out frames of the training people it reaches ~12 mm; on a new person 30–36 mm. With two training people per
fold it learns the people, not the hand.

### 3.2 Ultraleap correction (beats Ultraleap)

Instead of predicting the hand from scratch, correct what Ultraleap already outputs. Input: Ultraleap's 21 joints,
expressed in the hand's own frame (from its wrist and knuckles), plus its position and orientation, left/right, its
confidence and palm width. Output: a 3D offset for each joint in that same hand frame, added to Ultraleap's joints.
Network: two hidden layers of 256; the shipped model averages five of them (`tools/leap_correct.py`,
`models/leap_correct_v2.pt`, 2 MB). It only runs where Ultraleap tracks the hand (91 % of labelled frames).

**Result, dataset v2, people never trained on** (median mm per test session):

| test person | Ultraleap | **corrected** | Ultraleap (mean metric) | **corrected (mean metric)** |
|---|---|---|---|---|
| P01 | 16.5 | **11.0** | 18.3 | **13.3** |
| P02 | 16.7 | **9.2** | 18.5 | **11.5** |
| P03 | 18.2 | **10.5** | 19.9 | **12.3** |
| mean | 17.1 | **10.2** | 18.9 | **12.4** |

**Independent check against the hand clicks** (each frame corrected by a model that never saw that person):
Ultraleap 19.1 mm → corrected **12.2 mm**; fingertips 31.3 → 16.5, end joints 20.3 → 10.9. The labels themselves are
10.6, so the correction gets most of the way to the labels it learned from. (The labels start from Ultraleap's joints
and keep a weak pull towards them; the clicks do not, which is why this check matters.)

**By pose** (per-frame mean joint error, median over frames, all three people):

| pose | frames | Ultraleap | corrected | frames better |
|---|---|---|---|---|
| open still | 1,349 | 19.3 | **8.6** | 97 % |
| spread still | 1,109 | 18.8 | **10.0** | 100 % |
| pinch still | 1,397 | 18.3 | **10.3** | 100 % |
| free fast | 6,543 | 17.1 | **10.7** | 99 % |
| free slow | 4,264 | 17.3 | **11.2** | 98 % |
| open–close slow | 4,239 | 18.6 | **11.4** | 99 % |
| finger counting | 4,457 | 18.4 | **12.3** | 99 % |
| pinches each finger | 4,482 | 18.8 | **12.4** | 99 % |
| edge of view | 2,573 | 17.2 | **15.2** | 84 % |
| point still | 1,292 | 18.9 | **15.5** | 99 % |
| fist still | 1,353 | 21.7 | **16.3** | 100 % |
| grasping an object | 988 | 20.6 | **17.6** | 69 % |
| wrist rotation | 1,890 | 21.6 | **18.1** | 86 % |

The correction removes Ultraleap's consistent errors (its joints sit inside the bones and short of the fingertips),
so it helps most on open hands and ordinary motion. It helps least where the hand hides itself (fist, grasping, wrist
rotation): there Ultraleap's pose itself is wrong, and the correction sees nothing but that pose.

### 3.3 What was tried and not kept

All on dataset v2, same protocol (`logs/leap_correct_tuning_20261202.log`, STATUS.md). Median metric, mean of the three
people; the reference single network is 10.45 mm, the shipped ensemble 10.20.

| idea | result | why not |
|---|---|---|
| the four infrared images as extra input (Ada) | 11.3 vs 11.5 in the same run | within noise |
| the fused point cloud as extra input (PointNet; one network, 256 of 1,024 points per step) | 10.60 | per frame it ties the single joints-only network overall (12.2 vs 12.2) and is better on fists for every person (−0.6 to −2.3 mm) and on grasps (same sign, 4 sessions); better on the training people's own frames (8.6 vs 9.0) but not on a new person: it memorises the people |
| the second camera's tracking as extra input | 10.84 | over-fits |
| neighbouring frames (past / past and future) | 10.51 / 10.58 | no gain |
| hand-size normalisation / no position and orientation | 10.87 / 11.14 | position carries real information about Ultraleap's error |
| training only on labels far from flips; robust loss; smoothing | 10.68 / 10.76 / 10.34 | within noise |
| mirror augmentation (a left hand mirrored = a right hand) | 10.80 | partly transfers (17.1 → 14.7 on right hands from left data alone) but hurts with the real data |
| averaging both cameras' corrected hands, live | 13.1 vs 10.8 for cam_A alone | the camera seeing the back of the hand is much worse |
| ensemble of 5 + more regularisation | 10.20 | superseded by the bone-length loss |
| per-person shape features (Ultraleap's bone lengths over the recording) | 10.74 | over-fits: two training people = two shapes |
| **ensemble of 5 + more regularisation + bone-length loss** | **10.00** | **kept** (the live model; clicks 12.03; averaged with the cloud ensemble for recordings: 9.87) |

The common thread: on held-out frames of the training people every model reaches ~9–10 mm, and on a new person only
~1 mm worse. What remains is label noise and what Ultraleap's joints cannot show. Inputs that could show more (images,
clouds, a second view) need more than three people to generalise.

### 3.4 Two-stage: joints correction + point-cloud correction (best, for recordings)

On Ada at full settings (512 points per step, 40 epochs; `tools/ada_cloud.sbatch`), a five-network cloud ensemble
ties the joints ensemble (10.19 vs 10.20 mm) but makes different errors: better on grasp, point, edge of view and
fist, worse on wrist rotation and finger pose. A smaller network or stronger augmentation did not help (10.81,
10.69). **Averaging the two ensembles beats both on every headline measure and for every person:**

| | P01 | P02 | P03 | mean | mean metric | wrist-rel | vs clicks |
|---|---|---|---|---|---|---|---|
| joints ensemble (live model) | 10.9 | 9.2 | 10.5 | 10.20 | 12.35 | 11.25 | 12.24 |
| cloud ensemble | 10.8 | 9.2 | 10.6 | 10.19 | 12.39 | 11.45 | 12.40 |
| **average of both** | **10.7** | **8.9** | **10.3** | **9.98** | **12.16** | **11.18** | **12.14** |
| **the same, both trained with a bone-length loss (current)** | **10.5** | **8.8** | **10.3** | **9.87** | **12.15** | **11.18** | **12.15** |

Frame by frame it is better in 70 % of frames and in 53 of the 69 test sessions (with the bone-length loss added to both: 9.87 mm, better than the live model in 69 % of frames, 55 of 69 sessions; level against the clicks, 12.15 vs 12.03); fist −0.9 mm, grasping −0.8, point
−0.6, edge −0.4; wrist rotation and pinch unchanged. It needs the fused cloud, so it is used for recordings
(`tools/apply_correction.py`, default; the cloud adjustment is interpolated between the fused frames, with no added
jitter), while live mode keeps the joints-only correction (the cloud would need stereo depth and fusion per frame).
With three people, the cloud on its own still over-fits; combined with the joints model, its errors on curled hands
are what it adds.

### 3.5 Four people and local point-cloud refiners (best, for recordings)

Dataset v3 adds P04 (83 sessions, 46,771 frames). One P04 take had its palm/back labels flipped (a flat spread hand is
nearly mirror-symmetric to the cloud and Ultraleap seeds the fit); it was found with an overlay and the clicks and is
excluded. A second stage, `tools/tip_cloud_refiner.py`, looks only at the fused-cloud points within 50 mm of each
corrected joint (in the hand frame) and lets every point vote an offset plus a weight (Point-to-Point regression, Ge et
al. 2018). Two such refiners are used: one trained on the five fingertips, one on all 21 joints (used on the 16 non-tip
joints at half strength). Held-out people, mm:

| | P01 | P02 | P03 | P04 | mean | clicks, all | clicks, tips |
|---|---|---|---|---|---|---|---|
| Ultraleap | | | | | 17-19 | 20.7 | 33.7 |
| joints correction | 11.03 | 8.98 | 10.12 | 12.78 | 10.73 | 13.1 | 18.2 |
| blend with the whole-hand cloud model | 10.66 | 8.94 | 9.64 | 12.66 | 10.48 | | |
| joints + fingertip refiner | 10.07 | 8.43 | 9.15 | 12.43 | 10.02 | 12.1 | 11.4 |
| **joints + 21-joint refiner (non-tips, x0.5) + fingertip refiner (current)** | **8.52** | **7.66** | **8.26** | **10.72** | **8.79** | **11.6** | **11.4** |
| the labels themselves | | | | | | 11.2 | 10.9 |

The corrected hand is now 0.4 mm from the labels' own distance to the clicks. The 21-joint refiner alone is better on
the labels (9.10) but worse at the clicked fingertips (13.7): the tip-only refiner finds the real fingertip best, so each
refiner is used where the clicks say it is best. With four people the whole-hand cloud model beats the joints model on
its own (10.57 vs 10.73), but once the local refiners read the cloud, the blend adds nothing (clicks 11.7 vs 11.6) and is
off by default (`--blend`). Not kept: angle and palm losses, shape conditioning from Ultraleap bone lengths,
per-person offset calibration, HaMeR off the shelf, 10 mm jitter for voting. All scored with
`tools/score_variants.py` (labels) and `tools/leap_correct.py --external` (clicks).

## 4. Using it

| tool | what it does |
|---|---|
| `tools/apply_correction.py <session>` | corrects every frame of a recording → `corrected_joints.csv` (raw and corrected, cam_A's frame or Ultraleap's own coordinates); joints + point-cloud blend where the recording has a fused cloud |
| `tools/live_correct.py` | live demo: Ultraleap (red) and the model's output (green) side by side, from the camera and from the side |
| `tools/live_correct.py --replay <session>` | the same on a recording, with the label (blue); uses a model that never saw that person |

![Replay of P02's right-hand pinches with a model that never saw P02: green (model output) follows blue (label), red (Ultraleap) is off; 11.2 vs 18.5 mm so far](figures/replay_P02_pinches.png)

*Replay of P02 (right hand, pinching each finger), corrected by a model trained only on P01 and P03. Green, the
model's output, lies along blue, the label; red, Ultraleap, sits short of the fingertips and off in depth.
Running error at this point: Ultraleap 18.5 mm, model 11.2 mm.*

**Live** (both cameras): low latency (about 28 ms from Ultraleap's frame to the screen); the right hand is corrected in
95 % of frames, using whichever camera names it correctly. The model costs about 1 ms per frame on a laptop CPU.

## 5. Limitations

- **Three people.** Both the frame target (≥ 30,000) and the per-person protocol are met, but generalisation is limited
  by the number of people; the image and cloud models fail for this reason.
- **The correction needs Ultraleap.** It cannot fix a hand Ultraleap does not track (it loses the hand while grasping
  an object: 8 s and 6 s gaps in the live test) or calls the other side (a mirrored skeleton), and gains least on
  poses Ultraleap gets badly wrong (fist, grasp, wrist rotation).
- **Labels are not ground truth.** 10.6 mm from hand clicks; worse within a step of a palm/back flip of the fit (108
  flips in dataset v2, not yet repaired); the wrist joint is a different landmark from the clicked one.
- **The rig must stay put.** The second camera is used through a checkerboard calibration; a moved camera needs a new
  board recording.
- **"Fingertip" means MANO's tip point**, the end of the finger, so in a real pinch the two tips are ~25–35 mm apart.

## 6. Next steps

1. **More people** (P04, P05) with the frozen protocol, adding right-hand stills facing cam_A. Then the same commands
   retrain everything (`tools/leap_correct.py`, `tools/ada_folds.sbatch`), and the point-cloud model is worth trying
   again: it already helps on fists and grasps.
2. **Retakes** of the weakest takes (grasping, wrist rotation).
3. **Repair the palm/back flips** of the fits from clicks: cleaner labels where they are worst.

## 7. Reproduce

```
python capture_multi.py --duration 30 --notes "P04 left open still"   # record (docs/RECORD.md: all 13 poses)
python process.py --latest 13                                         # pair and fuse (a new person stops here)
python tools/click_joints.py --person P04 --hand left --poses open spread --per 8   # click the stills: hand shape
python process.py --no-fuse --latest 13                               # shape from the clicks, pack for the fit
#   fit on Kaggle with fit_kaggle.ipynb, then:
python finish.py                                                      # smooth, evaluate, pack the dataset zips
python tools/leap_correct.py --manifest dataset_v2.json --ensemble 5 --dropout 0.3 --wd 1e-2 --bone-w 1   # evaluate
python tools/leap_correct.py --manifest dataset_v2.json --ensemble 5 --dropout 0.3 --wd 1e-2 --bone-w 1 --save-model models/leap_correct_v2.pt
python tools/live_correct.py --hand right                             # live demo, both cameras
```

Setup, data locations and failure modes: [HANDOFF.md](HANDOFF.md). Recording protocol: [RECORD.md](RECORD.md).
Milestones: [PLAN.md](PLAN.md). Every measurement: [STATUS.md](STATUS.md).
