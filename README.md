# multi-3di-synced-ir-capture

Two Ultraleap 3Di cameras record synchronised IR stereo of a hand from two sides. The pipeline pairs the
frames by timestamp, builds a fused 3D point cloud per frame, and fits the MANO hand model to it. The output
is a training dataset: IR image pairs with 3D hand labels that are more accurate than the Ultraleap device's
own tracking of the same frames.

Each 3Di is itself a stereo pair, so four images are captured per frame (2 cameras × left/right imager) at
~88 FPS.

## Where it stands

| | |
|---|---|
| Dataset v1.1 (`dataset_v1_1.json`) | 3 people (P01–P03), both hands, 61 sessions, 35,271 labelled frames, 10.6 GB of zips |
| MANO surface vs the fused cloud | 2.36 mm median per session |
| MANO labels vs hand-clicked joints (3D, 74 moments) | 10.6 mm median, against Ultraleap's 19.1 mm on the same joints |
| **Ultraleap + learned correction, on people never trained on** | **10.7 mm vs Ultraleap's 17.2 mm** (against the labels); **13.0 mm vs 19.1 mm** (against the clicked joints); better for every test person |
| Image-only model (ResNet-18 on the 4 IR views), people never trained on | 32.7 mm vs Ultraleap's 18.9 mm on the same metric: not there yet |

Phases 1 (capture and sync) and 2 (hand reconstruction) are complete. Phase 3 (the dataset and a model trained
on it) has its first result that beats Ultraleap's own tracking on people the model has never seen.

### The main result: correcting Ultraleap's tracking

[`tools/leap_correct.py`](tools/leap_correct.py) takes only what Ultraleap outputs at run time (its 21 joints,
expressed in the hand's own frame, plus left/right, confidence and palm width) and a small network predicts a
correction for each joint. `tools/apply_correction.py` applies the trained model (`models/leap_correct_v2.pt`) to any
recording and writes the corrected joints, in the labels' frame or in Ultraleap's own tracking space. It is trained on two people and tested on the third, for each of the three (leave one
person out); no images, about 3 minutes on a CPU.

| test person | Ultraleap | + correction | Ultraleap vs clicked joints | + correction vs clicked joints |
|---|---|---|---|---|
| P01 | 16.6 | **11.3** | 19.2 | **12.9** |
| P02 | 16.7 | **9.7** | 19.1 | **13.2** |
| P03 | 18.2 | **11.2** | 19.2 | **12.7** |
| mean | 17.2 | **10.7** | 19.1 | **13.0** |

Millimetres; median per test session against the MANO labels (as in `dataset_v1_1.json`), and median 3D distance
to joints clicked by hand in both cameras and triangulated. The gain is largest at the fingertips (31 → 17 mm
against the clicks). About 3 mm of it is a constant shift (Ultraleap's joints sit inside the bones, MANO's are
regressed from the surface); the rest depends on the pose.

On dataset v2 (P01's missing poses added) an ensemble of five such networks reaches **10.2 mm** (12.2 mm against the clicked joints); that is the live model `models/leap_correct_v2.pt`. For recordings, averaging it with a second ensemble that also reads the fused point cloud (`models/cloud_correct_v2.pt`) gives the best result: **9.98 mm** (12.1 mm against the clicks), better for every person; `tools/apply_correction.py` does this by default. 15 variants were compared ([STATUS.md](docs/STATUS.md)); more inputs (the second camera's tracking, neighbouring frames) did not help.

**Demo:** `tools/live_correct.py` shows Ultraleap's tracking and the corrected tracking side by side, live from the camera or replaying a recording against its labels. Three replay videos, each made with a model that never saw that person, are on the project Drive under `demo/`: P02 pinches 18.1 -> 10.8 mm, P03 free movement 17.5 -> 11.9 mm, P01 wrist rotation 24.1 -> 22.2 mm (a hard pose: Ultraleap's own errors there are not the usual bias).

Limits: the correction needs Ultraleap to be tracking the hand (93 % of frames). The MANO fits start from
Ultraleap's joints and keep a weak pull towards them, so the labels are not fully independent of Ultraleap; the
clicked joints are, and the result holds against them. Giving the correction the four IR images as well did not help (11.3 vs 11.5 mm in the same run). Three people is few: more people is the most direct way
to make both models generalise. Details: [STATUS.md](docs/STATUS.md), last two sections.

## Read next

- **[REPORT.md](docs/REPORT.md)** — the project report: setup, pipeline, label quality, models, what worked and what
  did not, limits and next steps, in one place.
- **[HANDOFF.md](docs/HANDOFF.md)** — start here to run anything. Setup, the files that are not in git, every
  command in order, and the known failure modes.
- **[PLAN.md](docs/PLAN.md)** — the milestones (M, N, P) with their exit criteria, and what each phase still owes.
- **[STATUS.md](docs/STATUS.md)** — every measured result, in the order it was measured.
- **[RECORD.md](docs/RECORD.md)** — how to record a new person (all 13 poses per hand, step by step) and how to
  train on the data, with the model improvements ranked by value for the time.
- **[RELATED_WORK.md](docs/RELATED_WORK.md)** — the papers this builds on (Ultraleap accuracy, MPJPE protocol, root-relative
  targets, hand-object occlusion, stereo/IR datasets) and what each means for this project.
- **`dataset_v1_1.json`** — the frozen dataset used for training: 3 people, 61 sessions, 35,271 labelled frames, one
  camera layout. `dataset_v1.json` (68 sessions, including 7 in an earlier layout) is kept for its baseline.
- **`dataset.json`** — one row per session: person, hand, poses, rig, FPS, frame count, surface error,
  packed zip. Read this for training splits rather than scanning folders.

## Repository layout

| Where | What |
|---|---|
| top level `*.py` | the pipeline, one script per step (capture, pair, fuse, fit, process, finish); they import each other, so they stay together |
| `tools/` | checks and helpers: rig check, clicking, evaluation, packing for the Drive, pruning; `leap_correct.py` (the Ultraleap correction); `run_notebook.py` + `ada_train.sbatch` (training on the Ada cluster) |
| `*.ipynb` | Kaggle notebooks: `fit_kaggle` (MANO fit), `train_kaggle_v1` (leave-one-person-out image model, also run on Ada), `train_kaggle` (original), `inspect_drive` |
| `dataset_v1_1.json`, `dataset_v1.json`, `dataset.json` | the frozen training sets, and the record of every session |
| `models/` | `leap_correct_v2.pt`: the Ultraleap correction (ensemble of 5) trained on dataset v2's three people (2 MB), used by `tools/apply_correction.py` and `tools/live_correct.py`; `leap_correct_v2_without_P0x.pt`: the same without one person, for fair replays of that person |
| `training_results/` | results of each training run (`results.json`; the image model's checkpoints are on the Drive) |
| `shapes/` | one MANO hand shape per person and hand (`P02_left.json`, ...) |
| `units/` | each camera's stereo calibration |
| `rig.json`, `config.json` | the current camera rig, and the camera names |
| `docs/` | HANDOFF, PLAN, STATUS, RECORD, RELATED_WORK |
| `logs/` | run logs (`process_*.log`, `finish_*.log`, ...): kept for the record, nothing reads them |
| not in git | `sessions/` (recordings), `fit_inputs/`, `drive_upload/`, `drive_hold/`, `labels/` (clicks), `mano/` (licensed model) |

## The short path

```
python capture_multi.py --duration 30 --notes "free slow"   # one recording at a time
python tools/rig_check.py                                   # gap <= 3 mm, else recalibrate the rig
python process.py --latest 6                                # pair, fuse, pack -> fit_inputs/<session>.npz
#   then fit on a Kaggle GPU with fit_kaggle.ipynb, download params.zip into fit_inputs/
python finish.py                                            # smooth, evaluate, pack -> drive_upload/<session>.zip
python dataset.py                                           # the table of every session in the dataset
python tools/leap_correct.py                                # Ultraleap + correction, leave one person out (CPU)
python tools/apply_correction.py sessions/<session>         # corrected joints of any recording -> corrected_joints.csv
python tools/live_correct.py                                # live demo: Ultraleap vs corrected (cam_A plugged in)
python tools/live_correct.py --replay sessions/<session>    # the same on a recording, with its labels
```

The image model trains with `train_kaggle_v1.ipynb`, on Kaggle or on the Ada cluster (`sbatch tools/ada_train.sbatch`;
see [RECORD.md](docs/RECORD.md)).

Fitting MANO costs about 1 s per frame on the CPU, so it runs batched on Kaggle (`fit_batch.py`,
`fit_kaggle.ipynb`). Everything else runs locally on Windows.

## Requirements

Windows, Python 3.11, Ultraleap SDK 6.2.0 (Gemini), and two 3Di cameras on separate USB 3 controllers.
`pip install -r requirements.txt` — PyTorch on the CPU is enough. **Close the Ultraleap Control Panel before
capturing**; with it open the frame rate drops to about 50 FPS.

## MANO licence

The MANO model is not in this repository and must not be committed to it. Register at
[mano.is.tue.mpg.de](https://mano.is.tue.mpg.de/), download the model yourself, put it in `mano/`, and run
`python tools/convert_mano.py`. On Kaggle, each person supplies their own MANO login as notebook secrets;
`fit_kaggle.ipynb` removes `mano/` before the output is saved.

Recordings (`sessions/`, ~3 GB per minute) and the packed dataset zips are not in git either — see the table
at the top of [HANDOFF.md](docs/HANDOFF.md) for how to get each one or regenerate it.
