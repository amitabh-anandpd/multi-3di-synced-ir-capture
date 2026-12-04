# Handoff (updated 2026-12-04)

Two Ultraleap 3Di cameras record synced IR stereo of a hand; the pipeline fuses a 3D hand cloud per frame, fits MANO
to it, and packs labelled frames into a dataset. On top of it, a small network corrects Ultraleap's own tracking:
about 10.7 mm vs Ultraleap's 17-19 mm on people it never saw (live, four people in dataset v3), and 8.79 mm for
recordings, where two local point-cloud refiners move each joint to the fused cloud around it (hand clicks: 11.6 mm,
the labels themselves 11.2, Ultraleap 20.7). **Read [REPORT.md](REPORT.md) first** (the whole project in one
place), then this file to run anything. [STATUS.md](STATUS.md) has every measurement in order, [PLAN.md](PLAN.md) the
milestones and what is open, [RECORD.md](RECORD.md) how to record a person and train.

## Where the data is

Everything heavy lives on the shared Google Drive folder **`3d fist reconstruction/`**, not in git:

| Drive | What | Size |
|---|---|---|
| `sessions/` | the packed dataset: one zip per recording (labelled frame pairs, both cameras, MANO labels, tracking, rig) | 78 zips, ~12 GB (v2 uses 71) |
| `dataset_v1.json`, `dataset_v1_1.json`, `dataset_v2.json` | frozen manifests: which recordings a result used (also in git) | |
| `raw_archive/P01`, `P02`, `P03` | the full raw recordings (all frames, `frames.bin`), hash-checked against the originals | ~130 GB |
| `labels/` | hand-clicked joints (`labels/joints/`) and hand-painted masks | small |
| `fit_inputs/` | the packed inputs and outputs of the Kaggle MANO fits | |
| `checkpoints/` | the image models (`v1_baseline`, `v1_1`) | |
| `demo/` | replay videos (`*.mp4`) and the live-test logs (`live_logs/`) | |

On this laptop, not in git: `sessions/` (recordings; **raw frames pruned** for P01's 2026-12-01 sessions, P02 and
P03: their `fused/`, `mano/`, `tracking.csv`, JSON files stay, so everything except re-fusing and re-packing still
runs; restore from `raw_archive/` when needed), `drive_upload/` (the dataset zips), `units/*_dense_800_1.5_256.npz`
(dense rectification maps: `python tools/dense_map.py` with both cameras plugged in), `labels/`, `raw_archive/`.

**MANO** is licensed: register at mano.is.tue.mpg.de, put `MANO_LEFT.pkl` / `MANO_RIGHT.pkl` in `mano/`, run
`python tools/convert_mano.py`. Never commit or share these files.

In git: `units/*.json` (per-camera calibration), `rig.json` (cam_B relative to cam_A), `shapes/<person>_<hand>.json`
(MANO hand shape per person and hand), `dataset.json` (every recording), the manifests, `models/` (the correction).

## Setup

- Windows, Python 3.11, Ultraleap SDK 6.2.0 (Gemini); Windows Python, not WSL. `pip install -r requirements.txt`.
- Cameras: cam_A = serial …6195, cam_B = …6230 (`config.json`), on separate USB 3 controllers.
  `python list_devices.py` must see both; if not, reseat the cable and restart the Ultraleap service.
- **While recording:** Ultraleap Control Panel closed (else ~50 FPS), laptop plugged in, power plan *High performance*
  (Balanced alone cost ~10 % FPS), nothing copying or syncing, matte surface (a glossy desk mirrors the hand in IR).
- **Rig:** `rig.json` is from board `sessions/2026-12-01_170713` (65 views, corner residual 2.87 mm). If either camera
  moves at all: record a 40 s board session (25 mm squares, held still ~1 s per pose, moved through the whole hand
  space), `python pair_frames.py <board>`, `python calib_rig.py <board>`, and check a short hand recording with
  `python tools/rig_check.py` (gap ≤ 3 mm). Live mode also shows how far apart the two cameras put the wrist.

## Record a person -> dataset

The protocol is fixed (RECORD.md, PLAN.md P4: 13 poses per hand, notes exactly `"<Pxx> <left|right> <pose>"`, a board
at the start and the end, left hand facing cam_A, right hand facing cam_B; for the next person also add right-hand
stills facing cam_A, which the live demo showed are missing).

```
python capture_multi.py --duration 30 --notes "P04 left open still"   # one take at a time; check the side
python process.py --latest 13                                         # pair + fuse; a new person stops here
python tools/click_joints.py --person P04 --hand left --poses open spread --per 8   # shape from clicked stills
python process.py --no-fuse --latest 13                               # fit the shape from the clicks, pack
#   Kaggle: upload the fit inputs, run fit_kaggle.ipynb, download params.zip into fit_inputs/
python finish.py                                                      # smooth, evaluate, pack -> drive_upload/
python dataset.py                                                     # the table of every recording
```

Then upload the new zips to the Drive's `sessions/` with `rclone copy` (never `rclone sync`), freeze a new manifest
(`dataset_v3.json`, as `dataset_v2.json` was made: v2 + the new recordings), and archive + prune the raw recordings:
`rclone copy` to `raw_archive/<person>`, `rclone check --one-way`, then `python tools/prune_raw.py <person>` (dry run)
and `--delete`.

## Train and evaluate

**The Ultraleap correction** (CPU, minutes; the shipped model):

```
python tools/leap_correct.py --manifest dataset_v2.json --ensemble 5 --dropout 0.3 --wd 1e-2 --bone-w 1          # leave one person out
python tools/leap_correct.py --manifest dataset_v3.json --b-fallback --ensemble 5 --dropout 0.3 --wd 1e-2 --bone-w 1 --save-model models/leap_correct_v3_1.pt
python tools/leap_correct.py ... --save-model models/leap_correct_v2_without_P01.pt --exclude-person P01   # for fair replays
```

It pairs Ultraleap's joints with the labels once (cached; `--cache` folder) from `sessions/`, or from
`drive_upload/<session>.zip` for recordings not on disk. Results: per person, against the hand clicks, by pose, hand
and camera. Other options it has were all tried (STATUS.md, "15 variants"); `--external <folder>` scores another
model's predictions the same way.

**The point-cloud correction** (GPU; averaged with the above for recordings): `python tools/cloud_prep.py --pairs <leap_correct cache>/pairs_dataset_v2.json.npz` (crops), then on Ada `sbatch tools/ada_cloud.sbatch` (controlled variants, leave one person out) and `sbatch tools/ada_cloud_final.sbatch` (-> `models/cloud_correct_v2.pt`); score with `leap_correct.py --external` and compare frame by frame with `tools/compare_models.py`.

**Local point-cloud refiners** (GPU, Ada; the recordings model): `python tools/tip_cloud_prep.py --manifest dataset_v3.json --joints tips|all` (the cloud points near each joint, from the leap_correct predictions), then `sbatch --export=ALL,DATA=...,VARIANTS="name|--no-cam --vote --sub 128 [--apply <every-frame file>] [--final models/...pt]" tools/ada_tips.sbatch`; `tools/score_variants.py` compares combinations on the held-out predictions in seconds, `leap_correct.py --external` adds the hand clicks. Models: `models/tip_refiner_v3.pt` (fingertips), `models/joint_refiner_v3.pt` (21 joints).

**The Ultraleap-free cloud model** (GPU, Ada; frames where Ultraleap names the wrong side or sees nothing): `python tools/free_prep.py` (-> `training_results/cloud/free_v3.npz`), then `sbatch tools/ada_free.sbatch` (leave one person out, and `--final models/free_v3.pt`). Its own refiner: `tools/free_to_pred.py --which cloud_only|wrong`, `tip_cloud_prep.py --joints all` on that, `ada_tips.sbatch` (-> `models/free_j21_refiner_v3.pt`); score any `--apply` output with `tools/score_apply.py`.

**Use it:** `python tools/apply_correction.py sessions/<session>` (-> `corrected_joints.csv`; joints correction, then the 21-joint refiner on the non-tip joints at half strength and the fingertip refiner on the tips where the recording has a fused cloud; `--blend` adds the whole-hand cloud model, `--no-cloud` for joints only; frames with a fused cloud but no Ultraleap hand of the recording's side get the free model, `--no-free` to leave them out, `--free-tips` to refine its fingertips, opt-in until checked on P05),
`python tools/live_correct.py --hand right` (live, both cameras), `--replay sessions/<session>` (with labels).

**Image models** (GPU): `train_kaggle_v1.ipynb` on Kaggle (Drive access through an rclone token secret, RECORD.md) or
on Ada (IIIT cluster, `ssh ada-gw1.iiit.ac.in`): `sbatch tools/ada_train.sbatch` (folds one after another), or
`tools/ada_folds.sbatch` (3 GPUs, folds in parallel; fastest: copy the zips from a PC straight into the node's
`/scratch` while the job waits, see its header). `tools/leap_images.py` (Ultraleap + images) and
`tools/cloud_prep.py` + `tools/cloud_correct.py` (point cloud) are the experiments that did not beat the correction.

## Known failure modes

- **Ada:** nodes gnode011, 012, 066, 069 gave PyTorch no usable GPU or hung (excluded in the sbatch files); the Drive
  can throttle to ~1.5 MB/s (copy from a PC instead); `sbatch --wrap` runs `sh`, not bash; Ada needs the campus
  network or VPN.
- **Ultraleap names the wrong hand:** a camera seeing the hand from behind often calls a right hand "left" (and its
  skeleton is mirrored). Tools keep only tracking of the recording's side; live mode needs `--hand` and then falls
  back to the other camera.
- **Grasping:** Ultraleap loses a hand holding an object (start each grasp take without the object, hand open ~4 s).
- **Palm/back flips** of the MANO fit (108 in v2): training drops frames within one step of a flip; not repaired.
- **Pinch:** MANO's fingertip point is the end of the finger, so in a real pinch the two tips are ~25–35 mm apart.
- Pruned recordings cannot be re-fused or re-packed until their raw frames are restored from `raw_archive/`.

## Next steps

1. **P05** with the same protocol (P04 done 2026-12-03: dataset v3, four people); retrain the joints model and both refiners.
1b. **Ultraleap dependence** (done 2026-12-04, STATUS.md): cam_B fallback adopted (v3_1); the free model covers wrong-side frames (47.9 -> 23.0 mm held out); a large-start refiner helps it slightly (opt-in `--free-tips`) but not the correction's hard frames. Left: check `--free-tips` on P05; MANO fit without the Ultraleap seed as a fallback for recordings (needs a flip check).
2. Retakes: P02 left grasping (required), P03 left grasping, thin wrist-rotation and grasp takes (PLAN.md).
3. Repair the palm/back flips from clicks (`tools/click_joints.py --switches N`).
