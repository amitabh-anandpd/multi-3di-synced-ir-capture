# Build Plan — Phase 1 (capture + sync)

Two capture modes, built in this order:
- **Simultaneous**: all units stream at once and frames are grouped by timestamp. Built first.
- **Sequential**: one unit at a time, others off. Static scenes only. Built later (M8).

Each milestone has an exit check. Don't start the next one until it passes.
Record results in `STATUS.md` as you go.

---

## M0 — Setup (manual)
- Install the Ultraleap tracking software on Windows. Record the exact version.
- Plug both 3Dis into separate USB 3 ports, ideally on separate controllers.
- Create a Python venv and `requirements.txt` (numpy, opencv-python, LeapC bindings).

**Exit:** both units show up in the Ultraleap control panel at the same time.

## M1 — Bindings + two-camera spike (the risk gate)
- Install the LeapC Python bindings (`ultraleap/leapc-python-bindings`).
- Write a throwaway script `spike_two_cams.py`:
  - open a multi-device-aware connection
  - list devices and their serials
  - subscribe to each device and enable the images policy for each one
  - for 10 s, print `device, frame_id, device_ts, LeapGetNow()` and per-device FPS
- If the bindings are missing the per-device calls, add the cffi declarations ourselves.
- Check every API name against the installed SDK headers. Don't guess.

**Exit:** both devices deliver image frames concurrently, at close to the FPS each gets alone.
If not, stop and fix it (USB ports, SDK version) before going on.

## M2 — `list_devices.py` + `config.json`
- Map serial → `cam_A`, `cam_B`, … Keep existing entries and add new serials at the end.

**Exit:** after unplugging and replugging, the same serial still gets the same name.

## M3 — `capture_multi.py` (simultaneous)
- The callback only copies the buffer and puts it on a queue. A writer thread saves it.
- Per frame, save the L/R images, frame_id, device_ts, host_ts (`LeapGetNow()`), and the queue depth.
- Save the distortion map once per device per session, and again whenever its version changes.
- Session layout as in CLAUDE.md. Write `session.json` (cameras, serials, SDK version, notes).
- Flags: `--duration`, `--cams`.

**Exit:** a 60 s two-camera session produces a clean folder, and queue depth stays bounded.

## M3b — Depth preview (early check of phase 2)
- From one captured frame of one camera: undistort with the saved distortion map into one shared
  virtual pinhole camera (the imagers are parallel, so the pair comes out rectified), run OpenCV
  StereoSGBM, convert disparity to depth with the baseline from the LeapC extrinsics, and write a `.ply`.
  Implemented as `depth_preview.py`.
- View it in CloudCompare or MeshLab.
- Throwaway script. It answers whether 3Di stereo depth is usable before phase 2 relies on it.

**Exit:** a `.ply` of a known object at 20–50 cm that looks right, with its size roughly correct.

## M4 — Stream health (`tools/stream_health.py`)
- Per camera: FPS, frame_id gaps (drops), timestamp jitter. Read from `frames.csv`.
- Run each unit alone, then both together. Compare.

**Exit:** both together lose under ~5 % FPS vs. alone, with no systematic drops. Numbers go in STATUS.md.

## M5 — `pair_frames.py`
- Take a reference camera and find the nearest-timestamp frame on every other camera.
- Write `groups.json`. Print a histogram of the time gaps. Drop groups with a gap over half a frame period.

**Exit:** the gap distribution is measured and recorded.

## M6 — Physical sync test (`tools/check_sync.py`)
- Make a sharp event (clap, or a hand slapping the table) and detect the brightness spike per camera.

**Exit:** the event lands in the same group, or in adjacent groups within the expected error.

## M7 — Interference (`tools/interference.py`)
- At 180° and at 90°: A alone vs. A with B on. Use multi-second runs.
- Report mean brightness, % saturated pixels, and flicker over time. Save example frames.

- Once the mounting angle is chosen, mount the rig rigidly and record one ordinary session of a
  printed checkerboard moved through the shared view. Phase 2 calibrates the extrinsics from it,
  so no code is needed now. Recalibrate if the rig moves.

**Exit:** the result per angle is recorded, which decides whether simultaneous is usable for each
geometry. A calibration-board session is recorded on the final rig.

## M7b — Merge check (`tools/merge_check.py`)
- Find the board corners in 3D from each camera's stereo pair, then fit the rigid transform between
  the cameras from the M7 calibration session.
- Apply it to a separate session of a static rigid object. Write a merged `.ply` for MeshLab and
  measure the gap between the two clouds where they overlap.

**Exit:** median gap of about 5 mm or less at 30–45 cm (starting target, revisit with real data).

## M8 — Sequential mode (later)
- `capture_multi.py --sequential`: capture each camera in turn while the others are paused or off.
- First find out whether LeapC can pause a single device's LEDs. If it can't, fall back to
  unplugging with a prompt.
- Same session layout, so pairing and later phases don't change.

**Exit:** a sequential session of a static scene, with no interference visible.

---

## Phase 1 done
M0–M7b pass, M8 works, and STATUS.md holds: FPS alone vs. together, the sync gap distribution,
the physical sync result, interference per angle, and the merge gap.

---

# Build Plan — Phase 2 (hand reconstruction)

Goal: a merged hand point cloud per frame from both cameras while the hand moves (simultaneous
capture, 90 FPS), then a MANO hand model fitted to it (pose + shape per frame).

Starting point (STATUS.md): 90° rig, merge gap 4.4–5 mm on static boxes with `--depth-fit`; each
3Di's depth has an effective baseline of ~71 mm and a ~3 px disparity offset; the cameras run up to
half a frame (5.6 ms) apart; the 64×64 distortion map leaves ~2 px row error between L and R.

Same rules as phase 1: each milestone has an exit check, results go in STATUS.md.

---

## N0 — Per-unit stereo calibration (`calib_unit.py`)
- From the board sessions, calibrate each 3Di's left–right pair properly: the rotation between the
  imagers (the toe-in behind the disparity offset) and any focal/centre correction, on top of LeapC's
  distortion map.
- Replace the 64×64 map with a dense one from `LeapPixelToRectilinearEx` (or refine it from the board)
  so rows line up.
- Save per serial in `units/<serial>.json`; it belongs to the device, not the rig.

**Exit:** on a board session not used for fitting, squares measure within ±1 % (p10–p90) across the
view at 20–50 cm, and the L/R row error is under 0.5 px.

## N1 — Rig calibration (`calib_rig.py` → `rig.json`)
- Move the board-corner and transform code out of `tools/merge_check.py` into a module.
- A board session gives `rig.json`: camera poses in cam_A's frame, the board session id, the unit
  calibrations used, and the residuals. Recalibrate whenever the rig moves.
- `merge_check.py` and later tools read `rig.json`.

**Exit:** board corner residual between cameras median ≤ 2 mm; merge gap on a static matte object
≤ 3 mm.

## N2 — Record hand sessions + Ultraleap tracking
- Rig at 90°, both cameras ~25 cm from the hand space (fingers are thin; depth error grows with
  distance squared), matte cloth on the desk, nobody else in view, Control Panel closed.
- `capture_multi.py` also saves LeapC's own hand tracking per device (joints, palm, confidence) next
  to the images. It costs nothing and gives a hand box and a pose to start from.
- Protocol: a still open hand, a set of still poses (fist, pinch, spread, point), then slow and fast
  motion. 10–20 s each.

**Exit:** sessions recorded at ≥ 88 FPS on both cameras, tracking saved, hand inside both views.

## N3 — Per-frame depth (`depth.py`)
- One frame per camera (no multi-frame median: the hand moves). SGBM tuned for hands; run offline.
- Restrict matching to the hand region (N4) to save time and cut background noise.

**Exit:** on still-hand frames, ≥ 70 % of hand pixels get depth, and the single-frame cloud is within
2 mm (median) of the 10-frame median cloud. Time per frame recorded.

## N4 — Hand segmentation
- Start from the Ultraleap hand box, then keep pixels that are bright in IR (skin is) and within a
  depth band around the palm. Remove the arm past the wrist using the tracked wrist joint.

**Exit:** mask IoU ≥ 0.9 against 20 hand-labelled frames per camera.

## N5 — Motion between the cameras' exposures
- At 1 m/s a 5 ms gap moves the hand 5 mm. Measure the gap's effect first (still vs moving hand).
- If it matters: move cam_B's cloud to cam_A's time by interpolating between its two neighbouring
  frames (optical flow on the IR images, or per-point motion from the tracked joints).

**Exit:** merge gap on moving hands ≤ the still-hand gap + 1 mm.

## N6 — Fused hand cloud (`fuse.py`)
- Per frame: both clouds into cam_A's frame (`rig.json`), outlier removal, optional ICP refinement
  limited to a few mm / degrees, written to `<session>/fused/<frame>.ply` (or one `.npz`).

**Exit:** on a still hand, cloud-to-cloud gap median ≤ 3 mm and both cameras cover the back and the
side of the hand; a moving sequence plays back without visible doubling.

## N7 — MANO fit (`fit_mano.py`)
- Manual first: register at mano.is.tue.mpg.de and download the model (licence); add PyTorch +
  `smplx` (or `manotorch`) to requirements.
- Shape: fit once per person from the still poses. Pose: per frame, start from the previous frame or
  the Ultraleap joints; minimise point-to-surface distance + joint-angle prior + temporal smoothness.

**Exit:** median point-to-mesh distance ≤ 3 mm on still poses and ≤ 5 mm on motion, with no visible
jitter. MANO finger lengths within 5 mm of ruler measurements of the person's hand.

## N8 — Evaluation
- Compare MANO joints with Ultraleap's tracking and with the ruler measurements; check the result
  per pose type and per speed.

**Exit:** the numbers are in STATUS.md, with the poses and speeds where it fails.

---

## Phase 2 done
N0–N8 pass: per-frame fused hand clouds and MANO fits for moving hands, with accuracy recorded.

---

# Build Plan — Phase 3 (a training dataset, and a model trained on it)

Goal: IR image pairs from both cameras with 3D hand labels (MANO fits) that are trustworthy, from several
people and both hands, packed for `train_kaggle.ipynb`; then a model that predicts the hand from the images
better than Ultraleap's own tracking does.

Starting point (2026-11-12, STATUS.md N8/N9): 13 fitted sessions, one person's left hand, ~5,800 labelled frame
pairs (1.7 GB of zips in `drive_upload/`). MANO surface 2.4–2.6 mm from the fused cloud; MANO vs LeapC joints
9–13 mm with the mean offset removed; no ground truth for the joints yet. Fitting runs on Kaggle
(`fit_batch.py`, `fit_kaggle.ipynb`). The cameras were moved twice in one evening, each time costing a
recalibration or the recordings.

Same rules: each milestone has an exit check, results go in STATUS.md.

---

## P0 — Consistent hand orientation in the fits (`fit_batch.py` repair)
- A flat hand seen edge-on fits almost as well with palm and back swapped; the batched fit switched 9 times
  (wrist rotation, free fast). `--post` already smooths each stretch between switches separately (worst frame
  7.8 mm), and the joints change little at a switch.
- First repair tried (2026-11-12, `fit_batch.py --repair`, off by default): forcing a switch-free orientation fitted
  the surface better (2.77 → 2.54 mm) but moved the joints from 18 to 37 mm from LeapC's and made a new switch: the
  hand really turns there. Decide with P2's hand-clicked keypoints which side is right, then repair by that.

**Exit:** at every remaining switch, the kept side is the one closer to the hand-clicked keypoints; worst frame
≤ 5 mm from the cloud.

## P1 — The rig stays put, and every session proves it
- Mount both cameras rigidly (clamps / screwed to a board); mark their positions.
- `tools/rig_check.py <session>`: fuse the first ~150 frames of a hand recording and print the same-surface
  gap. Run it on the first hand recording of every sitting before recording more.
- A board session at the start and the end of every sitting, and right after any bump. Each hand session keeps
  its own rig (`<session>/rig.json`, pinned by process.py; `tools/set_rig.py` assigns a board's rig), so a moved
  camera only costs a recalibration, never a re-recording.
- (Tried 2026-11-12: rig from both cameras' LeapC palm paths — 7–36° off, not usable. A MANO-based self-calibration
  would be the software route; not planned now.)

**Exit:** every session that goes into the dataset has a rig check ≤ 3 mm recorded next to it.

## P2 — How good are the labels? (no ground truth yet)
- Paper test: white A4 on a dark book, still and tilted; measure the fused paper's size per camera and fused.
  Settles whether bright edges (and so fingertips) are inflated, and by how much.
- Camera hold-out: fit MANO to cam_A's points only, measure how far cam_B's points are from it (and back).
  Shows how much a fit is trusted where only one camera sees the hand.
- Hand-clicked 2D keypoints: `tools/click_joints.py` (21 joints, 2 frames per camera per fitted session = 52
  frames; hidden joints skipped) and `tools/eval_clicks.py` (MANO's and LeapC's joints projected into the clicked
  camera exactly as fused, error in px and mm). Done 2026-11-19: all 46 sessions (P01 + P02) clicked, 191 frames,
  3,300 joint observations. The board edge test (`tools/paper_edge.py`) gave stereo edges +5–8 mm (STATUS.md).

**Exit: done.** MANO beats LeapC on every joint type, overall 11.0 mm vs 14.3 mm median, and the fingertip
question is answered the opposite way from the edge-inflation worry: MANO's tip is the *best*-tracked joint
(9.0 mm) and more than twice as good as LeapC's (18.6 mm), so no correction is applied. The wrist is the clear
outlier (20.9 mm) and is now the open question (see STATUS.md). A new discrepancy surfaced on P02's thumb and
middle finger — see STATUS.md, "click-derived finger lengths disagree with the shape fit".

## P3 — One command per step
- `process.py <sessions>`: pair → fuse → pack (`fit_inputs/`), with the rig check and FPS in the log.
- `finish.py`: unpack Kaggle's params.zip → smooth → evaluate → `pack_drive.py`.
- `dataset.json`: one row per session — person, hand, poses, rig board session, FPS, rig check, frames,
  surface error, packed zip. The training notebook can read it for splits.

**Exit:** a new recording becomes a Drive-ready zip with two commands and one Kaggle run; `dataset.json` lists
every session.

## P4 — More people, both hands
- A MANO shape per person and hand: `shapes/<person>_<side>.json` from that person's still poses (replaces the
  single `mano_shape.json`; every tool takes the session's person and hand from dataset.json; `process.py` fits a
  missing shape from the still sessions it is given). Right-hand fitting (MANO_RIGHT) tested.
- **Protocol, frozen 2026-11-30 (P03 onwards; the same for every person so people compare fairly).** Notes are
  `"<Pxx> <left|right> <pose>"`, exactly as below; tools read the person, hand and pose from them.

  | # | pose | s | why / how |
  |---|---|---|---|
  | 1 | open still | 10 | shape measurement: every joint visible (6 of 6 measurements per clicked moment) |
  | 2 | fist still | 10 | curled pose |
  | 3 | pinch still | 10 | thumb-finger contact |
  | 4 | spread still | 10 | shape measurement, fingers wide apart (5.8 of 6) |
  | 5 | point still | 10 | one finger extended |
  | 6 | open close slow | 30 | |
  | 7 | finger counting | 30 | |
  | 8 | pinches each finger | 30 | |
  | 9 | wrist rotation | 30 | SLOW; never stop edge-on to both cameras (P01's both excluded, P02 left failed twice) |
  | 10 | grasping object | 30 | start WITHOUT the object; the same matte object for everyone (shiny ones reflect the IR LEDs) |
  | 11 | free slow | 30 | |
  | 12 | free fast | 30 | fused every 2nd frame |
  | 13 | edge of view | 30 | slow, near the edges of both views |

  Per sitting: a board at the start and at the end (and after any bump); left hand facing cam_A, right hand facing
  cam_B (the camera that names that hand correctly); each take starts with the hand open and still ~4 s so the
  tracker locks on. Laptop plugged in, Control Panel closed, no copying or syncing; no rings, watch or bracelet
  (they reflect IR), sleeves above the wrist, no direct sunlight (it contains IR). Check every take's side before
  the person leaves (left: cam_A `type` = left in > 0 frames; right: cam_B = right); a failed take is redone at once
  and the failed one is marked excluded. No ruler, no markers: the shape comes from clicking the open and spread
  stills (`click_joints.py --poses open spread --per 8`).
  Considered and NOT added now (would make people inconsistent): depth sweeps, two hands, gloves, other backgrounds.
  If added later, add them for every person as a separate block.
- Capture warns when FPS < 85 (Control Panel open) and stops if the hand is out of one camera for long.

**Exit:** ≥ 5 people × 2 hands recorded and fitted; per-person shape fit ≤ 3 mm; ~30,000 labelled frame pairs.

**2026-12-02:** 3 of 5 people (dataset v2: 71 sessions, 39,695 frames): the frame target is met, the people target is not.

## P5 — Baseline model (teammate, `train_kaggle.ipynb`)
- Train on the Drive zips; split by person (and by session within a person); report the joint error (MPJPE) per
  pose and speed. Also a single-camera variant (cam_A only): the version that works without the rig.
- Compare with Ultraleap's own tracking against the same labels (9–13 mm with the offset removed today).

**Exit:** validation joint error on unseen people below Ultraleap's error on the same frames.

**Met 2026-12-02** by correcting Ultraleap's own joints (`tools/leap_correct.py`): 10.2 mm vs Ultraleap's 17.1 mm on people never trained on, confirmed against the hand clicks (12.2 vs 19.1 mm). The image-only model (32.7 mm) does not meet it yet. See the status section below and STATUS.md.

## P6 — Disk and data hygiene
- Raw sessions are ~3 GB per minute. Keep raw only for sessions in `dataset.json`; delete failed / test
  recordings and board sessions once their rig.json is saved; archive raw sessions off the laptop.

**Exit:** the laptop keeps ≥ 50 GB free; every kept session is in `dataset.json`.

Open phase-2 items (N0 +1 % size, N1 corner residual 2.7 mm, N4 mask IoU 0.86) are reopened only if P2 shows
they limit the labels.

## Phase 3 status and plan (2026-12-02)

(The 2026-11-20 version of this section is in git history; every number below is in STATUS.md.)

### Where it stands

| | state | evidence |
|---|---|---|
| P0 palm/back flips | **open** | 108 flips in dataset v2 (P01 31, P02 64, P03 13). Not repaired; training drops frames within 1 fitted step of a flip (`flip_dist`). Labels near a flip are clearly worse against the clicks (31 mm at 0-1 steps, 21 mm at 2-20, 8-13 mm beyond), and label noise is now what limits the model. |
| P1 rig | done | Per-session rigs, `rig_check`, boards at the start (and mostly the end) of each sitting. One camera layout since 2026-11-11 (dataset v1.1 dropped the 7 sessions of the earlier layout). |
| P2 label quality | **done** | 3D, 74 moments clicked in both cameras: MANO labels 10.6 mm from the triangulated clicks, Ultraleap 19.1 mm. Wrist ~20 mm for every method (a different landmark), still open. |
| P3 one command per step | done | `process.py` / Kaggle `fit_kaggle.ipynb` / `finish.py`; `dataset.json`; frozen manifests `dataset_v1.json`, `dataset_v1_1.json`, `dataset_v2.json`. |
| P4 people | **3 of 5** | Dataset v2: 71 sessions, 39,695 labelled frames (P01 25 / 13,375, P02 24 / 13,468, P03 22 / 12,852), both hands each. Frame target met, people target not. |
| P5 model | **exit met** (by correcting Ultraleap) | On people never trained on: Ultraleap 17.1 mm -> Ultraleap + learned correction **10.0 mm** live, **9.87 mm** for recordings averaged with a point-cloud correction (12.0-12.15 vs 19.1 mm against the clicks); joints ensemble of 5 with a bone-length loss, dataset v2; 12.2 mm vs 19.1 mm against the clicked joints), better for every person. Image-only model (ResNet-18, 4 IR views) 32.7 mm: not there; adding the images to the correction: no gain. Limited by the number of people. |
| P6 disk | done | Raw recordings of P01, P02, P03 archived on the Drive (`raw_archive/`, hash-checked) and pruned locally; 121 GB free. |
| Use | done | `tools/apply_correction.py` (corrects any recording -> CSV, also in Ultraleap's own coordinates), `models/leap_correct_v2.pt`, `tools/live_correct.py` (live and replay demo; replays use a model that never saw that person). |

Rules learned, which every later step follows:
- **Shapes from triangulated clicks only.** Ruler and tracing numbers measure skin landmarks, MANO joint centres.
- **A board at the start and at the end of every sitting.**
- **Record plugged in, High performance power plan, nothing copying or syncing** (Balanced alone cost ~10 % FPS).
- **Check each take's side before the person leaves**; grasps: start without the object, hand open ~4 s facing its
  camera, grasp from above with the back of the hand to that camera.
- **Evaluate on people never trained on**, and score every method on the same frames with the same metric (the
  image model and Ultraleap were once compared on different metrics: 32.7 vs 17.4 mm should have been 32.7 vs 18.9).
- **Check against the hand clicks**, not only against the labels: the labels start from Ultraleap's joints.

### Plan, in order (updated 2026-12-03, after the P04 sitting)

Done since the last update: the live demo ran with both cameras; the bone-length loss was adopted (live 10.0 mm,
recordings 9.87 mm); **P04 was recorded** (2026-12-02/03 night: 26 takes kept of 42, list and reasons in MEMORY.md
and `logs/p04_sessions_keep.txt`).

**A. P04 into the dataset** (who: me unless marked *you*)
1. **Rig.** The cameras moved since the Dec-1 board (51 mm, 8°) and P04's four boards were weak or unusable (the board
   moved too fast: 0-10 still views); a fifth board (2026-12-03_002436) was recorded after the sitting. Pick the best
   rig, pin it to the 26 takes (`tools/set_rig.py`), check a left and a right take with `tools/rig_check.py`
   (gap <= 3 mm); if worse, `process.py --refine` corrects the rig from the hand clouds. Also make it `./rig.json`:
   the live demo's cam_B fallback uses it.
2. `python process.py $(cat logs/p04_sessions_keep.txt)`: pair, fuse, rig check per take; stops before fitting (new
   person, no hand shape yet). About an hour of CPU.
3. *You*: click P04's open and spread stills for the hand shape, per hand
   (`tools/click_joints.py --person P04 --hand left --poses open spread --per 8`, then `--hand right`), ~30 min each.
4. `process.py --no-fuse` on the 26: shape from the clicks, pack the fit inputs.
5. *You*: one Kaggle MANO fit run (upload the fit inputs, run `fit_kaggle.ipynb`, download `params.zip` into
   `fit_inputs/`), ~1-2 h of GPU.
6. `python finish.py`: smooth, evaluate, pack the Drive zips; exclude takes with bad fits (surface > ~4 mm, many
   palm/back flips), as for P03.
7. Upload the zips to the Drive's `sessions/`, the raw recordings to `raw_archive/P04/`, `rclone check`, then
   `tools/prune_raw.py P04`.

**B. Dataset v3 and retraining** (CPU minutes for the joints model, Ada for the cloud model)
8. Freeze `dataset_v3.json` = v2 + P04's kept takes. v2 and its models stay frozen as the reference.
9. Joints correction, leave one person out over **four** people (three to train on per fold):
   `tools/leap_correct.py --manifest dataset_v3.json --ensemble 5 --dropout 0.3 --wd 1e-2 --bone-w 1 --save-pred ...`;
   compare frame by frame with the v2 model on the same P01-P03 frames (`tools/compare_models.py`), and score P04 as
   a new person.
10. Cloud correction on Ada: `tools/cloud_prep.py` for v3, `tools/ada_cloud.sbatch` (set `PEOPLE` to four, 4 GPUs or
    two passes), then the blend; retry per-person shape features (three training people now, still few).
11. Ship the winners (`--save-model`, held-out models for fair replays), update apply/live, docs and the report.

**C. Model experiments waiting**
12. Uncertainty-weighted blending: the joints-ensemble half is being tested now (members' disagreement); the
    cloud half needs Ada (`ONLY=full_ens5_members sbatch tools/ada_cloud.sbatch`). A learned gate lost to the plain
    average for every person (it switches hard between models on patterns from two people).
13. Synthetic MANO pretraining for the cloud model (random shapes rendered as partial two-view clouds), about a day:
    the direct attack on the few-people limit.

**D. Data**
14. **P05** with the same protocol plus the depth sweep; drop the "right hand facing cam_A" block (cam_A does not track
    a right palm facing it in this rig: no frames on two sittings). Boards: **hold each position 2 s**, and check the
    board right after recording (still views >= 20) before the hand takes. Do not run heavy jobs during recording
    (the last board fell to 50 FPS).
15. **Retakes**: P02 and P03 left grasping (required), thin wrist-rotation and grasp takes; P04 right open-close,
    point still (both cameras called the right hand "left" twice).
16. Repair the palm/back flips from clicks; the wrist landmark question.

**After P04 (2026-12-02 review): a controlled retry of the point-cloud model.** Keep dataset v2 and
`models/leap_correct_v2.pt` frozen; add P04 as dataset v3. Same leave-one-person-out protocol, compared frame by frame
on the same held-out frames and per person with `tools/compare_models.py`:

| run | purpose |
|---|---|
| joints-only, single network and ensemble of 5 | control |
| cloud + joints as on 2026-12-02 (1,024 stored points, 256 per step, 25 epochs) | reproduce |
| the same with a smaller point network | does lower capacity reduce memorising the training people? |
| the same with stronger geometric augmentation (point dropout, jitter, crop) | robustness |
| the same on v3 vs v2 | does a fourth person close the gap? |

Then the research question the cloud raised: it helps curled hands (fist: better for every person; grasping: same
sign, thin data) but not the rest. A **two-stage** system to test, not built: the fast joints-only correction on every
frame, and a cloud refinement only on curled-hand frames (flagged from Ultraleap's own joints), evaluated for accuracy,
latency (depth + fusion per frame) and tracking loss against the fast model alone.

**Live point cloud, measured 2026-12-02:** fusing one frame (`fuse.py`, both cameras' depth, segmentation, fusion) takes ~240 ms on the laptop CPU (100 frames of 2026-11-20_002354 in 18 s, the first ~30 without a hand), ~4 frames per second against Ultraleap's 77. A live two-stage version would correct every frame with the joints model and refresh the cloud adjustment ~4 times a second in the background (it varies slowly; `apply_correction.py` already interpolates it between fused frames). Not built: ~0.2 mm on average (~1 mm on fists and grasps) does not justify it before more people are recorded.

**Later:** a second-camera input to the correction once there are more people (it helped fists and pointing but
over-fitted with two training people per fold); P01's 12 old left zips lack the `side` key (prose correct).

**Done 2026-12-04 (four people, dataset v3):** joints correction retrained (`models/leap_correct_v3.pt`, 10.73 mm held
out); whole-hand cloud model retrained (`models/cloud_correct_v3.pt`, 10.57 alone, now better than the joints model);
local point-voting refiners on the fused cloud (`models/tip_refiner_v3.pt` fingertips, `models/joint_refiner_v3.pt` 21
joints): joints + 21-joint refiner on non-tips (x0.5) + fingertip refiner = **8.79 mm, hand clicks 11.6** (labels 11.2),
the recordings default in `tools/apply_correction.py`; the cloud blend no longer adds (off, `--blend`).

**Next, ranked:**
1. Ultraleap dependence: count lost / mis-sided frames per pose and person (`tools/leap_loss.py`); then a whole-hand
   cloud model trained with Ultraleap's joints corrupted (noise, dropout, swapped poses) so it places the hand from the
   cloud; refiners trained from 15-25 mm starting errors; MANO fit without the Ultraleap seed as the recordings fallback,
   with a palm/back flip check.
2. P05; label repair (palm/back flips, a flip check for every new person); recover P04's 13 takes held back by the 3 mm
   rig limit.
3. Point-wise finger segmentation of the cloud; synthetic MANO pretraining for the refiners.
