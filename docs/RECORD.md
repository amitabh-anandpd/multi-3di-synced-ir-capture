# How to record a person, and how to train on the data

A complete guide for recording a new participant with the two Ultraleap 3Di cameras and getting their data into training.
Everything here comes from what worked, and what failed, with P01, P02 and P03. Follow it in order.

---

## 1. The setup, and the words used below

The two cameras look at the same space from two sides, about 90° apart (top view, approximate):

```
                 cam_A
                   |
                   |  looks this way
                   v
   cam_B  ---->   [ HAND ]      the hand is about 20-25 cm from each camera,
   looks this way               in the middle of the space both cameras see
```

**cam_A and cam_B are defined by serial number, not by position** (`config.json`):

| Name | Serial (on the device label, and printed by `python list_devices.py`) |
|---|---|
| **cam_A** | `LE3100040000006195-...` (ends `...82875F`) |
| **cam_B** | `LE3100040000006230-...` (ends `...8107D7`) |

Every recording since the start used this mapping, so all data and calibrations are consistent. If the cameras are
ever moved or swapped on the table, nothing breaks: the boards recalibrate them, and the left hand still faces whichever
device is cam_A. To find cam_A physically, unplug one camera, run `python list_devices.py`, and see which name is
missing.

| Word | Meaning |
|---|---|
| **facing camera** | the camera the hand is turned towards: **cam_A for the left hand, cam_B for the right hand**. Each camera names the hand correctly only from its own side |
| **other camera** | the camera that sees the hand from the side |
| **start position** | hand in the middle of the space between the cameras, about **20–25 cm from the facing camera**; **palm flat and turned towards the facing camera**; **fingers together and pointing up** (away from the table); wrist straight; elbow resting if possible |
| **edge-on** | the hand turned 90° from the start position, so the facing camera sees only its thin side. The tracker loses the hand or swaps left and right here. **Never stop edge-on** |
| **thumb side / little-finger side** | turning the palm towards the thumb side or the little-finger side, about the axis of the forearm |

---

## 2. Before the person arrives (5 min)

| Check | Why |
|---|---|
| Laptop **plugged in** | On battery the cameras drop frames |
| `powercfg /setactive SCHEME_MIN` (High performance) | The Balanced power plan alone cost about 10 % of frames (77 instead of 86 FPS) |
| **Ultraleap Control Panel closed**; OneDrive and any copying paused | Both steal frames |
| No direct sunlight on the table | Sunlight contains infrared and washes out the image |
| At least **50 GB free disk** | One person's full sitting is about 40 GB |
| A **thin object** ready: a marker pen, 1–2 cm thick, matte, not metal | Used for the grasp; a thick bottle hides the hand from the tracker |
| `python list_devices.py` shows **cam_A and cam_B connected** | |

**The person:** remove **rings, watch and bracelets** (metal reflects the cameras' infrared light); sleeves above the wrist.

**No ruler, no tape, no markers on the hand.** The hand's measurements come from clicking the images later. Ruler numbers
measure the skin, not the joint centres, and made P02's hand shape wrong by up to 13 mm.

---

## 3. Rules for every take

1. **Start every take in the start position, still, for about 4 seconds**, so the tracker locks on. Then do the pose.
2. **Move slowly.** Fast movement and edge-on views make the tracker lose the hand or confuse left and right.
3. **Stay in the middle**, at 20–25 cm. P01's early left-hand takes were 15 cm off to one side, and that hurt training.
4. **End the take still**, in the start position, if the pose allows.
5. **Paste each command once** and wait for `Done:` before the next. Pasting it twice on one line records nothing.
6. The notes must be **exactly** as written (`"P04 left open still"`): the tools read the person, hand and pose from them.

---

## 4. Opening board (30 s)

```
python capture_multi.py --duration 30 --notes "board"
```

Hold the 25 mm checkerboard **facing the space between the two cameras** (so both see it), and visit about 15 positions:
near and far, high and low, left and right of the middle, each also **tilted about 30°** one way or the other.
**Hold every position still for about 1 second.** A board moved too fast gives few usable views (one board kept only 30
of 336); a board that stays in a small area fits the hand badly.

---

## 5. The 13 poses per hand

Do all 13 for the **left hand** (facing **cam_A**), check them (section 7), then all 13 for the **right hand** (facing
**cam_B**), with `right` in the notes. Replace `P04` with the person's id. Stills are **10 s**, movements **30 s**.

### Still poses (10 s each): hold completely still after the first 4 s

**1. Open still**: `P04 left open still`
- **Orientation:** start position exactly: palm flat towards the facing camera, fingers straight, **together**, pointing up.
- **Motion:** none. **Used to measure the hand**, so it matters most: no bending, no drifting.

**2. Fist still**: `P04 left fist still`
- **Orientation:** from the start position, curl all fingers into a fist; **thumb lies across the outside of the middle
  finger**; the fist stays where the open hand was, **palm side towards the facing camera**.
- **Motion:** none after closing.

**3. Pinch still**: `P04 left pinch still`
- **Orientation:** thumb tip touches index tip, forming an **"O"**; the other three fingers straight and pointing up.
  Turn the hand so the **"O" opens towards the facing camera** (you can look through it from the camera).
- **Motion:** none.

**4. Spread still**: `P04 left spread still`
- **Orientation:** start position, then **spread all five fingers as wide as comfortable**, all in one flat plane, palm
  towards the facing camera.
- **Motion:** none. **Used to measure the hand**, as important as the open still. (On the right hand, cam_B sometimes
  calls a spread hand "left": open the hand flat first for 4 s, only then spread.)

**5. Point still**: `P04 left point still`
- **Orientation:** index finger straight, **pointing up**; middle, ring and little fingers curled into the palm; thumb
  resting on the curled middle finger. Palm side towards the facing camera.
- **Motion:** none.

### Movements (30 s each)

**6. Open close slow**: `P04 left open close slow`
- **Orientation:** start position throughout; the palm keeps facing the facing camera.
- **Motion:** close slowly into a fist (**about 3 s**), open slowly back to flat (**about 3 s**). Repeat, about 4 times.

**7. Finger counting**: `P04 left finger counting`
- **Orientation:** palm towards the facing camera throughout; start from a **fist**.
- **Motion:** count up, holding each count **2 s**: 1 = index up; 2 = + middle; 3 = + ring; 4 = + little; 5 = + thumb
  (open hand). Then count back down to the fist the same way. Repeat until the end.

**8. Pinches each finger**: `P04 left pinches each finger`
- **Orientation:** start position, palm towards the facing camera; the fingers not pinching stay straight.
- **Motion:** thumb tip touches the **index** tip, hold **2 s**, release; then **middle**, **ring**, **little**, then back
  **little → index**. Move the finger tips towards the thumb, not the hand.

**9. Wrist rotation**: `P04 left wrist rotation` (the hardest pose for the tracker)
- **Orientation:** start position, fingers pointing up; the rotation is **about the forearm**, like turning a door knob.
- **Motion:** turn the palm **towards the thumb side by about 60°**, hold **1 s**; back to the start position, hold
  **1 s**; turn **towards the little-finger side by about 60°**, hold **1 s**; back. About **3 s per turn**. Repeat.
- **Never turn as far as edge-on (90°)**, and never show the back of the hand to the facing camera: that is where the
  tracker loses the hand. 60° each way still gives 120° of orientation range.

**10. Grasping object**: `P04 left grasping object`
- **Orientation:** hold the **thin pen upright**, in the air at the start position (not on the table), in a loose fist:
  the **backs of the fingers (knuckles) towards the facing camera**, the pen sticking out above and below the fist.
  The pen must **never be between the hand and the facing camera**.
- **Motion:** 4 s open hand in the start position; take the pen from the other hand; hold **5 s**; slowly tilt the pen
  **left and right by about 30°** (from the wrist) and lift it **up and down by about 10 cm**, slowly; release; repeat.
- Known limit: the tracker often loses a hand holding an object (left hand: under 15 % of frames in 4 tries). Two tries,
  then keep the better take.

**11. Free slow**: `P04 left free slow`
- **Orientation:** any natural poses, mostly palm towards the facing camera.
- **Motion:** slow natural movement of the fingers and wrist, as in daily use (waving slowly, opening, bending fingers
  one by one), **staying within about 10 cm of the start position**.

**12. Free fast**: `P04 left free fast`
- **Orientation:** as in free slow.
- **Motion:** the same kind of movement **at normal everyday speed**, still within about 10 cm of the start position
  and never edge-on.

**13. Edge of view**: `P04 left edge of view`
- **Orientation:** start position (palm towards the facing camera, fingers up) throughout; do not rotate the hand.
- **Motion:** slide the whole hand slowly, **about 5 cm per second**, from the middle **outwards in four directions,
  one after another: up, down, towards the other camera, away from the other camera**. Go out until the hand is
  **near the edge of the facing camera's view, but still fully inside it**, hold **2 s**, come back to the middle.

### Extra takes, from P04 on (2026-12-02)
Added after the first trained models showed two gaps (STATUS.md, "where the remaining error is"; the live test): the
model is worse for hands near and far from the camera (63 % of the training frames are at 20–25 cm), and a right hand
was never recorded facing cam_A. They are a separate block, so P01–P03 stay comparable on the 13 poses.

**14. Depth sweep** (30 s, both hands, facing their usual camera): `P04 left depth sweep`
- **Orientation:** start position throughout (palm flat towards the facing camera, fingers together, up); the pose and
  orientation **do not change**, only the distance.
- **Motion:** 4 s still at about 20–25 cm; slowly (about 3 s) straight **towards** the facing camera to about **15 cm**,
  hold 1 s; slowly straight **away** to about **35 cm**, hold 1 s; back, and repeat (about 3 rounds). Move along the
  line to the camera, not sideways. If the tracker loses the hand when close, stop a little farther out.

**15–18. Right-hand stills facing cam_A** (10 s each): `P04 right open still facing camA`, `... spread still facing
camA`, `... point still facing camA`, `... fist still facing camA`
- The same as stills 1, 4, 5 and 2, but with the **right** hand's palm towards **cam_A** (not cam_B). Expect cam_A to
  call the hand "left" in some frames; the side check shows how many.

### Commands
```
python capture_multi.py --duration 10 --notes "P04 left open still"
python capture_multi.py --duration 10 --notes "P04 left fist still"
python capture_multi.py --duration 10 --notes "P04 left pinch still"
python capture_multi.py --duration 10 --notes "P04 left spread still"
python capture_multi.py --duration 10 --notes "P04 left point still"
python capture_multi.py --duration 30 --notes "P04 left open close slow"
python capture_multi.py --duration 30 --notes "P04 left finger counting"
python capture_multi.py --duration 30 --notes "P04 left pinches each finger"
python capture_multi.py --duration 30 --notes "P04 left wrist rotation"
python capture_multi.py --duration 30 --notes "P04 left grasping object"
python capture_multi.py --duration 30 --notes "P04 left free slow"
python capture_multi.py --duration 30 --notes "P04 left free fast"
python capture_multi.py --duration 30 --notes "P04 left edge of view"
```
**Run them one at a time.** Then the same 13 with `right` (facing cam_B).

---

## 6. Closing board (30 s)

```
python capture_multi.py --duration 30 --notes "board"
```
Same as the opening board. **Never skip it:** on 2026-11-20 the cameras had moved since the afternoon, and only the
closing board fitted that night's takes.

---

## 7. Check each take before the person leaves

A take can fail silently: the recording looks fine, but the tracker named the wrong hand or saw nothing. Check after
the left hand and after the right hand, while the person is still there, and redo a failed take on the spot (same
command; the better take is kept).

The capture output already tells you most of it:
```
cam_A: 862 frames, max queue depth 0, 861 tracking frames with a hand
cam_B: 864 frames, max queue depth 0, 863 tracking frames with a hand
```
- **Left hand:** cam_A must show many tracking frames with a hand. **0 on cam_A: redo.**
- **Right hand:** the same for cam_B.
- About **85 frames per second** is normal (about 860 in 10 s, 2,600 in 30 s). Much lower: check the power plan,
  the Control Panel and copying.

Ask for the exact side check (it counts frames where the hand was named the correct side). What to expect:

| Pose | Typical | If it fails |
|---|---|---|
| Stills, open/close, counting, pinches, free | 90–100 % | Redo once; check the start position and distance |
| Wrist rotation | 25–60 % | Redo slower, stopping at 60°, with the 1 s holds |
| Grasping | right ~70 % with the pen; left often under 15 % | Two tries, keep the better one |
| Right spread still | cam_B sometimes calls it "left" | Redo: flat for 4 s first, then spread |
| Edge of view | 50–90 % | Redo going less far out |

---

## 8. After recording: process, click, fit

1. **Calibrate both boards:**
   ```
   python pair_frames.py sessions/<board session>
   python calib_rig.py sessions/<board session>
   ```
   Test both rigs on the person's open still with `tools/rig_check.py`, keep the one with the smaller hand gap
   (`tools/set_rig.py`). Under 3 mm is required.
2. **Fuse everything:** `python process.py --latest 26`. It stops on purpose: the person has no hand shape yet.
3. **Click the hand** (about 30 min per hand). Click the **centre of each joint**, where the bone bends, not the
   knuckle bump (P03's left index knuckle was clicked 12 mm too far along the finger):
   ```
   python tools/click_joints.py --person P04 --hand left --poses open spread --per 8
   python tools/click_joints.py --person P04 --hand right --poses open spread --per 8
   ```
4. **Shape from the clicks, and pack:** `python process.py --no-fuse --latest 26`.
5. **One Kaggle run** (`fit_kaggle.ipynb`): copy that person's `fit_inputs/<session>.npz` into
   `fit_inputs/kaggle_upload/P04/`, upload only that folder as a Kaggle dataset; cell 2 must print the right count.
6. **Finish:** save Kaggle's `params.zip` as `fit_inputs/params/params_P04.zip`, then
   `python finish.py fit_inputs/params/params_P04.zip`: smooths, evaluates, packs the Drive zips, refuses mislabelled ones.
7. **Upload:** `rclone copy <drive_upload> "gdrive:3d fist reconstruction/sessions"`, **directly into `sessions/`**,
   never a subfolder (the training notebook only reads zips there). **Never `rclone sync`**: it deletes.

---

## 9. Training, given the short time

The data is ready: dataset v1 is 3 people, 68 sessions, 38,748 labelled frames (`dataset_v1.json`). Use
**`train_kaggle_v1.ipynb`**: it trains only on the frozen sessions, tests on a person the model has never seen, drops
labels next to palm/back flips, and compares the result with Ultraleap's own tracking.

### The honest test: leave one person out
One run does all three: `TEST_PERSONS = ["P01", "P02", "P03"]` (the default) trains a fresh model per test person and prints a summary table at the end (also saved as `results.json`), with `REQUIRE_ALL = True`. The best epoch is chosen on the
training people's held-out frames; the test person is used once, at the end. **This is the result to report.** A split
by time inside each session (the old notebook) mostly measures memorisation of the same people.

### What the first run showed (train on P01 only, test on P02)
| | error |
|---|---|
| model | 38.3 mm |
| always predict the average hand | 76.7 mm |
| Ultraleap on the same sessions | 16.9 mm |

The model learned something real but memorised the one person it saw (3.3 mm on P01). It was worst on poses P01 had never
recorded (edge of view 123–134 mm, grasping 93 mm), and stopped improving after about 5 epochs.

### Improvements, in order of value for the time they take

| # | Change | Time | Why |
|---|---|---|---|
| 1 | **Train on all three people** (leave-one-out) | none | More hands, positions and poses; the biggest single gain |
| 2 | **Predict joints relative to the wrist**, the wrist position separately: set `WRIST_RELATIVE = True` | done | The error was mostly hand position and orientation; root-relative targets are the standard (Iqbal et al. 2018, FreiHAND) |
| 3 | **Augmentation**: set `AUGMENT = True` (per-view brightness, contrast, gamma, noise, and cutout) | done | Harder to memorise; cutout helps with occlusion. **No shifts or rotations:** the labels are 3D in cam_A's frame and no image warp is consistent for both cameras, so they would corrupt the labels |
| 4 | **Crop each image around the hand** (box from the tracker's `tracking.csv`, available at test time) | ~2–3 h | Makes where the hand sits in the view irrelevant |
| 5 | **Stop at about 10 epochs**, or keep the best checkpoint on the validation frames | none | After that it only memorises |
| 6 | Larger backbone (ResNet-34/50) | ~0.5 h | Only after 2–4; alone it overfits more |

**Data source:** Google Drive limits anonymous public downloads (it refused after 2-3 zips on 2026-12-02). The notebook therefore copies the zips with rclone **signed in, read-only**, when the Kaggle secret `RCLONE_TOKEN` is attached: no limit, about 10 GB in minutes, nothing to upload. One-time setup on the laptop: `rclone config create drive_ro drive scope=drive.readonly` (sign in with the account that sees the shared folder), copy that remote's `token` value from `rclone config dump` into a Kaggle secret named `RCLONE_TOKEN`; if the remote shows a `client_id` (your own Google client), also add its `client_id` and `client_secret` as `RCLONE_CLIENT_ID` and `RCLONE_CLIENT_SECRET`, because the token expires after an hour and only that client can renew it. Attach the secrets to the notebook. Order of sources: an attached Kaggle dataset in `/kaggle/input` (optional), then rclone, then the public links. The token only reads Drive; keep it private and never commit it.

**Training on Ada (IIIT cluster) instead of Kaggle:** `tools/ada_train.sbatch` runs the same notebook as a script (`tools/run_notebook.py`) on one RTX 2080 Ti (account `biosona`, partition `u22`). The zips go to the node's `/scratch` (home has under 10 GB free) and are deleted at the end; the 9 GB image set stays in RAM because it does not fit on the 11 GB GPU (`DATA_ON_GPU = "auto"`). One-time setup: the token in `~/.config/hand_drive_ro_token` and the client in `~/.config/hand_drive_ro_client` (id on line 1, secret on line 2), both `chmod 600`. Then `cd ~/multi-3di-synced-ir-capture && sbatch tools/ada_train.sbatch`; log in `logs/ada_train_<job>.log`, results in `training_results/v1_1_ada_<job>/`.

**#2 and #3 run automatically:** `VARIANTS = [(False, False), (True, True)]` trains the baseline and the improved model (wrist-relative + augmentation) for every test person in one run, from one download, and prints a comparison table. The notebook downloads only the manifest's sessions (see Data source above).

`IMG = 256` uses about 10 GB of GPU memory with all three people; if it runs out, use `IMG = 192` for **all** runs so
results stay comparable. GPU T4 or P100, Internet on.

### What to report
For each test person: the model's error (absolute and wrist-relative), Ultraleap's error on the same sessions, and
"BEATEN / not yet" (printed at the end). The goal (PLAN.md P5) is to beat Ultraleap on a person the model has never seen.

---

## 10. Known limitations to mention in the report

- **Grasping (left hand):** the tracker rarely sees a hand holding an object, so those labels are thin or missing
  (the hand-object occlusion problem, HO-3D; see RELATED_WORK.md).
- **Wrist rotation:** the two cameras overlap little when the hand turns (38–47 %), so these takes have larger
  camera disagreement; kept only when the fit is clean.
- **Palm/back flips:** frames next to a flip have worse labels (about 31 mm vs 8 mm elsewhere); they are flagged
  (`flip_dist`) and dropped in training.
- **Left-hand MANO model:** the smplx library's left-hand shape model is not mirrored correctly (STATUS.md); about 1 mm
  effect on the joint labels.
- **Label accuracy:** checked against hand-clicked joints, about 8–11 mm overall, and about twice as accurate as
  Ultraleap at the fingertips (9 vs 18.6 mm).

---

## 11. Where the files live

**Google Drive (`3d fist reconstruction/`):** `sessions/` = every labelled zip, flat (training reads only these);
`dataset_v1.json` = the frozen training set; `raw_archive/<person>/` = raw recordings; `labels/` = hand clicks;
`fit_inputs/` = fit backups; `dataset/` and `checkpoints/` = the earlier single-camera work; `old_tests/` = early test
leftovers; `README.txt` explains it. Real names never appear on the Drive: people are P01, P02, ...

**This laptop (all git-ignored):** `sessions/<date_time>/` = raw recordings (flat: every tool uses this path);
`drive_upload/` = zips ready for the Drive, `drive_hold/` = zips held back; `fit_inputs/<session>.npz` and
`_params.npz` = fit inputs and results (flat: the tools use these paths), `fit_inputs/params/params_<person>.zip` =
Kaggle results, `fit_inputs/kaggle_upload/<person>/` = what was uploaded to Kaggle; `labels/joints/` = clicks;
`raw_archive/<person>/` = archived raw recordings; `logs/` (in git) = run logs.
