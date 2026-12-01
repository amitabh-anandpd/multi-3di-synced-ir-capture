# How to record a person, and how to train on the data

A quick, complete guide for recording a new participant with the two Ultraleap 3Di cameras and getting their data into
training. Everything here comes from what worked, and what failed, with P01, P02 and P03. Follow it in order.

---

## 1. Before the person arrives (5 min)

| Check | Why |
|---|---|
| Laptop **plugged in** | On battery the cameras drop frames |
| Run `powercfg /setactive SCHEME_MIN` (High performance) | The Balanced power plan alone cost about 10 % of frames (77 instead of 86 FPS) |
| **Ultraleap Control Panel closed**; OneDrive and any copying paused | Both steal frames |
| No direct sunlight on the table | Sunlight contains infrared and washes out the image |
| At least **50 GB free disk** | One person's full sitting is about 40 GB |
| One **thin object** (marker pen, 1–2 cm) ready | Used for the grasp takes; see pose 10 |
| `python list_devices.py` shows **cam_A and cam_B connected** | |

**The person:** remove **rings, watch and bracelets** (metal reflects the cameras' infrared light), and roll their sleeves above the wrist.

**No ruler, no tape, no markers on the hand.** The hand's measurements come later, from clicking the images. Ruler numbers
measure the skin, not the joint centres, and made P02's hand shape wrong by up to 13 mm.

---

## 2. The rules for every take

- **Left hand faces cam_A, right hand faces cam_B.** Each camera names the hand correctly only from its own side.
- **Start every take with the hand open and still for about 4 seconds**, so the tracker locks on. Then start the pose.
- **Keep the hand in the middle of the space between the cameras**, at about 20–25 cm. P01's early left-hand takes were
  15 cm off to one side, and that hurt training.
- **Move slowly.** Fast or edge-on movement makes the tracker lose the hand or confuse left and right.
- **Paste each command once**, and wait for `Done:` before the next. Pasting a command twice on one line records nothing.
- The **notes must be exactly as written below** (`"P04 left open still"` etc.). The tools read the person, hand and pose from them.

---

## 3. The recording sequence (28 takes, about 40 minutes)

Replace `P04` with the person's id. Run each command **one at a time**.

### Opening board (30 s)
```
python capture_multi.py --duration 30 --notes "board"
```
Sweep the 25 mm checkerboard through the **whole space where the hand will be**: near, far, high, low, left, right,
tilted. **Hold each position still for about 1 second**, then move on. A board that is moved too fast gives few usable
views; a board that stays in one small area extrapolates badly to the hand.

### Left hand (13 takes), then right hand (the same 13 with `right`)

| # | Notes | Seconds | How to do it | What it is for |
|---|---|---|---|---|
| 1 | `P04 left open still` | 10 | Hand flat, fingers together, palm towards the camera, **completely still** | **Measuring the hand** (every joint visible) |
| 2 | `P04 left fist still` | 10 | Closed fist, still | Curled pose |
| 3 | `P04 left pinch still` | 10 | Thumb tip touching index tip, still; gap facing the camera | Thumb–finger contact |
| 4 | `P04 left spread still` | 10 | Fingers **spread wide apart**, still | **Measuring the hand** |
| 5 | `P04 left point still` | 10 | Index finger extended, others curled, still | One finger extended |
| 6 | `P04 left open close slow` | 30 | Slowly open and close the hand, about 3 s each way | Smooth finger motion |
| 7 | `P04 left finger counting` | 30 | Count 1 to 5 with the fingers, hold each for about 2 s | Individual fingers |
| 8 | `P04 left pinches each finger` | 30 | Thumb touches each fingertip in turn, slowly | Thumb opposition |
| 9 | `P04 left wrist rotation` | 30 | **Slowly** rotate: palm to the camera, pause 1 s, back to the camera, pause 1 s. **Reverse before the hand turns edge-on** | Hand orientation (the hardest pose for the tracker) |
| 10 | `P04 left grasping object` | 30 | Hold the **thin object in the air** in the middle of the view; open hand 4 s, then wrap the fingers around it, keeping the fingers visible. Never put the object between the hand and the camera | Grasping |
| 11 | `P04 left free slow` | 30 | Any natural movement, slowly | General motion |
| 12 | `P04 left free fast` | 30 | Any natural movement, faster | Fast motion |
| 13 | `P04 left edge of view` | 30 | Move slowly near the edges of the cameras' view | Partial views |

Example commands (stills are 10 s, motions 30 s):
```
python capture_multi.py --duration 10 --notes "P04 left open still"
```
```
python capture_multi.py --duration 30 --notes "P04 left wrist rotation"
```

**After the 13 left takes, stop and check them** (section 4) before starting the right hand. Do the same after the right hand.

### Closing board (30 s)
```
python capture_multi.py --duration 30 --notes "board"
```
**Never skip it.** On 2026-11-20 the cameras had moved since the afternoon, and only the closing board fitted the night's takes.

---

## 4. Check each take before the person leaves

A take fails silently: the recording looks fine, but the tracker named the wrong hand or saw nothing. Check while the person
is still there, so a failed take is redone on the spot (redo it with the same command; the better one is kept).

The **capture output** already tells you a lot:
```
cam_A: 862 frames, max queue depth 0, 861 tracking frames with a hand
cam_B: 864 frames, max queue depth 0, 863 tracking frames with a hand
```
- **Left hand:** cam_A must show many tracking frames with a hand. **0 on cam_A means redo.**
- **Right hand:** the same for cam_B.
- About **85 frames per second** is normal (around 860 frames in 10 s, 2,600 in 30 s). Much lower: check the power plan,
  the Control Panel and copying.

For an exact check (it counts frames where the hand was named the correct side), ask for the side check. Known hard poses:

| Pose | Typical result | What to do |
|---|---|---|
| Wrist rotation | 25–60 % usable | Redo once, slower, with pauses; keep the better take |
| Grasping (left hand) | often under 15 % | The tracker loses a hand holding an object. Use the thin object; accept the result after 2 tries |
| Spread still (right hand) | cam_B sometimes calls it "left" | Redo once; open hand first, then spread |

---

## 5. After recording: process, click, fit (one command each)

1. **Calibrate the boards** (each one):
   ```
   python pair_frames.py sessions/<board session>
   python calib_rig.py sessions/<board session>
   ```
   Then test both rigs on the person's open still with `tools/rig_check.py` and keep the one with the smaller hand gap
   (`tools/set_rig.py`). Under 3 mm is required.
2. **Fuse everything:** `python process.py --latest 28`. It stops on purpose, because the person has no hand shape yet.
3. **Click the hand** (about 30 min per hand). Click the **centre of each joint**, where the bone bends, not the knuckle bump:
   ```
   python tools/click_joints.py --person P04 --hand left --poses open spread --per 8
   python tools/click_joints.py --person P04 --hand right --poses open spread --per 8
   ```
4. **Shape from the clicks and pack:** `python process.py --no-fuse --latest 28`.
5. **One Kaggle run** (`fit_kaggle.ipynb`) with only that person's `fit_inputs/*.npz`; cell 2 must print the right count.
6. **Finish:** `python finish.py <params zip>`. It smooths, evaluates and packs the Drive zips, and refuses mislabelled ones.
7. **Upload:** `rclone copy <drive_upload> "gdrive:3d fist reconstruction/sessions"`, **directly into `sessions/`**, never a
   subfolder (the training notebook only reads zips directly in `sessions/`). Never `rclone sync`: it deletes.

---

## 6. Training: what to use, given the short time

The data is ready: dataset v1 is 3 people, 68 sessions, 38,748 labelled frames (`dataset_v1.json`). Use
**`train_kaggle_v1.ipynb`**. It trains only on the frozen sessions, tests on a person the model has never seen, drops
labels next to palm/back flips, and compares the result with Ultraleap's own tracking.

### The honest test: leave one person out
Run three times with `TEST_PERSON = "P01"`, `"P02"`, `"P03"` and `REQUIRE_ALL = True`. The best epoch is chosen on the
training people's held-out frames; the test person is used only once, at the end. **This is the result to report.** A
split by time inside each session (the old notebook) mostly measures memorisation of the same people.

### What the first run showed (train on P01 only, test on P02)
| | error |
|---|---|
| model | 38.3 mm |
| always predict the average hand | 76.7 mm |
| Ultraleap on the same sessions | 16.9 mm |

The model learned something real but memorised the one person it saw (3.3 mm on P01). It was worst on poses P01 had never
recorded (edge of view 123–134 mm, grasping 93 mm), and it stopped improving after about 5 epochs.

### Improvements, in order of value for the time they take

| # | Change | Time | Why it should help |
|---|---|---|---|
| 1 | **Train on all three people** (leave-one-out) | none, just run it | More hands, positions and poses; the biggest single gain |
| 2 | **Predict joints relative to the wrist**, and the wrist position separately | ~1 h | The test error was mostly hand position and orientation, not finger pose |
| 3 | **Augmentation**: random shifts, small rotations, brightness and contrast | ~1 h | The model memorised exact positions; this forces it to generalise |
| 4 | **Crop each image around the hand** (box from the tracker's `tracking.csv`, which is available at test time) | ~2–3 h | Makes where the hand sits in the view irrelevant (P01's hands were 15 cm off to one side) |
| 5 | **Stop at about 10 epochs**, or keep the best checkpoint on the validation frames | none | After that it only memorises |
| 6 | Larger backbone (ResNet-34/50) | ~0.5 h | Only after 2–4; on its own it overfits more |

If there is time for only one change beyond running the three folds, do **#2 (wrist-relative)**. If there is time for two,
add **#3 (augmentation)**.

### Settings
`IMG = 256` uses about 10 GB of GPU memory with all three people; if it runs out, use `IMG = 192` for **all** runs so the
results stay comparable. Accelerator: GPU T4 or P100, Internet on.

### What to report
For each test person: the model's median error, Ultraleap's error on the same sessions, and "BEATEN / not yet" (printed
at the end of the notebook). The project goal (PLAN.md P5) is to beat Ultraleap on a person the model has never seen.

---

## 7. Known limitations to mention in the report

- **Grasping (left hand):** the tracker rarely sees a hand holding an object, so those labels are thin or missing.
- **Palm/back flips:** frames next to a flip have worse labels (about 31 mm vs 8 mm elsewhere); they are flagged
  (`flip_dist`) and dropped in training.
- **Left-hand MANO model:** the smplx library's left-hand shape model is not mirrored correctly (documented in STATUS.md);
  the effect on the joint labels is about 1 mm.
- **Label accuracy:** checked against hand-clicked joints, the labels are about 8–11 mm from the clicks overall, and about
  twice as accurate as Ultraleap at the fingertips (9 vs 18.6 mm).
