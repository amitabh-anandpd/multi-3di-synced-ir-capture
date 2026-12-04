# Status

## Works
- `leapc.py`: ctypes LeapC access, multi-device, no compiled bindings (SDK 6.2.0).
- `spike_two_cams.py`: both 3Dis stream IR images at the same time.
- `list_devices.py`: stable names (cam_A = …6195, cam_B = …6230). Survived swapping the USB ports.
- `capture_multi.py`: simultaneous capture of both cameras into a session folder. Since 2026-10-27
  frames go to `cam_X/frames.bin` (raw, offsets in `frames.csv`); `session_io.py` reads both this and
  the older PNG sessions; `tools/export_png.py` exports PNGs.
- `tools/stream_health.py`: FPS, drops, jitter, latency, queue depth per camera, for one or more sessions.

## M3 capture (2026-10-26, 60 s, both cameras, one Intel USB 3.2 controller, no hub)

| camera | frames | FPS | dropped | max writer queue | latency |
|---|---|---|---|---|---|
| cam_A | 5383 | 89.7 | 0 | 3 | 8.0 ms |
| cam_B | 5383 | 89.7 | 0 | 5 | 8.0 ms |

Disk: ~0.85 GB per camera per minute (PNG level 1).

## M3b depth preview (2026-10-26)
- `depth_preview.py` works end to end: distortion map -> rectified 400×400 virtual pinhole pair
  (±45°, f = 200 px) -> SGBM -> `.ply`. Rows line up in the rectified pair.
- The distortion map layout was verified against LeapC's `LeapRectilinearToPixelEx`: 0.6 px median
  error (see `leapc.distortion`).
- Calibration per unit (now saved in session.json): imagers parallel, offset only in x.
  Baselines from the extrinsics: cam_A 63.86 mm, cam_B 65.75 mm. Device-info baselines are rounded (63 / 65 mm).
- LeapC's `K` and `D` don't behave as a pixel-space OpenCV model (f ≈ 1.28, c ≈ −2). They're saved but not used.
- First desk scene: an arm at ~31 cm came out as a clean surface. Dark or far areas have no IR return, so no depth.
- Hand (cam_B, `sessions/2026-10-26_032559`, `--zmin 150 --zmax 600 --min-gray 40` + Open3D statistical
  outlier removal): palm, four fingers and thumb come out as one dense, clean surface. Skin under the IR
  LEDs matches well; smooth white plastic and the plain desk match poorly (9–16 % of pixels valid per frame).
- Limits seen: nothing closer than ~103 mm (128 px max disparity), the left 128 px columns never get depth
  (SGBM), and far/dark areas have no IR return.
- Size check on the hand: ruler 150 mm, cloud 165.5 mm (CloudCompare point picking, units are mm) -> +10 %.
  Lateral size is X = (u - c) * baseline / disparity, so the virtual f cancels; the error comes from
  disparity or point picking, not the rectification focal length. Likely cause: SGBM edge fattening
  (5 px block, ~2-3 px per edge, ~2 mm/px at 400 mm) on an edge-to-edge measurement.
  No global scale correction applied. To confirm: a rigid flat object at ~30 cm, measured between marks
  inside its face rather than at its silhouette.

## Measured
2026-10-26, SDK 6.2.0, 2 × 3Di, 10 s runs:

| run | camera | FPS | frame_id gaps | ts jitter | service→host latency |
|---|---|---|---|---|---|
| together | …6195 (id 1) | 89.3 | 7 | 1.03 ms | 9.5 ms |
| together | …6230 (id 2) | 89.3 | 7 | 1.05 ms | 10.0 ms |
| alone | …6195 | 89.3 | 7 | 1.01 ms | 8.4 ms |
| alone | …6230 | 89.3 | 7 | 0.98 ms | 8.3 ms |

Images: 384×384 per eye, 1 byte/pixel, IR format.

## M4 stream health (2026-10-27, `tools/stream_health.py`) — passed

After switching capture to one raw `frames.bin` per camera (plugged in):

| run | cam_A FPS | cam_B FPS | drops | jitter | latency | max queue |
|---|---|---|---|---|---|---|
| A alone, 20 s | 90.0 | — | 0 | 0.27 ms | 9.4 ms | 96 |
| B alone, 20 s | — | 90.0 | 0 | 0.40 ms | 8.1 ms | 166 |
| together, 20 s | 89.2 | 89.2 | 0 / 1 | 1.0 ms | 11 ms | 97 / 48 |
| together, 60 s | 89.1 | 89.3 | 2 / 1 | 1.0 ms | 12.5 ms | 107 / 92 |

Together vs. alone: −1 % FPS, 0.03 % frames dropped. Disk: ~3 GB/min for two cameras (raw, uncompressed).

Before the fix, with one PNG per image (20 s runs):

| run | cam_A FPS | cam_B FPS | writer queue |
|---|---|---|---|
| alone, AC, empty scene | 89.7 | 89.2 | 12 / 253 |
| together, PNG level 1, person in cam_B view | 60.8 | 60.3 | ~500 |
| together, PNG level 0, empty scene | 70.4 | 70.3 | 8 |
| together, PNG level 0, written outside OneDrive | 76.3 | 75.8 | 6 |
| together, image writes stubbed out | 89.4 | 89.4 | 0 |

No frame_id gaps in any run: the cameras slow down, frames aren't dropped. Cause: file creation
(~360 PNGs/s), which starves the tracking service. A person in view costs a further ~9 % (hand tracking).
On battery everything is worse. Fixed by writing one raw file per camera (above).

## M5 frame pairing (2026-10-27, `pair_frames.py`) — passed

Nearest device timestamp to each cam_A frame, groups kept only if |gap| ≤ half a period (5.55 ms) and
no frame is reused.

| session | FPS | groups kept | median gap | mean \|gap\| | p95 \|gap\| | max |
|---|---|---|---|---|---|---|
| 122505 (60 s, raw) | 89 | 99.3 % | −0.05 ms | 0.54 ms | 3.28 ms | 5.54 ms |
| 122334 (20 s, raw) | 89 | 99.6 % | −0.64 ms | 0.72 ms | 1.19 ms | 5.24 ms |
| 121816 (PNG era, slowed to 74 FPS) | 74 | 91.3 % | +0.02 ms | 3.14 ms | 5.78 ms | 6.38 ms |

- At full rate the two cameras' frames arrive nearly in step: 85–99 % of pairs within 1 ms per 5 s
  window, with the median drifting only ~0.003 ms/s (−0.14 → +0.03 ms over 60 s).
- Outliers are mostly isolated single frames (206 runs, median length 1): timestamp jitter, not
  a phase change. In 122505 they grow after 45 s (within 1 ms: 98 % → 53 %).
- Whether device_ts reflects exposure time or arrival time is unknown; M6 (physical event) decides
  how far these gaps can be trusted.

## M6 physical sync (2026-10-27, `tools/check_sync.py`) — passed

Session 2026-10-27_154818: both cameras aimed at one desk spot (~20–30 cm, aimed with
`tools/live_view.py`), hand slapping it; 83.5 FPS on both, 91.6 % of frames grouped.

| event (s) | best lag (groups, + = cam_B later) | r |
|---|---|---|
| 0.13 | 0 | 0.79 |
| 0.93 | +1 | 0.72 |
| 2.28 | +1 | 0.70 |
| 2.83 | 0 | 0.75 |
| 3.97 | 0 | 0.69 |

5/5 in the same or adjacent group (1 group = 11.4 ms); whole-session best lag 0 (r = 0.57).
So groups.json pairs frames taken within about one frame of each other, and device_ts can be
trusted to that level. Method: motion energy per camera (most-changed cell of a 12×12 grid),
cross-correlated ±0.75 s around each event. Comparing threshold-crossing times instead gave
20–90 ms differences, because each camera sees the hand enter its view at a different moment.

## Hand-in-view runs and camera phase (2026-11-04)

| session | setup | FPS | drops | groups kept | median gap | \|gap\| p95 |
|---|---|---|---|---|---|---|
| 214824 (30 s) | 180°, ~35 cm apart, still fist | 90.0 / 90.0 | 0 / 0 | 99.9 % | +1.13 ms | 1.43 ms |
| 220133 (60 s) | 90°, 35 cm from the spot, moving open hand | 89.8 / 89.8 | 0 / 0 | 95.0 % | −5.14 ms | 5.44 ms |

- A moving hand didn't lower FPS here, so it doesn't explain the 83.5 FPS of the M6 session.
- The cameras' relative timing differs between sessions, so the small gaps in M5 can't be assumed. Cause not
  known yet (2 sessions, and the rig moved between them). 220133 sits near the worst case of half a period
  (5.55 ms), steady within ~0.2 ms over 60 s.
- Most of 220133's lost groups come from that offset sitting on the half-period limit, not from bad frames.
  By gap alone, 97.4 % fall within `--max-gap 0.5` and 99.9 % within 0.55.
- `check_sync.py` on 220133: 4/4 clear events within one group, but 6 of 10 were unclear (r below 0.5). Whole-session
  best lag 0 (r = 0.62). At 11.1 ms per group this can't tell a 1 ms offset from a 5 ms one.
- The Control Panel and tray were running during 220133 and FPS stayed at 89.8, so the panel running doesn't always
  slow capture.

## M7 interference at 90°, cam_A with cam_B on (2026-11-04, `tools/interference.py`)

Sessions 221801 (alone) and 221843 (with B), dark flask on the desk, 35 cm from each camera, gap +4.04 ms:

| | brightness | saturated | flicker | valid depth (mean of 6 samples) |
|---|---|---|---|---|
| alone | 27.4 | 0.00 % | 0.04 % | 3.3 % |
| with B | 27.5 | 0.00 % | 0.04 % | 4.2 % |

- cam_B's LEDs appear in cam_A's image as two small bright spots left of the target, with reflections in the desk.
  The whole-image numbers miss them, so the tool now also reports the share of strongly changed pixels.
- No glare on the target or desk elsewhere. The extra depth with B on is unexplained; these spots may add points.
- An earlier pair (220836 / 220955, clear bottle) showed 10 % less depth with B on, but the scene shifted between runs.
- Gap by session: +1.13, −5.14, −2.26, +4.04, −0.25 ms. The last two had no replug between them (as instructed, not
  verified), so a new capture alone appears to change it. No pattern, and no way to set it yet.
- Run 3 (222531, gap −0.25 ms): no glare at the closest gap so far, brightness +0.3, LED spots still visible. Its
  0.722 % changed pixels come mostly from the flask and probably cam_A shifting after run 1, so it can't give a
  fine comparison against the alone run.
- Not tested yet: cam_B with cam_A on.

## M7 interference at 180°, cam_A with cam_B on (2026-11-04)

Sessions 223209 (alone) and 223251 (with B), ~70 cm apart, flask between them, gap −4.57 ms: brightness 25.4 both,
0 % saturated, flicker 0.04 % both, 0.001 % of pixels changed, valid depth 3.5 % alone vs 3.7 % with B.

Not a worst-case result: the flask sits near the centre of both views, so it probably blocks the direct line between
the cameras. Direct LED exposure at 180° is untested. cam_B with cam_A on is also untested.

## M7 interference at 90°, cam_B with cam_A on (2026-11-06)

Raised, tilted-down rig. Sessions 015040 (B alone) and 015119 (with A), white boxes on the desk: brightness 15.1 → 15.3,
0 % saturated, flicker 0.64 → 1.08 %, 0.088 % of pixels changed by > 30 gray levels. No visible glare on the scene.
(Earlier alone run 014719: +0.3 brightness, 0.321 % changed.) The together run had 791 / 783 frames in 10 s (~79 FPS).
Both directions at 90° are now tested: interference is negligible.

## M7b merge check at 90° (2026-11-05, `tools/merge_check.py`) — passed on a flat board with depth scale correction

Board session 004009 (hand-held 7 × 10 board, 25 mm squares, 90 s), object session 004211 (10 s; it shows the checkerboard standing on the desk, not a box, so the
gap is measured on a flat board; recheck with a real 3D object), rig at 90°,
~33 cm from the spot. Board seen by both cameras in 175 of 1269 sampled groups, 117 used (board moved < 0.3 mm
between the two cameras' exposures), board positions spanning 151 × 67 × 139 mm.

| | cam_A square size | cam_B square size | corner residual (median / p95) | object overlap | gap (median / p90) |
|---|---|---|---|---|---|
| raw stereo depth | 23.99 mm (−4.0 %) | 22.13 mm (−11.5 %) | 7.57 / 15.42 mm | 69.7 % | 6.82 / 11.05 mm |
| `--scale-fix` (×1.042, ×1.130) | 25 | 25 | 3.53 / 9.04 mm | 68.5 % | **3.90** / 9.42 mm |

Transform cam_B → cam_A: rotation 93.6°, translation 367 mm (scaled).
- The stereo depth of both cameras reads short at ~30 cm near the edge of the view, cam_B by 11.5 %. The M3b phone
  check (−1 to −4 %) was near the centre. The scale fix comes from the board session and is applied unchanged to
  the separate object session. The cause (baseline, coarse 64 × 64 distortion map, ~2 px row error between L and R) is not known.
- Earlier attempts failed: 235105 (board propped on the desk, one pose, gap 9 mm) and 002558 (board faced cam_B and sat
  at the edge of cam_A's view; seen by both in 5 groups).
- Session 005553 (dark metal flask): 9.8k / 6.3k points, 22.5 % overlap, gap 7.98 mm median. Dark and shiny
  objects give sparse IR stereo depth.
- Raised, tilted-down rig (2026-11-06): board 011406, object 011610 (again the board propped on the desk, person in
  cam_B's view), ~40 cm from the cameras. 44 views used, rotation 90.2°, corner residual 6.23 / 15.13 mm, overlap
  29.2 %, gap **4.76** / 12.16 mm median / p90 with `--scale-fix`. cam_B still reads 11.8 % short, cam_A 3.2 %.
  Session 000248 (Control Panel open, ~47 FPS, board ~45 cm and rarely still) gave only 3 usable views.
- Session 012845 ("book", same calibration 011406): the scene was the board standing on the desk plus a metal can
  in front, no book. Overlap 20.5 %, gap 6.48 / 12.89 mm.
- Session 013241 (small white cardboard boxes on the desk, ~45 cm, calibration 011406, person faintly in cam_B):
  first real 3D object. 84k / 52k points, overlap 32.8 %, gap **5.09** / 12.12 mm median / p90 with `--scale-fix`.
  At the 5 mm target; the overlap includes the desk. Closer placement (20–25 cm) not tried yet.
- The board corners are found only with OpenCV's `CALIB_CB_FAST_CHECK` turned off and with a ±56° rectified view.

## Stereo depth error per device (2026-11-06, `merge_check.py --depth-fit`)

Fitted from board square size (lateral size is right, depth is not): disparity = f · b_eff / z_true + d0.

| | effective baseline (nominal) | disparity offset at f = 266.7 px | board 004009 / 011406 |
|---|---|---|---|
| cam_A (…6195) | 71.1 / 70.9 mm (63.9) | −3.82 / −3.18 px | fit residual 0.40 / 0.32 px |
| cam_B (…6230) | 70.4 / 70.8 mm (65.8) | +2.73 / +2.38 px | fit residual 0.17 / 0.25 px |

- The same values come out on two different rigs, so they belong to the devices. The error depends on depth
  (square-size error vs depth correlation +0.71 to +0.90 for cam_A, −0.70 to −0.85 for cam_B), so a pure scale can't
  remove it. A disparity offset of ~3 px is ~0.6° of toe between each unit's L and R imagers, which LeapC's
  extrinsics (identity rotation) don't report; the ~2 px L/R row mismatch also points at imager rotation.
- After the fit, board squares measure within −2 to +1 % (p10–p90) on both cameras.
- Merge gap (median, mm): 004211 raw 6.82 / scale 3.87 / depth fit 3.51; 013241 7.09 / 5.45 / 4.46;
  013839 6.96 / 5.39 / 4.99. (`--scale-fix` now uses every board view, not only still ones, so its numbers differ
  slightly from the M7b section.)
- Remaining corner residual 3–5 mm median. A full per-unit stereo calibration from the board (rotation between L and R,
  dense distortion map) is the proper fix for phase 2.

## M8 sequential mode (2026-11-06, `capture_multi.py --sequential`) — passed

- LeapC 6.2.0 has no per-device LED or pause control (`LeapSetPause` pauses the whole service; checked the full
  function list in LeapC.h). Instead the other 3Dis are disabled in Windows with `pnputil /disable-device`
  (instance id `USB\VID_2936&PID_1202\<serial>`, needs an Administrator terminal) and re-enabled afterwards
  (also on error / Ctrl+C). Without admin rights it prompts to unplug / replug. `pnputil` exits non-zero for
  "Device is already enabled", which is treated as success.
- `pair_frames.py` pairs a sequential session by time since each camera's first frame.
- Session 021241 (white boxes, 10 s per camera, admin terminal): 898 / 837 frames; both devices back to OK afterwards.
  cam_B flicker 0.66 % vs 0.64 % unplugged (015040) and 1.08 % with cam_A on (015119); 0.053 % of pixels changed vs
  the unplugged run (lowest of all pairs), brightness +1.2. So cam_A's LEDs were off.
- Merged with board 011406 and `--depth-fit`: overlap 35.7 %, gap **4.35** / 12.18 mm median / p90.

## N0 per-unit stereo calibration (2026-11-06, `tools/dense_map.py`, `calib_unit.py`) — rows pass, size not yet

- The 64×64 LeapC distortion map is 1.2 raw px (median) from LeapC's own `LeapRectilinearToPixelEx`, with a
  +0.6 to +0.75 px vertical bias on the right imagers. `tools/dense_map.py` builds the exact map per imager from the
  live device into `units/<serial>_dense_800_1.5_256.npz`; `stereo.Cam` uses it when present. With it, the L/R row
  error drops from 0.7–1.8 px to 0.18–0.26 px median even without any stereo fit.
- `calib_unit.py` (cv2.stereoCalibrate on the board, fit 011406, test 004009, 25 mm squares) finds a rotation between
  each unit's imagers, mostly about the vertical axis (toe-in): cam_A 0.16–0.30°, cam_B 0.56–0.68°; baseline 69.5–70.2 mm
  (LeapC says 63.9 / 65.8); fitted f 254–260 px vs 266.7 from LeapC.

| test session 004009 | squares p10 / median / p90 | row error median / p95 |
|---|---|---|
| cam_A LeapC parallel | −4.5 / −3.3 / −1.7 % | 0.26 / 0.93 px |
| cam_A calibrated (f, centre fitted) | +0.4 / +1.0 / +1.8 % | 0.20 / 0.84 px |
| cam_B LeapC parallel | −11.8 / −10.9 / −9.5 % | 0.18 / 0.54 px |
| cam_B calibrated (f, centre fitted) | +0.1 / +0.5 / +1.4 % | 0.17 / 0.65 px |

- Reprojection rms stays ~1 px with every model (fixed K, free K, extra k1/k2, coarse or dense map), so what is left is
  not lens distortion. A ~+1 % size bias remains on both units; it does not depend on the square value used (that
  scales everything). Likely causes: a slightly bent board (it is paper on card, hand-held; triangulated corners sit
  2.4–3.7 mm rms off a plane, about what 0.3 px of disparity noise gives at 40 cm) or corner-finding noise on the
  dim IR images.
- `units/<serial>.json` holds the free-K fit (K, R, T per unit).

## N1 rig calibration (2026-11-06, `calib_rig.py` → `rig.json`) — code done, exit not met at ~40 cm

Board 011406 with the N0 unit calibrations: 260 views seen by both, 85 still views used, rotation 87.1°.

| | corner residual median / p95 | gap 013241 | gap 021241 (sequential) | gap 013839 |
|---|---|---|---|---|
| `--depth-fit` (M7b tool) | 4.85 / 13.03 mm | 4.46 | 4.35 | 4.99 |
| units + rig (N1) | **3.82** / 10.99 mm | 5.13 | 5.30 | 4.74 |
| units + rig, +1 % size bias removed | 3.63 / 11.02 mm | 5.07 | 5.23 | 4.69 |

- The rig itself is precise: fitting on random halves of the views gives rigs 0.09° / 0.21 mm apart at the board.
- Corner residual grows with distance (2.86 mm under 35 cm, 3.24 at 35–45, 4.77 beyond 45 cm), as triangulation noise
  does (≈ z² / (f·b) ≈ 10 mm per px of disparity at 44 cm). The 2 mm target is below the noise at this distance.
- Gap noise floor: one camera against itself (10 frames vs 10 others) gives 1.65–2.29 mm median. The two cameras sit
  ~3 mm above that; not explained yet (SGBM on surfaces seen at a slant, per-unit accuracy). SGBM clouds agree with
  the triangulated corners within 1 mm (checked on 8 board frames), so the cloud path is consistent.
- Next test at the N2 distance (~25 cm) with a rigid board: noise should drop ~3× (z²).

### N1 at ~25 cm (2026-11-06, board 033648 on a rigid backing, boxes 033854) — current rig.json

- 243 views seen by both, 97 used, positions spanning 208 × 140 × 142 mm, rotation 89.6°, translation 270 mm.
- Corner residual **2.64** / 9.38 mm median / p95 (3.82 at ~40 cm; target 2). Boxes gap **4.80** / 12.58 mm; noise
  floor (each camera against itself) 1.63 / 1.90 mm at ~250 mm.
- The ~3 mm excess over the noise floor did not shrink with distance, so it is systematic. The desk, seen by both near
  the lower edge of their views where the board never went, comes out as two planes 5.7° apart (cam_B's desk points
  sit 9.25 mm IQR off cam_A's plane vs 1.6–1.95 mm about their own). The gap on and off the desk is the same (4.9 / 4.8).
- Units refitted with LeapC's focal fixed (rotation + baseline only): residual 3.94, gap 5.24, so the free-focal units
  stay.
- Board 032231 (cameras not moved, board small and seen side-on by cam_A) gave only 7 still views in one spot; its rig
  was 2.2° off. `calib_rig.py` now refuses to make a rig from < 20 views or < 50 mm of board positions the current
  `rig.json` unless `--force`.
- Not resolved: accuracy away from where the board was. Options: board views covering the edges of both views and a
  joint bundle adjustment of all four imagers, or an ICP refinement of the rig on the scene (N6).

## N2 hand sessions (2026-11-06, rig 033648) — recorded, FPS below target

`capture_multi.py` now writes LeapC's hand tracking to `cam_X/tracking.csv` (25 joints + palm, wrist, elbow per hand;
struct sizes checked against LeapC.h 6.2.0).

| session | pose | FPS A / B | hand tracked A / B | palm distance A / B (LeapC) |
|---|---|---|---|---|
| 035647 | open, still | 87.5 / 87.5 | 0 / 96 % | – / 321 mm |
| 035726 | fist, still | 85.6 / 85.5 | 100 / 100 % | 200 / 252 mm |
| 035752 | pinch, still | 82.6 / 82.9 | 100 / 100 % | 200 / 258 mm |
| 035809 | spread, still | 85.1 / 84.6 | 100 / 100 % | 201 / 253 mm |
| 035830 | point, still | 79.2 / 79.0 | 100 / 100 % | 273 / 345 mm |
| 035901 | slow motion, 20 s | 87.3 / 87.6 | 100 / 100 % | 261 / 326 mm |
| 035942 | fast motion, 20 s | 85.4 / 85.4 | 100 / 100 % | 253 / 319 mm |

- No frame-id gaps (stream_health): the cameras delivered fewer frames, nothing was dropped. Plugged in (battery
  status 2). Cause of 79–87 FPS not known yet (exit asks ≥ 88). Timestamps are exact, so pairing is unaffected.
- The hand is visible in both views in all sessions (contact sheet checked); the person's head and body are in view too.
- cam_A's LeapC tracking found no hand in "open still" although the hand is in its image.

## N3 per-frame depth (2026-11-06, `depth.py`) — passed

Still-hand sessions 035726, 035752, 035809, 035830, 035647 (cam_A of 035647 skipped: no LeapC tracking), 20 frames per
camera. Hand mask: LeapC joints projected into each unit's rectified image (bone lines 20 mm wide, thumb 24, palm
polygon), kept where IR-bright and not > 80 mm behind the joints. The LeapC tracking space maps to a unit's frame as
(x, y, z)_unit = (−x, z, y)_leap with the origin at +baseline/2 (found by fitting joint depth to the SGBM depth;
joints land on pixels with gray 102–114). Each frame is compared with the median of its 10 neighbours (±55 ms), since
a hand held in the air drifts over 10 s (against one mid-session median the error read 1–47 mm).

| SGBM setting | depth on hand pixels | single-frame vs local median, median abs | time per frame per camera, full / hand box |
|---|---|---|---|
| block 5, 3-way, uniqueness 10 | 78.4 % | 0.84 mm | 85 / 6 ms |
| block 7, 3-way, uniqueness 10 | 78.1 % | 0.73 mm | 84 / 6 ms |
| **block 5, 3-way, uniqueness 5** (default) | **84.6 %** | 0.85 mm | 86 / 6 ms |

- Matching only the hand box gives the same depth (0.00 mm difference) in ~6 ms instead of ~85 ms.
- cam_A gets depth on fewer hand pixels (56–74 %) than cam_B (92–99 %); the hand is closer to cam_A (≈180–200 mm).
- This measures single-frame noise, not accuracy (accuracy is the rig / unit calibration, N0–N1).

## N4 hand segmentation (2026-11-07, `segment.py`, labels from `tools/label_hands.py`) — strict IoU 0.86, not 0.9

42 hand-painted frames (21 per camera, 3 per N2 session) in `labels/`. The labeller starts from "IR-bright near the
hand", not from segment.py's mask. Mask: LeapC joints (other camera's via rig.json when this one has no hand) ->
depth in the joint box -> bright pixels within 40 mm of a bone -> arm cut 10 mm past the wrist -> holes filled.

| | IoU median (min) | frames ≥ 0.9 | ignoring 2 px along the painted edge: median (min) | ≥ 0.9 |
|---|---|---|---|---|
| cam_A, all 21 | 0.848 (0.479) | 24 % | 0.906 (0.489) | 57 % |
| cam_A, without the 3 side-on open-hand frames | 0.862 (0.763) | 28 % | 0.913 (0.800) | 67 % |
| cam_B, 21 | 0.867 (0.667) | 10 % | 0.913 (0.732) | 62 % |

- 60–66 % of the disagreement lies within 3 px of the painted edge, on both sides; growing the mask by 1–4 px lowers
  IoU. Bone radius 30/40/50 mm and brightness 25/35/45 change the median by < 0.03 (40 mm, 45 chosen).
- Worst frames: cam_A seeing the open hand side-on (035647), where the wrist position is unclear in the image, and
  the small pointing / open hand in cam_B (3–5k px, so edge pixels weigh a lot).
- 110–210 ms per frame per camera, mostly the full-image rectification (only the hand box is matched).

## N5 motion between the cameras' exposures (2026-11-07, `tools/motion_gap.py`) — passed, no correction needed

Single-frame hand clouds (segment.py) of both cameras merged with rig.json (033648), every 9th group of six N2 sessions
(705 groups). Hand motion between the exposures = 95th-percentile joint speed (LeapC) × |cam_B − cam_A gap|.

| session | pose | speed mm/s | gap ms | motion mm | hand cloud gap mm | overlap |
|---|---|---|---|---|---|---|
| 035726 | fist | 16 | 3.25 | 0.05 | 4.14 | 89 % |
| 035752 | pinch | 7 | 3.41 | 0.02 | 4.16 | 85 % |
| 035809 | spread | 10 | 3.47 | 0.03 | 4.62 | 90 % |
| 035830 | point | 13 | 3.41 | 0.03 | 4.14 | 88 % |
| 035901 | slow motion | 30 | 3.93 | 0.11 | 3.77 | 97 % |
| 035942 | fast motion | 377 | 4.26 | 1.57 | 4.01 | 95 % |

- By motion: < 0.25 mm 4.12 mm (507 groups), 1–2 mm 3.98 (75), 2–4 mm 4.01 (44), > 4 mm 4.26 (6). Still 4.12 vs moving
  3.95 mm; correlation with motion −0.09. The ~4 mm calibration gap hides motion up to ~4 mm, so no time correction now.
- Caveats: nearest-point distance barely sees motion along the surface; the fastest recording moves only 1.6 mm (median)
  between exposures. Revisit after the calibration gap shrinks, or for faster motion.

## N6 fused hand cloud per frame (2026-11-07, `fuse.py`) — passed (just)

| session | frames | points / frame | same-surface point-to-plane gap | nearest-point gap | overlap |
|---|---|---|---|---|---|
| 035809 spread, still (every 3rd) | 268 | 45 701 | **2.93 mm** | 4.66 mm | 89 % |
| 035942 fast motion | 1607 | 32 397 | **2.27 mm** | 4.05 mm | 95 % |

- Single-frame noise floor (a camera against its next frame): 0.48–1.00 mm, so the ~4 mm nearest-point gap is not noise.
- At 90° the cameras mostly see different sides of the hand; only 14–16 % of near cam_B/cam_A point pairs are the same
  surface (normals within 30°). Nearest-point distance pairs points across a finger's thickness, so the exit uses
  point-to-plane distance on same-surface pairs.
- A per-session ICP refinement (fit on half the frames, checked on the other half) did not help: still hand 9.4 mm /
  0.9° for 4.70 → 4.36 mm, fast motion 3.5 mm / 1.9° for 4.03 → 4.12 mm. Not used; the rig error is not a rigid offset.
- Playback (fused/playback.mp4, front = cam_A view and side views) shows one hand, no doubling, in the fast-motion
  session; cam_A sees this hand nearly edge-on and its points form depth layers.

## N7 MANO fit (2026-11-07, `fit_mano.py`) — accuracy passes; finger lengths only roughly checkable

Setup: MANO downloaded by the user into `mano/` (git-ignored, licence); `tools/convert_mano.py` turns the chumpy
pickles into plain numpy (chumpy does not install on Python 3.11). torch 2.13 (CPU) + smplx.
Hand: left (cam_A's LeapC says left in every frame; cam_B calls it right in some fist / pinch frames).

- Shape (betas) from 12 frames of fist, pinch and spread (fused): point-to-mesh 2.60 mm median (27 s) → `mano_shape.json`.
- Per frame: start from the previous frame (first frame from LeapC joints), point-to-plane at the nearest MANO
  vertex + weak LeapC joint pull + pose prior + smoothness; ~0.9 s per frame on CPU. Offline Gaussian smoothing of
  pose / orientation / position (`--post SIGMA`).

| session | frames | point-to-mesh as fitted | smoothed | jitter (joint acceleration) median / p95, as fitted → smoothed |
|---|---|---|---|---|
| 035809 spread, still (every 3rd frame) | 268 | 2.43 mm | 2.41 mm (σ 2) | 2.13 / 8.66 → 0.10 / 0.36 mm/frame² |
| 035942 fast motion (every 2nd frame) | 804 | 3.07 mm | 3.17 mm (σ 1) | 4.35 / 15.37 → 1.70 / 6.14 mm/frame² |

σ 2 on fast motion: 3.51 mm (lags the motion). Exit: ≤ 3 mm still ✓, ≤ 5 mm motion ✓. Overlay videos:
`<session>/mano/overlay.mp4`; the mesh sits on the points in front and side views.

Finger lengths. The user measured on the palm side, from the crease at the finger base to the tip: index 55, middle
63, ring 60, pinky 50, thumb 35 mm (thumb: from its last joint), palm width 78 mm (outside edges). MANO has joints, not
creases; with the crease taken halfway along the proximal phalanx: index 65 (+10), middle 66 (+3), ring 65 (+5),
pinky 50 (0); thumb last joint → tip 37 (+2). Moving the assumed crease by a quarter of the bone changes these by
~8 mm, so ruler lengths can't check better than ~±5 mm. MANO knuckle-centre width 64 mm (not comparable to 78 outside).
MANO MCP → tip: 82 / 83 / 79 / 61 mm; LeapC's own: 70 / 75 / 67 / 57 mm.

### N7 open question: fingertip length (2026-11-07)

- The fused cloud reaches past MANO's fingertips: points assigned to each MANO distal segment extend (p95 along the
  finger) index 9, middle 4–9, ring 3–7, pinky 0–4, thumb ~11 mm. Both cameras agree (per camera within ~2 mm), and
  the fingers are 73–83° from cam_A's view direction, so these are not view-ray streaks.
- Fit settings are not the cause: trim 0.95, no LeapC joint pull and a weaker shape prior change MANO's lengths by
  < 4 mm and held-out accuracy by 0.01 mm (3.05 vs 3.06).
- Either the cloud's fingertips are inflated (stereo edge smear + IR glow around bright skin; the ruler and LeapC both
  suggest shorter fingers than the cloud) or MANO's 10 shape parameters can't lengthen one finger on its own.
- Phone tests (2026-11-07_042950 front: dark glass, no depth; _043714 back): inconclusive, because the edge position
  depends on the brightness threshold (back median 70, bright shirt behind it, the phone's side visible to cam_A).
- Clean test still to do: white paper on a dark book cover (sharp bright/dark edge, exact A4 size).

## N8 evaluation (2026-11-07, `tools/evaluate.py` → `evaluation.json`)

All seven N2 sessions fused (every 3rd frame; fast motion every frame) and fitted (fast motion every 2nd fused frame),
smoothed with σ 2 (still) / σ 1 (motion); every 2nd fitted frame evaluated (1338 frames). `fit_mano.py` now takes
cam_B's LeapC joints via rig.json when cam_A has no hand (open still).

| session | pose | frames | surface mm (median / p90) | hand speed mm/s | jitter mm/frame² | vs LeapC raw / offset removed, mm |
|---|---|---|---|---|---|---|
| 035647 | open, still | 135 | 2.70 / **3.28** | 48 | 0.25 | 21.8 / **16.0** |
| 035726 | fist, still | 135 | 2.51 / 2.79 | 38 | 0.24 | 19.5 / 9.3 |
| 035752 | pinch, still | 130 | 2.48 / 2.56 | 31 | 0.17 | 14.8 / 2.0 |
| 035809 | spread, still | 134 | 2.41 / 2.50 | 16 | 0.09 | 9.7 / 1.7 |
| 035830 | point, still | 121 | 2.37 / 2.48 | 32 | 0.21 | 17.9 / 3.1 |
| 035901 | slow motion | 281 | 2.72 / 2.94 | 56 | 0.64 | 12.6 / 7.3 |
| 035942 | fast motion | 402 | 3.14 / 3.68 | 399 | 1.69 | 14.1 / 11.3 |

By hand speed (95th-percentile joint speed): 0–50 mm/s 2.47 mm (641 frames), 50–150 2.75 (328), 150–400 3.16 (170),
400+ 3.12 (199); vs LeapC (offset removed) 4.1 / 8.8 / 11.9 / 10.0 mm.

MANO vs LeapC by joint type, raw / offset removed: wrist 20.1 / 5.8, knuckles 12.3 / 5.9, middle joints 14.9 / 8.2,
end joints 15.8 / 8.9, tips 15.9 / 8.9 mm. The raw offset is mostly definition (where each model puts its joints).

Where it is weakest:
- Open hand, still: the only pose over 3 mm at p90 (3.28) and 16 mm from LeapC. cam_A sees the hand edge-on and had no
  LeapC tracking, so the start comes from cam_B (which calls the hand "right" in 67 of 841 frames).
- Fist: 9.3 mm from LeapC with the surface still at 2.51 mm: curled fingers are hidden, so the cloud constrains them less.
- Fast motion: surface 3.1 mm (target 5); the worst frames (4.2–4.9 mm) bunch around frames 39327–39348 and 38143–38197.
- MANO vs LeapC grows with speed (4 → 10–12 mm). Not a time lag: shifting LeapC's joints by ±1–10 frames only makes it
  worse (best at 0: 11.2 mm; ±2 frames 12.3–12.9). With no ground truth for moving joints, which one is off is unknown.
- Fingertip length: open (see N7).

## Rig recalibrated after the cameras were moved (2026-11-11, `calib_rig.py`) — current rig.json from 184155

The cameras were remounted, so the old rig gave a 10 mm gap and 1 % overlap on a hand (180927). `stereo.find` now
falls back to `cv2.findChessboardCornersSB` when `findChessboardCorners` fails: on board 183206, cam_B found the
board in 56 of 76 sampled frames instead of 11, and both cameras together in 23 instead of 3.

| board | still views | rotation / distance | corner residual median / p95 | hand check, same-surface gap |
|---|---|---|---|---|
| 183206 | 72 | 94.7° / 346 mm | 2.69 / 6.45 mm (box check 181644: 5.07 mm) | 183309: 2.48 mm, 100 % overlap |
| 184155 (camera moved again; **current**) | 28 | 96.7° / 380 mm | 3.12 / 9.72 mm | 184301: 2.46 mm, 98 % overlap |

Both pass N6's 3 mm on a hand; the corner residuals stay above N1's 2 mm, as with the old rig. cam_B has an object
close to its lens (blurred blob at the top and bottom of its view); cam_A is further than 25–30 cm from the scene.

## N9 hand sessions at the closer rig, fitted on Kaggle (2026-11-11/12, `fit_batch.py`, `fit_kaggle.ipynb`)

Cameras moved closer (rig from board 230458: 92.2°, 254 mm apart, corner residual 2.74 mm). Six 30 s left-hand
sessions, fused every 3rd frame (free fast every 2nd): same-surface gap 1.72–2.67 mm, ~38k points per frame (3× the
N2 sessions). FPS was 52–60 in five of them (Control Panel probably open).

MANO fitted with `fit_batch.py` on a Kaggle T4: all frames of a session at once, every frame starting from LeapC,
neighbours tied by a smoothness term, plus propagation passes (each frame tries the result 1, 2, 4 … 16 frames away).
Check against fit_mano.py on 2026-11-06_035901 frames 300–380: 2.71 vs 2.79 mm, 5.5 vs 9.6 mm from LeapC (offset
removed); without propagation 2.93 mm (a stretch stuck near LeapC's start). On the laptop CPU it is ~7 s per frame.

Bug found and fixed: fits that start each frame afresh can switch between the two axis-angle forms of the same
orientation (e.g. 132° about u and 228° about −u); smoothing then averaged them into a hand turned ~180° (worst
frames 50–63 mm). `fit_mano.unwrap_rotvec` now makes orient / pose continuous before `--post` smoothing (rotations
unchanged, 0.0000°). That left 10–18 mm frames in wrist rotation: a flat hand seen edge-on fits almost equally well
with palm and back swapped (mesh moves 50–80 mm, joints stay within LeapC's 14–22 mm, fingers point the same way),
and the batched fit switched between the two at 8 steps (wrist rotation) and 1 (free fast). `--post` now smooths each
stretch between switches (orientation step > 90°) separately: worst frame 7.8 mm (free fast), wrist rotation
2.58 / 3.23 mm. Which of the two meshes is right at a switch is not decided; the joint labels are nearly the same.

Repair attempt (2026-11-12, `fit_batch.py --repair`, off by default): on 232756 frames 0–130 it refitted the stretch
after the switch from the frames before it. Surface 2.77 → 2.54 mm, largest mesh step 56.8 → 34.7 mm, but a new
switch appeared at step 86 and those frames' joints went from 18.0 to 36.6 mm from LeapC's. Not used; which side of a
switch is right needs ground truth (PLAN.md P2).

Training data for the teammate's `train_kaggle.ipynb`: `tools/pack_drive.py` → `drive_upload/` (13 zips, 1.7 GB, only
labelled frame pairs; tested with the notebook's own loader, pixels identical).

| session | pose | frames | surface mm (median / p90) | speed mm/s | jitter | vs LeapC raw / offset removed |
|---|---|---|---|---|---|---|
| 232548 | open close slow | 240 | 2.39 / 2.58 | 49 | 0.84 | 16.4 / 7.6 |
| 232631 | finger counting | 254 | 2.47 / 2.91 | 77 | 1.13 | 16.1 / 9.6 |
| 232713 | pinches each finger | 285 | 2.38 / 2.67 | 112 | 1.27 | 16.7 / 9.0 |
| 232756 | wrist rotation | 262 | 2.58 / 3.23 | 120 | 1.61 | 16.3 / 12.4 |
| 232838 | free slow | 339 | 2.43 / 2.80 | 194 | 1.26 | 16.7 / 11.4 |
| 232944 | free fast | 412 | 2.47 / 3.02 | 315 | 1.86 | 15.8 / 13.4 |

By speed: 0–50 mm/s 2.35 mm, 50–150 2.40, 150–400 2.50, 400+ 2.68 (p90 3.47). Before smoothing every session is
2.27–2.43 mm. MANO vs LeapC (offset removed) is 9–13 mm, higher than N8's still poses (2–3 mm) and like N8's motion
(7–11 mm); tips 17.9 mm. Numbers in `evaluation_n9.json` (`evaluation.json` stays N8).

## P3 one command per step, P1 rig check (2026-11-12) — done

- `process.py` (pair → fps → fuse → rig check → pack), `finish.py` (Kaggle params.zip → smooth → evaluate → Drive zip),
  `dataset.py` / `dataset.json` (one row per session; people as ids), `tools/rig_check.py` (150 groups into a scratch
  folder, ~1.5 min; `fuse.py --out`), `tools/evaluate.py --out`.
- End-to-end test on the N9 data: process.py on 232548 in 4.5 min (gap 1.72 mm, 479 frames packed — same as the
  first run); finish.py on the Kaggle params.zip reproduced every N9 number (surface 2.38–2.58 mm, worst frame 7.81 mm,
  same zip sizes). rig_check on 232944: 2.71 mm, OK, flags 59 FPS.
- dataset.json (backfilled): 13 sessions, 6,252 fitted frames, all P01 left hand. 2026-11-06_035647 (open still) had a
  3.15 mm rig gap, just over P1's 3 mm; four N2 sessions have no recorded gap.

## P2 edge test with the checkerboard (2026-11-12, `tools/paper_edge.py`) — stereo edges stick out ~5–8 mm

Recorded with the checkerboard (paper on a backing) instead of plain paper: 103212 facing between the cameras,
103250 tilted. cam_A found the board in neither (too oblique), so cam_B only. Per side, the paper edge is taken from
the image (half-brightness between the white margin and the background, along lines out from the printed squares;
corner scale 0.997–0.998) and compared with the 95th percentile outward of the SGBM points on the board plane.
Only sides with dark background behind them are clean (overlay checked): 103212 top and right, 103250 right. The
others have the desk, the box or the holding hand on the board's plane beyond the edge (−12 … +25 mm, not used).

| clean side | as now | left-right check (standard SGBM mode) | erode 3 px | erode 5 px |
|---|---|---|---|---|
| 103212 top | +7.7 mm | +7.6 | +4.4 | +3.5 |
| 103212 right | +6.7 | +5.6 | +4.3 | +3.4 |
| 103250 right | +4.8 | +4.5 | +1.9 | +1.0 |

So the cloud sticks out 5–8 mm past a bright edge, the size of the fingertip overshoot (4–9 mm, N7): the fingertips
are most likely inflated by stereo, not MANO being too short. The 3-way SGBM mode ignores `disp12MaxDiff`; the
left-right check in the standard mode barely helps (not occlusion). Eroding the region with depth by 3 px removes
~3 mm. Next: try a 2–3 px erosion of the hand's depth region in `segment.py` and measure fingertip overshoot,
point-to-mesh and finger coverage. Caveats: one camera, 6 frames per recording, a board rather than plain paper.

## Right hand fails the rig check; boards scatter; rig per session (2026-11-12) — P1

- Rig check of the left hand at 10:21 (102120): 1.98 mm. The 11 right-hand sessions after it (103347–104028):
  5.1–7.1 mm with the same rig. First read as a camera bump — **wrong**: the static room around the edge of each image
  (phase correlation, 41-frame medians, response 0.66–0.95) shifted ≤ 0.15 px in both cameras from 10:21 to 13:43.
- Board calibrations with the cameras fixed: 230458 (last night, 64 still views) 92.2°, 113746 (32 views, 62 FPS)
  93.6°, 134335 (36 views) 89.5°. So a board with ~35 still views is only good to a few degrees; 230458 is kept
  (`./rig.json` and pinned to all 2026-11-12 sessions).
- Not the cause of the right-hand failure: LeapC side labels (both cameras say "right" in the motion sessions),
  the SGBM range (`--max-disp 192`: 6.43 → 6.23 mm), the distance (left 214 / 182 mm, right 206 / 230 mm from
  cam_A / cam_B). Likely: the calibration is good where the boards were held and off by ~4–5° where the right hand
  was (as N1's 5.7° desk-plane mismatch outside the board volume).
- Per-session refinement from the hand points (fuse.py, held-out check) with wider limits (≤ 6–7°, ≤ 25 mm): open still
  3.7° / 9.9 mm, held-out 6.83 → 3.79 mm, same-surface gap 1.78 mm; finger counting 5.3° / 12.4 mm and free fast
  4.3° / 12.7 mm (6.7 → 3.9, 6.5 → 4.0; these two agree within 1.0° / 2 mm); wrist rotation 7.7° / 27 mm and no
  held-out gain (6.67 → 6.64, not used). Open still differs from the other two by 2.5–2.9°: no single correction.
  `process.py --refine` (≤ 6° / 20 mm) fuses with it; the rig check then decides what is packed.
- Rig per session: `stereo.rig_path(session)` — a session's own `rig.json` wins over `./rig.json` (fuse.py,
  segment.py, motion_gap.py, pack_drive.py). `process.py` pins the current rig into a session before fusing;
  `tools/set_rig.py <board> <sessions | --dates FROM TO>` gives sessions another board's rig. Pinned now: N2 → board
  033648, N9 + all 2026-11-12 → board 230458. `tools/rig_check.py` also prints the hand's distance from each camera.
- Rig from the hand itself, tried: matching the palm-centre and wrist paths of both cameras' LeapC tracking (robust
  Kabsch, ~700–1,500 pairs per session) on the six N9 sessions gives 7–36° and 17–39 mm away from the board rig
  (residual 6–12 mm): LeapC's palm sits differently per view and the hand moves only 5–14 cm. Not usable; a real
  self-calibration would fit MANO per camera and solve the rig with the poses. Not pursued now.
- So: one rigid base for both cameras with the cables tied down, a board at the start and end of every sitting and
  after any bump, boards with many still poses (≥ 60) spread through the whole hand space, and the hand kept in the
  space the board covered. With a board for every camera position, nothing has to be re-recorded.

## P4 first right hand (2026-11-12, `process.py --person P01 --hand right --refine`)

11 sessions (5 still, 6 motion; 88 FPS). With the per-session rig correction 8 pass the rig check: open still 1.76 mm,
fist 1.89, pinch 2.47, spread 1.58, open close slow 2.28, finger counting 2.32, pinches 2.71, free fast 2.69. Not
packed: point still 5.84 (correction 14°, rejected), wrist rotation 3.68 (no held-out gain), free slow 5.77 (6.7° over
the limit). `shapes/P01_right.json` from the 4 still sessions: 2.72 mm; MANO MCP→tip thumb 95.3, index 81.6, middle
84.2, ring 80.6, little 63.0 mm (left hand: 95.4 / 82.0 / 82.6 / 79.5 / 61.0). 5,477 frames fitted on Kaggle.

`finish.py` (fit_inputs/evaluation_20261112_1959.json): MANO surface 2.14–2.54 mm per session (open still 2.46, fist
2.34, pinch 2.50, spread 2.54, open close slow 2.29, finger counting 2.14, pinches 2.41, free fast 2.26), worst frame
4.04 mm (left hand N9: 7.81); jitter 0.12–1.27; no palm/back switches (the first sessions packed with the wrong-side
LeapC filter); MANO vs LeapC with the offset removed 1.2–9.2 mm (left N9: 7.6–13.5). dataset.json: 24 rows, 11,029
fitted frames (P01 left 6,252 + right 4,777 after smoothing).

## P2 hand-clicked joints (2026-11-12, `tools/click_joints.py`, `tools/eval_clicks.py`) — first ground truth

50 frames clicked (2 per camera from each of the 13 fitted P01-left sessions). Projection of MANO into both cameras
checked on an overlay. All frames: MANO 13.1 mm median from the clicks (p90 33.1), LeapC 14.0 (30.7). Overlays: on
the fist (035726) the clicks follow the outline (joints not visible; excluded); wrist rotation 232756 cam_A is a
real MANO failure (88 mm, hand turned the wrong way: the mirrored-start session, fixed in code but not refitted);
fast/curled poses are off.

Without the fist (46 frames): per-frame MANO < 10 mm in 16 frames (LeapC 8), 10–20 mm in 24 (25), ≥ 20 mm in 6 (10):
232944 cam_A/B, 035647 cam_A, 035942 cam_A/B, 232756 cam_A. On the 40 frames under 20 mm, per joint: wrist 24.6
(LeapC 17.4; MANO's wrist joint sits inside the hand, the click at the crease), knuckle 10.7 (13.3), middle joint 9.7
(12.3), end joint 11.0 (11.3), tip 11.8 (19.0) mm — across the view, at the joint's depth.

Along / across the finger (click minus MANO, mm): knuckle −2.8 / 7.7, middle joint +3.4 / 4.7, end joint +6.7 / 4.4,
tip +6.1 / 3.7. The clicked end joints and tips lie ~6 mm beyond MANO's, and end joints are not affected by stereo
edge smear: **MANO's fingers are ~6 mm too short**, so the cloud's overshoot past MANO's tips (4–9 mm, N7) is mostly
real finger, and the board edge test's +5–8 mm does not carry over to fingertips.

3D (`eval_clicks.py`, 24 moments clicked in both cameras, rays meeting within 15 mm): MANO vs triangulated clicks
wrist 31.0, knuckle 11.9, middle joint 13.5, end joint 12.2, tip 13.2 mm (median). Knuckle-to-tip lengths, clicks vs
MANO: index 90.9 / 81.9 (+8.9), middle 93.4 / 82.7 (+10.6), ring 88.9 / 79.4 (+9.7), little 73.4 / 64.2 (+9.8);
thumb +26.5 (the clicked thumb base sits nearer the wrist than MANO's first thumb joint: definition).

Why the fit keeps the fingers short — shape refits on the same 12 still frames, all ~2.56 mm to the cloud and all
8–12 mm short of the clicks: trim 0.8 → 1.0, LeapC pull 0.02 → 0, both, both + 10× weaker shape prior. Not the
weighting. MANO's shape space can reach the clicked lengths (betas within ±2.2 give index 89.8, middle 92.6, ring 89.4,
same palm width), so the cloud simply does not demand longer fingers.

**Open (2026-11-12): clicks vs ruler disagree.** The ruler (palm-side crease to tip: index 55, middle 63, ring 60,
little 50 mm) plus a typical 20–25 mm from the knuckle centre to that crease gives ~77–88 mm, closer to MANO than to
the clicks. Clicked knuckles may sit at different places in the two cameras (bump vs crease), stretching triangulated
lengths. Decider: ruler on the back of the hand, fingers straight, knuckle centre to tip (skipped for now). If ~90 mm
for the index: add a finger-length term to the shape fit; if ~80 mm: MANO is right and the clicks need a tighter
definition.

## N9 left hand refitted with the wrong-side LeapC fix (2026-11-13, Kaggle, `fit_inputs/n9_v2/`)

Surface 2.36–2.65 mm (as before); MANO vs LeapC with offset removed 7.3–9.5 mm (before 7.6–13.5; wrist rotation
12.4 → 7.5). Impossible palm/back switches (> 90° within 6 camera frames): free fast 0 (its one turn is over an
18-frame gap), wrist rotation 4 (before 5) — 277 of its 524 frames have no usable LeapC start (cam_A lost the hand,
cam_B called it "right"). Clicked joints, all frames: MANO 12.3 mm (before 13.1), tips 12.3 (13.4); LeapC 14.0.
2026-11-11_232756 marked `exclude` in dataset.json until its switches are resolved (needs a start that does not come
from LeapC, e.g. propagating from the neighbouring good frames).

## Capture requirement: keep the Ultraleap Control Panel closed (2026-10-27)

With the Control Panel open, FPS fell to ~50 together (45–58 per camera; which camera was slowest changed
between runs) even with no disk writes. Closed: 89.9 / 90.0 alone, 88.0 / 88.4 together. Restarting the
service did not help on its own. `capture_multi.py` now prints a warning if the panel is running.

## Open issues
- A bad USB connection made cam_B silent. Control Panel warning: "USB hub or low powered port".
  Service log: "Broken device detected, missing frame data". Fixed by reseating the cable and restarting.
  capture_multi.py now aborts if a camera sends nothing in 2 s.
- Disk use (~3 GB/min for 2 cams, raw) limits long sessions. Fine for bursts.
- The 64×64 distortion map is coarse (0.6 px error). For phase 2 depth, consider saving a dense
  `LeapRectilinearToPixelEx` table at capture time, as the old repo's `rect_lut.npz` did.
- Sessions recorded before 2026-10-26 00:53 have no calibration in session.json.

## Resolved
- 7 single-frame ID gaps per 10 s in M1: gone in the M3 run (0 drops). Probably the same failing USB link.

## Log
- 2026-10-26: M1 passed. Root cause of the earlier zero-frame result: devices have to be opened
  from device events inside the poll loop (subscribe, then set the policy). Enumerating with
  LeapGetDeviceList after polling gave no frames. No Control Panel "background apps" setting is needed.
- 2026-10-26: M2 passed. Names stayed stable after unplugging and swapping the ports.
- 2026-10-26: M3 passed after cam_B's USB fault was fixed (reseat + restart). 60 s, 0 drops on both cameras.
- 2026-10-26: M3b pipeline working. Known-object size check pending.
- 2026-10-26: First clean hand point cloud from cam_B. cam_A not detected in this sitting.
  `depth_preview.py` now defaults to the newest session.
- 2026-10-26: M3b passed (roughly): hand size +10 % vs. ruler. Rigid-object check still to do.
- 2026-10-26: `depth_preview.py` density work, on the hand session (`--size 800 --max-disp 256 --zmin 150
  --zmax 600 --min-gray 40`): 1 frame 47k points; `--frames 10 --min-hits 0.3` (per-pixel median of 10
  frames) 78k points with the wall and hand filled in as continuous surfaces. Also: right image rendered
  128 px wider so the left strip gets depth; `--block`/`--speckle` flags (smaller values keep thin
  objects but add noise). Thin dark objects (pen) still mostly missing; glossy desk gives a mirrored ghost.
- 2026-10-26: M3b passed. Rigid object (phone, back to camera, `sessions/2026-10-26_235243`, --size 800):
  depth 443 mm (IQR ±5 mm), height 160.7 vs 166.64 mm (−3.6 %), width 77.6 vs 78.43 mm (−1.1 %);
  extent from the phone's image box × median depth / f. A 67 mm CloudCompare pick was top-to-middle,
  not a scale error.
- 2026-10-27: M4 passed after switching capture from per-image PNGs to one raw file per camera
  (60 s together: 89.1 / 89.3 FPS, 0.03 % drops).
- 2026-10-27: M5 passed: 99.3 % of frames grouped, median gap −0.05 ms, p95 3.3 ms (60 s session).
- 2026-10-27: First three M6 recordings invalid: no hand inside either view, and ~52–58 FPS because the
  Ultraleap Control Panel was open. `tools/check_sync.py` written; detection uses the most-changed cell
  of a 12×12 grid so a local hand motion stands out.
- 2026-10-27: M6 passed (5/5 events within one group). Added `tools/live_view.py` for aiming the
  cameras without the Control Panel.

## P01 shape refit with finger-length and palm-width constraints (2026-11-14)

Ruler measurements (back of hand, knuckle centre to tip): thumb 72, index 96, middle 105, ring 95, little 80 mm.
Click triangulation (3D, MCP to tip): index 90.9, middle 93.4, ring 88.9, pinky 73.4 mm.
Ruler runs ~5 mm longer (over the knuckle bump vs joint centre); clicks are the more conservative target.
Palm (index MCP to little MCP): ruler 70 mm.

Shape fit test on P01 left (12 still frames from 035726/035752/035809), varying finger and palm weights:
| finger w | palm w | fit mm | index | middle | ring | pinky | palm |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 2.52 | 85.3 | 85.6 | 83.0 | 62.6 | 63.2 |
| 0.02 | 0 | 2.64 | 90.3 | 92.8 | 89.5 | 69.0 | 62.2 |
| 0.02 | 0.02 | 2.58 | 90.1 | 91.4 | 89.3 | 69.9 | 69.0 |
| 0.1 | 0.02 | 2.63 | 90.8 | 92.3 | 90.0 | 70.9 | 67.3 |

Chosen: finger 0.02, palm 0.02 — cloud fit unchanged (~2.5 mm), lengths within 2 mm of clicks, palm 69 mm (ruler 70).
Implemented as `--click-lengths INDEX MIDDLE RING PINKY` and `--palm-mm FLOAT` on `fit_mano.py --shape`
(weights fixed at 0.02 each; targets stored in shapes/<person>_<side>.json under "measurements").

**Refitted shapes (2026-11-14):**
- P01 left (035726/035752/035809): fit 2.49 mm; index 88.9, middle 91.3, ring 87.5, pinky 73.3; palm 69.2 mm
- P01 right (103347/103432/103509/103540/103619): fit 2.46 mm; index 89.0, middle 93.8, ring 88.4, pinky 72.2; palm 69.9 mm

All 23 sessions repacked (`fit_batch.py --pack`); Kaggle refit pending.

## Full dataset refitted with corrected shapes (2026-11-15, Kaggle params (3).zip)

23 sessions (N2 left × 7, N9 left × 5 + 232756 excluded, right × 11), surface median **2.42 mm** (min 2.11, max 3.36).

| session | notes | surf mm | p90 | speed mm/s | jitter | LeapC centred |
|---|---|---|---|---|---|---|
| 035647 | N2 open still | 2.95 | 3.41 | 73 | 0.49 | 9.8 |
| 035726 | N2 fist still | 2.46 | 2.60 | 60 | 0.37 | 4.9 |
| 035752 | N2 pinch still | 2.55 | 2.67 | 60 | 0.31 | 3.1 |
| 035809 | N2 spread still | 2.29 | 2.34 | 22 | 0.13 | 1.7 |
| 035830 | N2 point still | 2.34 | 2.50 | 46 | 0.31 | 2.6 |
| 035901 | N2 slow motion | 2.58 | 2.77 | 58 | 0.68 | 5.5 |
| 035942 | N2 fast motion | 2.69 | 3.01 | 455 | 1.02 | 5.1 |
| 232548 | N9 open close slow | 2.41 | 2.65 | 56 | 0.88 | 7.7 |
| 232631 | N9 finger counting | 2.46 | 2.96 | 94 | 1.45 | 11.0 |
| 232713 | N9 pinches | 2.36 | 2.76 | 113 | 1.49 | 10.1 |
| 232756 | N9 wrist rotation (excluded) | 3.35 | 3.83 | 126 | 1.62 | 7.5 |
| 232838 | N9 free slow | 2.39 | 2.87 | 211 | 1.50 | 9.6 |
| 232944 | N9 free fast | 2.46 | 3.18 | 355 | 1.90 | 9.7 |
| 103347 | right open still | 2.23 | 2.28 | 20 | 0.12 | 1.0 |
| 103432 | right fist still | 2.39 | 2.82 | 81 | 0.54 | 10.5 |
| 103509 | right pinch still | 2.44 | 2.55 | 50 | 0.33 | 3.2 |
| 103540 | right spread still | 2.31 | 2.42 | 27 | 0.13 | 1.4 |
| 103619 | right point still | 2.57 | 2.68 | 49 | 0.30 | 2.2 |
| 103645 | right open close slow | 2.24 | 2.47 | 78 | 0.70 | 9.3 |
| 103737 | right finger counting | 2.11 | 2.37 | 84 | 0.72 | 7.8 |
| 103822 | right pinches | 2.33 | 2.76 | 147 | 1.37 | 10.2 |
| 103904 | right wrist rotation | 3.36 | 4.44 | 217 | 1.93 | 16.7 |
| 103949 | right free slow | 2.63 | 3.09 | 168 | 1.27 | 8.2 |
| 104028 | right free fast | 2.19 | 2.52 | 300 | 1.21 | 7.5 |

MANO vs LeapC centred by joint type (all sessions): wrist 4.3, knuckle 5.6, middle joint 7.4, end joint 8.7, tip 14.1 mm.
Worst frame: 103904 right wrist rotation frame 17322 at 9.45 mm / 1296 mm/s.
Wrist rotation sessions (232756 left excluded, 103904 right 3.36 mm) are the weakest: they put the hand edge-on and speed is high.
Drive zips ready in drive_upload/ — upload to shared Drive sessions/ folder.

## Full dataset refitted with thumb constraint (2026-11-15, Kaggle params (4).zip)

Ruler: thumb CMC-to-tip ~115 mm (MANO was 94 mm → now 110–112 mm). Added --thumb-mm to fit_mano.py --shape.
23 sessions, surface median **2.42 mm** (range 2.13–3.80 mm; wrist-rotation sessions still worst).

Speed bands: 0–50 mm/s 2.33 mm; 50–150 mm/s 2.43 mm; 150–400 mm/s 2.58 mm; 400+ mm/s 2.71 mm.
MANO vs LeapC centred by joint: wrist 4.5, knuckle 5.8, middle 7.6, end 8.8, tip 15.1 mm.
Worst frame: N9 free fast 232944 at 8.01 mm / 229 mm/s.

Palm/back switches: 232756 left wrist rotation 8 switches (excluded); 232944 N9 free fast 2; 103904 right wrist rotation 11.
103904 right wrist rotation: 3.33 mm surface, 11 switches, worst frame 7.68 mm — not yet excluded but weakest session.
Drive zips rebuilt (24 × 65–437 MB) in drive_upload/ — not yet uploaded.

## P2 label accuracy with right-hand sessions included (2026-11-17, 99 clicked frames)

99 frames across all 24 sessions (49 right-hand added), 1695 joint observations.

MANO vs clicks (2D projection):
  wrist 19.8 mm (p90 26.9) | knuckle 11.7 | middle joint 10.3 | end joint 10.7 | tip 9.0 | **all 10.9 mm**
LeapC vs clicks: all 14.2 mm → MANO beats LeapC by 3.3 mm.

3D triangulated finger lengths (48 stereo moments):
  index  clicked 90.7  MANO 91.2  diff −0.4 mm  ✓
  ring   clicked 86.1  MANO 88.9  diff −3.1 mm  (acceptable)
  middle clicked 94.7  MANO 89.8  diff +3.4 mm  (MANO still a bit short)
  little clicked 71.3  MANO 73.4  diff −1.4 mm  ✓
  thumb  clicked 119.5 MANO 111.6 diff +7.9 mm  (MANO short; click CMC uncertain)

Flagged sessions (cam_A MANO error > 20 mm):
  035647 cam_A 31.5 mm — open still, hand edge-on to cam_A (known weak case)
  232756 cam_A 21.4 mm — excluded wrist rotation
  103619 cam_A 22.6 mm — right point still, palm/back ambiguity at that pose
  103904 cam_A 33.2 mm — right wrist rotation with 11 switches; cam_B not clicked (no matching frame)

P2 exit criterion (median joint error per type): met for all types except wrist (19.8 mm — wrist joint sits under skin,
click and 3D position differ). No correction applied to fingertips; p90 error at tips is 29.2 mm (2D projection) but
mostly the 3D depth direction (not visible from one camera).

## P6 disk cleanup (2026-11-17)

Deleted 75 raw sessions not in dataset.json and not referenced by any doc or script (Oct 26 – Nov 12 test and failed runs):
46 GB freed. 44 session folders remain: the 22 active dataset sessions, the board sessions, and the 15 sessions that
docs or scripts still reference (calib_unit / calib_rig / merge_check / paper_edge inputs, HANDOFF re-fuse rigs).
Their rig.json files are kept in each session folder that needs one.
The shape and dataset files were not touched.

## Wrist-rotation refit with ±128 propagation shifts (2026-11-17, Kaggle params (5).zip)

232756 (left): switches 8 → 4, surface 3.80 → 2.58 mm. 103904 (right): switches 11 → 11, surface 3.33 → 3.30 mm (all 826
frames have a LeapC start, so LeapC itself flips; longer shifts do not help).
Clicked frames (eval_clicks) unchanged: 232756 cam_A 21.4 mm (LeapC 12.8), 103904 cam_A 33.0 mm (LeapC 19.5). The labels
on these frames are wrong, not just switched, so both sessions stay `exclude` in dataset.json.
`finish.py` now skips excluded sessions when packing for the Drive (before, it packed them; the two zips were deleted).
The ±128 shifts stay (harmless; better surface for 232756). Open: an orientation start that does not come from LeapC
(e.g. the clicked frames as anchors), or re-record wrist rotation slower with the palm facing between the cameras.

## P02 recorded, both hands (2026-11-18/19)

Second person in the dataset (P01 was the only one until now). 26 sessions recorded in one sitting, 23 packed for
Kaggle (13,205 frames, 195 MB), 3 excluded.

**Rig.** Board `2026-11-18_223925`, 77 views, board volume 214 x 96 x 184 mm. Corner residual 2.90 mm median /
8.71 p95 — worse than the old rig's 2.64 mm on that measure, but the hand gap on the first hand session was
**1.62 mm** with 99 % overlap, the best of any sitting so far. The two numbers disagree because the corner residual
is measured on the board and the hand gap where the hand actually is: P01's right hand scored 5–7 mm from a rig whose
corner residual looked fine, because the board had never been held there. Sweeping the board through the whole hand
space (including the edges of both views) is what fixed it. Rig gaps this sitting: left 1.58–3.52 mm, right
2.06–5.01 mm, with 21 of 26 under 3 mm.

**Protocol changes from P01** (PLAN.md P4): wrist rotation recorded slowly with the palm kept in the gap between the
cameras, and two sessions added that P01 never had — grasping a small dark matte object, and movement out to the
edges of the shared view. The right-hand wrist rotation passed its rig check at 2.45 mm with 2,421 correctly-sided
tracked frames; both of P01's wrist-rotation sessions had to be excluded, so the change works on at least one hand.

**Chirality: the rule is not "cam_B is mirrored".** Each camera guesses the hand's side from its own 90° viewpoint, so
cam_A reads a LEFT hand correctly and cam_B reads a RIGHT hand correctly. Wrong-side rows are filtered out, so a
session is usable only if at least one camera labelled it correctly. Two left-hand sessions had **zero** correctly
labelled frames on both cameras (wrist rotation 0 of 2538, grasping 0 of 2549); their packed npz has `has_leap` all
False, so the Kaggle fit would have no initialisation at all. The wrist rotation passed its rig check and looked
healthy, so the rig check does not catch this — count rows in `<session>/<cam>/tracking.csv` whose `type` column
equals the true side before trusting a session.

**Shape fits** (ruler: thumb base-to-tip 100 mm, middle knuckle-to-tip 80 mm, palm width 85 mm):

| | fit | thumb | index | middle | ring | little | palm |
|---|---|---|---|---|---|---|---|
| P02 left  | 2.37 mm | 102.6 | 82.8 | 81.2 | 81.0 | 61.1 | 82.5 |
| P02 right | 2.52 mm |  98.5 | 81.1 | 84.3 | 81.2 | 65.9 | 83.2 |

The left fit was given only `--thumb-mm 100 --palm-mm 85` and independently produced middle 81.2 against the ruler's
80 — a useful confirmation, since no finger length was supplied. P02 is a broad hand with short fingers (P01: middle
105, palm 70), which is the shape diversity the dataset lacked.

The same two flags on the right hand gave thumb 101.9 but pushed middle to 89.5: MANO couples palm width to finger
length, so constraining the palm stretched the fingers into a different optimum. Adding
`--click-lengths 82.8 81.2 81.0 61.1` — the left hand's fitted lengths, assuming the two hands are symmetric — gave
the table above, costing 0.3 mm of surface fit. **Those four targets are not independent measurements**; replace them
once the right hand's joints are clicked and `tools/eval_clicks.py` gives real 3D lengths.

**Excluded** (reasons stored in dataset.json): left wrist rotation and left grasping (no usable tracking; both to be
re-recorded), right pinch still (rig gap 5.01 mm, 68 % overlap, 17.7k points/frame against ~46k for the neighbouring
stills — a pinch self-occludes from one camera). Two sessions that missed the 3.0 mm rig threshold by 0.02 and
0.06 mm (left free fast 3.02, right pinches each finger 3.06) were packed deliberately, since every neighbouring
session in the same sitting sits at 2.1–2.9 mm; judge them on surface error after fitting.

**Open:** the Kaggle fit for these 23, then `finish.py`, clicking P02's joints, and a shape refit with real click
lengths. FPS drifted to 77–80 on several right-hand sessions (Control Panel left open); it does not invalidate the
data but costs frames.

## P02 fitted and packed (2026-11-19)

The Kaggle fit crashed first time on `2026-11-18_230917.npz` ("no frame has LeapC joints to start from"). That
session was marked `exclude` in dataset.json but its `.npz` was still in `fit_inputs/`, so a `fit_inputs/*.npz`
glob picked it up. **`exclude` is read by finish.py but by nothing upstream**, so an excluded session's packed input
still looks uploadable. Worth a guard in `fit_batch.py --pack`: refuse to write an input whose frames all lack
LeapC joints. Re-running with the file removed, and skipping any session that already had `_params.npz`, saved
refitting the 7 that had already succeeded.

All 23 fitted, smoothed and packed. **The dataset is now 45 active sessions, 25,633 labelled frames, 7.3 GB.**

| | sessions | frames | median surface | worst | Drive |
|---|---|---|---|---|---|
| P01 | 22 | 12,428 | 2.45 mm | 3.80 mm | 3.56 GB |
| P02 | 23 | 13,205 | 2.37 mm | 3.12 mm | 3.78 GB |

P02 is the better sitting on both median and worst case. Error scales cleanly with hand speed (2.27 mm below
50 mm/s, 2.79 mm above 400 mm/s), which is the expected shape for a fit that is tracking rather than guessing.

**The wrist-rotation protocol change worked.** Both of P01's wrist rotations were excluded (3.80 and 3.33 mm);
P02's right wrist rotation came in at 2.36 mm. Rotating slowly, after acquiring the lock with an open hand, is
what fixed it.

**Palm/back switches rose from 6 (P01) to 58 (P02), but 48 of the 58 are in the three pose types P01 never
recorded** — edge of view (21 right, 16 left) and grasping object (11). Those three also carry the only surface
errors above 3 mm. One camera sees very little hand in them, so there is not enough surface to resolve which way
round it is. They are kept, not excluded: they are the hard-case coverage the dataset was missing, and
`palm_back_switches` is already a per-session field in dataset.json, so the training side can filter or downweight
without a new convention. The right wrist rotation's 8 switches are the exception worth noting — it passed on
surface error but the hand still flips through edge-on views, so the protocol fixed the geometry, not the
orientation ambiguity.

### Shape measurements: three sources reconciled

P02 supplied a third table, "finger lengths extracted from drawings", for both hands. **The right tracing is
uniformly ~5 % larger than the left**: `right = left x 1.05` predicts index 81.9 (drawing 82), ring 78.8 (80),
little 63.0 (63) and thumb 59.9 (60) — all within 1.2 mm. Only the middle is an outlier (predicted 84.0, drawing
90). A clean constant multiple across every finger is a tracing scale artifact, not anatomy; real left/right
asymmetry is 1–3 mm and irregular. Do not feed the drawing's thumb values to `--thumb-mm`: at 57/60 mm they are
measured from the MCP knuckle, while the flag wants CMC-to-tip (ruler 100 mm, fitted 102.6/98.5).

P02 then confirmed two readings directly — right pinky correct, left not; left thumb correct. **Both are supported
by the scan data, and both are already what the fitted shapes encode:**

| | MANO fit | LeapC | drawing | verdict |
|---|---|---|---|---|
| thumb | L 102.6 > R 98.5 | L 92.8 > R 90.6 | L 57 < R 60 | left longer; drawing's right is the bad value |
| pinky | L 61.1 < R 65.9 | L 54.2 < R 55.3 | L 60 < R 63 | right longer; all three agree |

So no refit is needed — and none should be attempted now in any case, since the betas are embedded in the `.npz`
files already fitted; changing a shape means re-packing and re-running the whole Kaggle fit for that hand.

**LeapC as a cross-check, with limits.** The `leap` array in `fit_inputs/*.npz` is in MANO's 21-joint order, not
MediaPipe's; the indices are `fit_mano.py:41-42`. Assuming MediaPipe order sums the palm metacarpal into every
finger and yields nonsense (index 127–143 mm). LeapC's scatter is too wide to settle 1–5 mm differences (the right
pinky read 58.2 mm open and 52.3 mm spread on the same hand), and its absolutes run ~15 mm short of MANO because
the MCP landmark differs, so only within-LeapC left/right comparison is valid. It confirms direction, never
magnitude. Related: LeapC re-estimates bone length per frame and is poor on curled poses (right middle 79.0 open,
61.5 fist, 53.8 point) — so part of the evaluation's 10–14 mm "vs LeapC" gap is LeapC's error, not ours.

**The right hand's shape is less determined than the left**, and the cause is the lost pinch session: the left
shape was fitted from 5 still poses, the right from 4, because `232011` (right pinch still) failed the rig check at
5.01 mm. Pinch is the pose that most constrains finger length. The right middle slides with the constraints —
81.9 mm unconstrained (residual 2.23), 89.5 mm with thumb+palm only, 84.3 mm with thumb+palm+left's lengths
(residual 2.52) — a 7.6 mm spread from the same point cloud. Re-recording a right pinch still would remove that
slack at its source.

**Open:** upload the 23 new zips; re-record `P02 left wrist rotation`, `P02 left grasping object` and
`P02 right pinch still`; click P02's joints and refit both shapes with real `--click-lengths` (which then requires
re-packing and re-fitting that hand's sessions).

### Bug: every right-hand zip claimed to be a left hand (found and fixed 2026-11-19)

`tools/pack_drive.py` hardcoded the string `(left hand, flat_hand_mean, no PCA)` in the `label_info.json` it
writes, so **all 22 right-hand zips told the consumer they were left hands** — 10 of P01's (already on the Drive)
and 12 of P02's. The side was recoverable from the zip only by string-matching `session.json`'s free-text `notes`.

Impact today is nil: `train_kaggle.ipynb` has `USE_MANO = False` and trains a ResNet-18 regressing the 21 joints,
reading `joints` from `mano/smoothed.npz` and never opening `label_info.json`. The `joints` arrays are correct 3D
positions whatever the side label says. The danger is latent — the notebook already downloads both `MANO_LEFT.pkl`
and `MANO_RIGHT.pkl`, and the moment `USE_MANO` is turned on and the model consumes `orient/pose/betas`, a wrong
side silently mirrors the hand. A mirrored hand is a plausible-looking label, so it would be hard to trace back.

Fixed by deriving the side from `dataset.json`'s `hand` field (the same source `fit_mano.py:131` uses), falling
back to the session notes, and adding an explicit machine-readable `"side"` key so consumers never have to parse
prose:

    "side": side,  # load MANO with is_rhand=(side == "right"); left and right are mirror images

All 23 P02 zips re-packed with the fix before upload (no extra bandwidth, they had not been uploaded).
**P01's 10 right-hand zips on the Drive still carry the wrong string** and need re-packing and re-uploading before
anyone sets `USE_MANO = True`. P01's 12 left-hand zips say "left" correctly but predate the explicit `side` key,
so a consumer relying on it needs a fallback until they are re-packed too.

Worth noting what caught it: a routine integrity check of the zips before upload, not a test. Nothing in the
pipeline validates that a zip's stated metadata matches dataset.json.

### Two guards against the bugs this sitting produced (2026-11-19)

Both of today's bugs were found by luck — one by a Kaggle crash after 7 sessions had already been fitted, the
other by an ad-hoc look inside a zip before uploading. Neither had anything watching for it, so both are now
checked automatically.

**`fit_batch.py --pack` refuses an input with no LeapC joints.** `--fit` initialises from those joints, so an input
without any is unusable — but it failed only on Kaggle, after the earlier sessions in the same run had been fitted,
costing the whole run. `pack()` now returns False and writes nothing when `sum(has_leap)` is 0, and the CLI exits
non-zero naming the refused sessions. That return code is what `process.py:113` already uses to mark a session
failed and leave `fit_input` unset, so an unusable session can no longer reach `fit_inputs/` and look uploadable.
Verified against `2026-11-18_230917`, the session that caused the crash: refused, exit 1, no file written, while a
good session still packs and exits 0.

**`tools/pack_drive.py --verify` checks the packed zips against dataset.json.** For every zip in `drive_upload/`:
it opens, it is listed in dataset.json, it is not marked `exclude`, it holds `mano/smoothed.npz`, and its
`label_info.json` states the same hand dataset.json does. A wrong hand is reported as `WRONG` and fails the check,
because it mirrors the hand once a consumer builds a MANO mesh from it. A zip packed before the `side` key existed
is reported separately and does *not* fail, since its prose is still correct — otherwise the check would fail
permanently on P01's 12 left-hand zips and quickly be ignored.

`finish.py` now runs `--verify` after packing and refuses to print the upload instruction if anything is WRONG, so
the check runs without being remembered.

Verified both ways: it passes on the current 45 zips (exit 0, 12 noted as stale) and catches forged zips — a
right-hand session relabelled left, and one missing its labels entirely (exit 1).

## P2 done: hand-clicked joint error (2026-11-19)

All 46 sessions (P01 + P02) clicked, 191 frames, 3,300 joint observations (`tools/click_joints.py`, `--per 2`
default, frames at 0.2/0.8 through each session). `tools/eval_clicks.py`:

| joint type | MANO mm (med / p90) | LeapC mm (med / p90) |
|---|---|---|
| wrist | 20.9 / 28.8 | 20.1 / 32.8 |
| knuckle | 12.3 / 29.7 | 13.3 / 31.8 |
| middle joint | 10.8 / 24.3 | 13.1 / 24.7 |
| end joint | 9.9 / 25.4 | 11.9 / 28.2 |
| tip | **9.0 / 32.7** | **18.6 / 39.2** |
| all | 11.0 / 27.4 | 14.3 / 31.7 |

**MANO beats LeapC on every joint type.** The fingertip question is answered the opposite way from the
edge-inflation worry raised by the paper test (`paper_edge.py`, +5–8 mm): MANO's tip is the *best*-tracked joint
in the fit, more than twice as good as LeapC's. No fingertip correction is applied.

**The wrist is the clear outlier** at 20.9 mm, nearly double the next worst (knuckle, 12.3). Unresolved whether
this is a real MANO limitation (global translation/orientation has the least point-cloud constraint of anything
fit) or a clicking artifact (the wrist has no visible bone to click against in an IR image, unlike every other
joint). Worth a targeted look before trusting a sub-10 mm number here.

**P0 is NOT resolved by this.** Its exit needs clicks at the specific palm/back switch frames; `click_joints.py`
samples fixed fractions (0.2, 0.8) through each session with no awareness of switches, so this click set settles
P2 but not P0. P0 still needs its own targeted clicks at the 64 switch frames (or a sample of them) before the
repair can be decided.

### Click-derived finger lengths disagree with the shape fit, mainly on P02's thumb and middle

Finger length (knuckle/CMC to tip), median over moments where all 4 joints were clicked in both cameras and
triangulated:

| finger | clicked | MANO | diff |
|---|---|---|---|
| thumb | 116.4 | 109.5 | +10.8 mm |
| middle | 92.8 | 84.8 | +7.3 mm |
| index | 87.9 | 83.4 | +2.3 |
| ring | 84.9 | 81.4 | +1.3 |
| little | 68.9 | 69.1 | +0.8 |

Index/ring/little agree with MANO within 2.3 mm. Thumb and middle are both ~7–11 mm longer in the clicks, and
p25 stays positive on both, so this is systematic, not scatter.

Split by person (isolating labels/joints/ temporarily; not saved, reran eval_clicks.py afterward to restore the
full 191-frame eval.json): P02 alone gives thumb clicked 112.4 vs MANO 100.5 (+12.2), middle clicked 92.0 vs MANO
81.2 (+8.8) — same pattern, same two fingers.

This **contradicts the earlier three-source reconciliation** (ruler 100/80, LeapC ~91/69-79, fit 102.6/81.2, all
agreeing P02's shape needed no refit — see "LeapC joints as a measurement cross-check" above). The clicks now
land closer to the *drawing's* right-middle reading (90 mm) that was dismissed there as a tracing-scale artifact.

Do not refit from this alone. Thumb and middle are exactly the two fingers most exposed to click bias:
foreshortening from the clicked camera's viewpoint inflates apparent length most on whichever finger is most
extended toward the lens, and the thumb's base (CMC, inside the palm) is the single hardest landmark in this
whole scheme to click consistently. Three sources (ruler, LeapC, fit) agree on the shorter length; two (drawing,
clicks) agree on the longer one; the two in the second group share the same observer and the same optical
failure mode, so they are not as independent as two-against-three suggests. Treat as an open question, not a
correction: worth a second, careful click pass on just these two fingers' tips in the stillest frames
(open/spread, not a curled pose where foreshortening is worst) before deciding either way.

### Correction (2026-11-19, later): P02's shapes are wrong; refit from the clicks

The previous section's caution was based on a wrong argument. The click-derived finger lengths are **3D**:
`eval_clicks.py` triangulates each joint from both cameras (rays must meet within 15 mm), so 2D foreshortening does
not apply. And clicks are what the plan always specified for shapes (P4: `--click-lengths` "once the person's
clicks exist"); P01's shapes were fitted that way. `eval_clicks.py` now takes `--person` / `--hand` (filtered runs
leave eval.json alone) and reports palm width as `fit_mano.py --palm-mm` defines it (joint 1 to joint 7).

| P02 | thumb | index | middle | ring | little | palm |
|---|---|---|---|---|---|---|
| left, clicked | 113.6 | 86.8 | 90.7 | 84.2 | 62.4 | 69.2 |
| left, current shape | 101.4 | 83.2 | 81.0 | 80.9 | 67.2 | 82.5 |
| right, clicked | 111.8 | 87.5 | 92.5 | 84.1 | 67.5 | 73.7 |
| right, current shape | 100.1 | 81.1 | 84.8 | 80.6 | 63.9 | 83.2 |

The clicks are trustworthy here: the two hands, clicked independently, agree within 2 mm on index, middle and
ring, and the two asymmetries they show (left thumb longer, right little finger longer) are exactly the two Ravi
confirmed himself. For P01, fitted from clicks with palm 70, clicked palm is 70.8 / 77.4 against MANO 68.9 / 70.4.

**Why P02 went wrong:** its shapes were constrained with ruler numbers (thumb 100, palm 85). A ruler measures
skin-surface landmarks — knuckle width across the outside of the hand, finger length from the visible finger
base — while MANO's joints are joint *centres*, inside the hand. The palm constraint (85 against a clicked
69–74) forced the palm ~10–13 mm too wide, and because MANO couples palm width to finger length, the fingers came
out short; the point cloud alone also under-constrains where the MCP joint sits inside the palm (the first,
unconstrained right fit was short as well). The "left fit independently reproduced the ruler's middle finger"
was therefore not independent confirmation — both were short for the same landmark reason. P02 is not the
"broad hand with short fingers" STATUS described; clicked, its palm (69–74) is close to P01's (71–77) and its
fingers are 2–6 mm shorter.

**Never constrain a shape with a ruler or tracing again — only with triangulated clicks.** Refit:

    python -u fit_mano.py --shape <the 5 left stills> --person P02 --click-lengths 86.8 90.7 84.2 62.4 --thumb-mm 113.6 --palm-mm 69.2
    python -u fit_mano.py --shape <the 4 right stills> --person P02 --click-lengths 87.5 92.5 84.1 67.5 --thumb-mm 111.8 --palm-mm 73.7

Then re-pack all 23 P02 fit inputs (betas are embedded), refit on Kaggle, `finish.py`, re-upload the 23 zips. Do
NOT run `tools/prune_raw.py P02` before the Drive zips are re-packed: `pack_drive.py` needs frames.bin. With the
fingers pinned by clicks, the right pinch still re-record matters much less (it was wanted to constrain exactly
these lengths); the two left re-records are still needed for coverage. The wrist's 20–26 mm click error is
probably the same landmark issue (a clicked wrist is a skin crease, MANO's is the joint centre).

## P02 re-records, 2026-11-20 (partial)

Night takes: left wrist rotation `002354` usable (cam_A labels "left" in 481 frames, but 44 FPS, so thin); left
grasping object `002545` failed again (cam_A saw no hand); right pinch still `002722` good on both cameras. The
grasping take still needs re-recording.

**The cameras moved since the afternoon boards.** The closing board `002809` (rotation 92.3° vs 88.6–89.8°)
gives hand gaps of 2.55 / 2.66 mm on the two good takes; both 2026-11-19 boards give 8.8–8.9 mm and fail. The
closing board is what saved these takes, so it stays mandatory at the end of every sitting. Both takes are pinned
to `002809`, which is also the current `rig.json`.

### P02 shapes refit from clicks (2026-11-20)

Both shapes refit with triangulated-click constraints only (no ruler numbers); the right hand also gets the new
pinch still `002722` as a fifth still pose.

| P02 | thumb | index | middle | ring | little | palm | surface fit |
|---|---|---|---|---|---|---|---|
| left, clicked target | 113.6 | 86.8 | 90.7 | 84.2 | 62.4 | 69.2 | |
| left, new shape | 113.5 | 90.3 | 88.0 | 83.8 | 64.1 | 68.8 | **2.04 mm** (was 2.37) |
| right, clicked target | 111.8 | 87.5 | 92.5 | 84.1 | 67.5 | 73.7 | |
| right, new shape | 109.8 | 89.3 | 89.7 | 88.0 | 72.9 | 73.7 | **2.35 mm** (was 2.52) |

The point cloud never sees the clicks, and it fits the click-constrained shapes *better* on both hands — an
independent confirmation that the ruler-constrained shapes were wrong. Right ring and little land 4–5 mm over
their click targets (the fit weighs clicks against the cloud); everything else is within 3.5 mm.

All 25 P02 sessions (23 + the two 2026-11-20 takes) re-packed with the new betas for one Kaggle run.

### process.py no longer defaults the person and hand

Run without flags, `process.py` wrote both 2026-11-20 takes as **P01, left** (its old defaults), although the
notes say P02. The right pinch was then searched for left-hand LeapC joints, found none, and was refused by the
new pack guard; the wrist rotation packed "successfully" with **P01's** hand shape — wrong, and silent. Now the
person and hand are read from each session's notes ("P02 left wrist rotation"); `--person` / `--hand` override
them, a session whose notes contradict the flags is refused, and so is one whose notes name neither (no default).
A batch mixing people or hands gets each shape fitted from its own stills. Both rows corrected in dataset.json.

## P0 first look: flips are not harmless (2026-11-21)

18 of 28 flip frames clicked (`click_joints.py --switches 1`: the frame just before and just after one flip per
session, both cameras). That is **5 distinct flips** (231235, 232512, 232832, 002354, 002722; 8 camera pairs, which
are not independent). `eval_clicks.py --person P02 --out labels/joints/eval_p02.json` gives per-frame errors.

- **Joints do move at a flip.** Neighbouring frames either side of a flip differ by 40–99 mm mean joint distance in
  the labels (the plan assumed "the joints change little at a switch"). A flip is a wrong-side label, not a cosmetic one.
- **Error at flip frames is large**: median 43.5 mm on the "before" frame, 21.2 mm on the "after" (typical frame
  ~11 mm). In 4 of the 5 flips the "after" side is closer to the clicks; the fifth (232832, right edge of view) is
  bad on both sides (72 / 68 mm: the hand is barely seen).
- **LeapC cannot arbitrate.** In 2 of the 5 flips (231235, 002354) neither frame has LeapC joints, since a flip
  happens where LeapC lost the hand. Where it exists, "closer to LeapC" agreed with the clicks once (002722),
  disagreed once (232512) and was uninformative once (232832). So that rule is not usable.

Too few flips to decide a repair rule (5, with a direction that may simply reflect stretch lengths). Next: the remaining
10 frames, then `--switches 3`; also click mid-stretch frames to see whether the error is only at the flip or
along whole wrong-side stretches. If it is whole stretches, a per-frame quality flag in the packed labels (so
training can drop them) is a safer first step than a repair.

### P0 second look: 134 clicked P02 frames, 11 distinct flips (2026-11-21)

- Error is **concentrated at the flips**: frames adjacent to a flip (0-1 fitted steps) median **30.7 mm** (43 frames,
  p90 49); frames 21+ steps from any flip median **8.4 mm** (87 frames, p90 18). No clicked frames fall 2-5 steps
  out, only 4 at 6-20, so how far the damage reaches is **not yet measured**.
- In 17 of 20 before/after camera pairs (11 distinct flips; pairs from one flip are not independent) the "after"
  frame is closer to the clicks (before 41.4 mm, after 22.8 mm): the stretch before a flip looks systematically worse.
  Unexplained; may point at how fit_batch.py propagates between chunks.
- Share of P02's 13,804 frames near a flip: within 1 step 206 (1.5 %), within 5 steps 613 (4.4 %), within 20 steps
  1,529 (11.1 %). Worst sessions: 232605 right grasping (46 % within 5 steps), 002354 left wrist rotation (38 %),
  232832 right edge of view (30 %).

Proposal, not done: add a per-frame `near_flip` flag (distance in fitted steps to the nearest flip) to the packed
labels so training can drop or down-weight those frames, rather than repair by a rule that cannot yet be justified.
Cost: 1.5-4.4 % of frames. Needs clicks at 2-5 and 6-20 steps from a flip first, to pick the cutoff.

### P0 third look and the `flip_dist` flag (2026-11-21)

35 more clicks (cam_A, `click_joints.py --flip-band 2 5` and `--flip-band 6 20`); 169 clicked P02 frames in all.
Error vs the clicks, separating flip distance from how hard the session is:

| frames | n | median | p90 |
|---|---|---|---|
| flipping sessions, 0-1 steps from a flip | 43 | 30.7 mm | 49.3 |
| flipping sessions, 2-20 steps | 39 | 21.2 mm | 62.8 |
| flipping sessions, 21+ steps | 15 | 12.5 mm | 40.1 |
| sessions with no flip | 72 | 7.9 mm | 15.6 |

Two effects: the 7 flipping sessions (edge of view, grasping, wrist rotation, free fast, the new pinch) are harder
throughout, and within them the error falls with distance from a flip without a clean cutoff. In 6 of 7 sessions
the frames at a flip are worse than those away from one; the left wrist rotation `002354` is bad throughout (31 mm
away from flips too), which supports keeping it off the Drive.

Decision: no repair; a per-frame flag. `fit_mano.py --post` now writes `flip_dist` into `smoothed.npz` (fitted steps
to the nearest flip, -1 = none; `flip_dist()` in fit_mano.py), and `label_info.json` explains it with the advice
"drop 0-1, consider <= 20" (1.5 % and 11.1 % of P02's frames). Existing P02 smoothed.npz files were patched with the
same function (flip counts cross-checked against dataset.json: exact) and the P02 zips re-packed. P01's zips do not
have the key (its sessions are in archive 1.zip; P01 has 6 flips); consumers must treat a missing key as unknown.

## A new person's shape comes from clicks before the first fit (2026-11-21)

P02 needed two Kaggle runs: fit with a guessed shape, click, refit the shape, fit again. Now:

    python process.py --latest 13            # fuses; a person/hand with no shape and no clicks is held back
    python tools/click_joints.py --person P03 --hand left --still --per 3
    python process.py --no-fuse --latest 13  # shape from the clicks, then pack -> one Kaggle run

- `tools/clicks3d.py`: the triangulation, camera transform and length/palm measures, moved out of `eval_clicks.py`
  so both tools use one copy (eval_clicks output checked identical before/after, both P02 hands).
- `tools/click_shape.py --person --hand [--fit]`: clicked finger lengths, thumb and palm width (median per
  measurement, >= 5 moments each, exit 2 if fewer) and the `fit_mano.py --shape` command; reproduces eval_clicks'
  clicked numbers exactly on P02.
- `click_joints.py --person / --hand / --still`: before a fit, frames come from the fused clouds, minus those with
  < 500 points that `pack()` drops, so the choices equal the frames the fit will label (checked on 3 sessions).
- `process.py`: no shape -> `click_shape.py --fit`; too few clicks -> sessions held back with the exact click and
  re-run commands; `--no-fuse` reuses fused clouds and the recorded rig gap.

Tested on P02 left with its shape moved aside: without clicks the session was held back and nothing written; with
clicks the shape came out at 2.06 mm surface fit (hand-run refit: 2.04 mm) and the session packed. The real shape and
fit input were restored afterwards (fit input byte-identical).

## Faster clicking: what helps and what does not (2026-11-21)

Measured on P02's clicks (scratch script; 1 px ~ 0.76 mm at the hand):

- **LeapC-projected suggestions are not worth pre-filling.** 105 P02 frames: median 22 px from the click; 18 of 19
  joints per frame are > 8 px off. Shifting the skeleton by one dragged anchor (middle MCP) leaves 17 of 19 to fix,
  two anchors (wrist + middle MCP, similarity) the same: the error is per finger (LeapC's bone lengths change frame
  to frame), not a shared offset. Dragging a joint costs about what clicking it does. MANO suggestions (after a fit)
  are better (median 12-16 px, ~35-43 % within 10 px) but exist only after the first fit.
- **How many moments a shape needs.** Redrawing subsets of P02's moments (p90 error of the median vs all): ~15
  moments per measurement keep every length within ~3.5 mm, 20 within ~3 mm.
- **Which poses to click.** Useful measurements per clicked moment (of 6): open still 6.0, spread still 5.8, edge
  of view 5.0, ... fist 2.8, pinch 2.5, point 0.5, wrist rotation 0.1. Clicking all 5 stills at `--per 3` yields
  ~9 samples per measurement; clicking only open + spread at `--per 8` (32 frames, the same time) yields ~16.

Recommendation: click open and spread stills only, ~8 moments each; test MediaPipe-style 2D keypoints on the IR
images against the same clicks before building any pre-fill; markers only in a separate, excluded session.

Done (2026-11-21): `click_joints.py --poses open spread` (matches the notes "open still" / "spread still", so not
"open close slow"); process.py, click_shape.py and PLAN.md now suggest `--poses open spread --per 8`: 32 frames per
hand, checked on P02 (exactly its two open and two spread stills).

## P03 sitting 2026-11-30: findings (before fitting)

- **`segment.drawn_mask` aborted the whole fuse on the two "edge of view" takes** (`cv2.line` thickness assertion).
  A hand at the edge of one camera's view is seen only by the other; that camera's LeapC joints are moved across via
  rig.json, and some land BEHIND the lens (z -54 and -47 mm measured), where the bone thickness f*w/z is huge or
  negative and the pixel position infinite. Fix: joints with non-finite or z <= 10 mm are left out of the mask
  (their bones skipped, the hull built from the rest), pixel coordinates clipped, thickness capped at 32000.
  Checked: identical masks to the old version on 204 normal frames of 5 sessions; on the cross-camera path the old
  version errored on 1 and 4 frames, the new one on none. P01/P02 never hit this (no edge-of-view takes before P02,
  and P02's were seen from the right side).
- **Power plan**: the default Balanced plan gave 77 FPS; `powercfg /setactive SCHEME_MIN` gave 86 FPS.
- **Boards**: 211326 (residual 3.65 mm) and 212048 (2.62 mm); P03 open-still hand gap 2.30/2.93 vs 2.09/2.88 mm.
  The last board is pinned to all 26 takes; the cameras were stable, so no closing board.
- **Side check**: 23 of 26 usable; retake left grasping object (failed: no left hand named), left wrist rotation
  (37 %), right grasping object (29 %).
- **Rig check**: 6 takes exceed 3.0 mm (left point still 4.16, left wrist rotation 3.20, left grasping 3.17,
  right pinch still 3.08, right point still 6.33, right pinches each finger 3.63); re-fused with `--refine`.
- **Clicks**: P03 left measured from 11 moments (little finger from 3 moments that agree to 1.6 mm).

## P03 (2026-11-30/12-01): finish, exclusion, left-index test

- `2026-11-30_215622` (right edge of view) excluded: surface 6.08 mm, 61 palm/back flips, jitter 12.8. Its zip moved to
  drive_hold/. P03 is now 22 active sessions.
- Left hand: the index is 7.6 mm longer than the clicks (p25-p75 -9.4 to -6.7 mm). Tested `fit_mano.py --click-weight`
  (new; default 0.02 keeps every earlier shape identical):
  finger terms at 2.0: index 84.5 (good), but thumb 101 vs 122 and palm 67 vs 79 (bad), surface 2.33 mm.
  All terms at 0.5 or 2.0: index 89.6 (no change), surface 2.71 mm (worse than 2.52).
  Conclusion: MANO ties palm width to finger length, so the clicked index, thumb and palm cannot all be matched
  together; the current shape (2.52 mm, thumb/middle/ring/palm within 5 mm) is kept. Open: check the index clicks
  themselves (where the index knuckle was clicked) on the next visit.
- P03 left: 10 sessions packed; excluded: point still (rig gap 4.16); held out: wrist rotation, grasping object. P03 right: 12 packed (215622 now excluded). P03 total: 22 active.

## Left-hand MANO shape bug, and the P03 left-index gap explained (2026-12-01)

**smplx loads MANO_LEFT with shape directions identical to MANO_RIGHT's** (checked: |left - right| = 0 on x, y and z).
For a mirrored hand the x column must be negated (smplx issue #48; InterHand2.6M and others apply
`shapedirs[:, 0, :] *= -1` to the left layer). `fit_mano.Hand` does not, so on every left hand the shape (beta)
deformations act mirrored across the hand. Visible symptom: all three left shapes have the index longer than the
middle finger (P01 90.0/88.9, P02 90.3/88.0, P03 90.4/87.8); all three right shapes the other way round, as do the
clicks on every hand.

Test, P03 left refit from the same clicks: with the fix, thumb 117.9 -> 119.6, middle 87.8 -> 90.5, palm 76.3 -> 79.3
(clicked 122.2 / 93.0 / 79.0) and surface 2.56 -> 2.52 mm; ring 87.0 -> 93.2 and little 65.6 -> 72.0 overshoot the
clicks (90.4 / 66.6); index unchanged at 90.4. Net: ~3 mm less total disagreement over the 6 measurements.
Impact on labels is small: the joints are fitted to the point cloud with that same model, and left hands are only
~1 mm worse than right vs the clicks (P03 8.8 vs 7.9, P01 11.5 vs 9.8 mm).
**Not applied yet**: every left shape and every packed left session uses the model as loaded, so the fix must be a
single batch over ALL left hands (P01 left needs its sessions extracted from archive 1.zip), with a flag in the shape
files so old and new betas cannot be mixed, and the same fix in whatever builds meshes from the betas downstream.

**The P03 left-index gap is a click effect, not the shape.** Along-the-finger offset of each clicked joint from the
fitted one: P03 left index MCP +12.5 mm (towards the tip), PIP +4.0, DIP +5.0, tip +2.9, so the clicked index is
~9.6 mm shorter; other fingers' MCPs +5.2/+7.4, other hands' index MCPs +3.5/+4.5/-2.3. In that view the knuckle was
most likely clicked on the knuckle bump/crease instead of the joint centre. Re-click a few P03 left index knuckles
deliberately at the joint centre before trusting 82.6 mm.

## Training: dataset v1 baseline, and dataset v1.1 (2026-12-02)

First full leave-one-person-out run (`train_kaggle_v1.ipynb`, dataset v1 = 68 sessions, WRIST_RELATIVE and AUGMENT
off, IMG 256, 15 epochs; `training_results/v1_baseline/results.json`). Median per test session:

| test person | model | Ultraleap | mean-hand floor |
|---|---|---|---|
| P01 | 48.4 mm | 16.2 | 84.4 |
| P02 | 34.7 mm | 16.9 | 72.1 |
| P03 | 39.3 mm | 18.2 | 69.6 |
| mean | 40.8 mm | 17.1 | |

The model learns pose (about half the mean-hand floor) but is ~2.4x Ultraleap on an unseen person. Train 4.8 mm,
held-out frames of the training people ~12 mm, unseen person 35-48 mm: generalising to a new person is the problem.
Worst sessions: edge of view (100-113 mm) and wrist rotation.

**The 7 P01 sessions of 2026-11-06 were recorded in a different camera layout**: cam_B on the other side of cam_A
((-151, 119, 190) mm in cam_A's frame, against (193..227, -36..-41, 155..166) on every later day), with the hand ~20 cm
elsewhere in cam_A's view. Their labels are correct (per-session rig), but the images of a pose look completely
different. As P01's test sessions they scored 106-215 mm (worse than the mean hand), against 21-77 mm for P01's other
sessions (median 42.1 mm without them).

**Dataset v1.1 = v1 minus those 7 sessions** (`dataset_v1_1.json`: 61 sessions, 35,271 frames; P01 15, P02 24, P03 22;
one camera layout throughout). v1 stays frozen as it was. `train_kaggle_v1.ipynb` now reads v1.1 by default; the
baseline and the improved model (WRIST_RELATIVE + AUGMENT) are to be compared on v1.1.

## Training on dataset v1.1: baseline vs improved model (2026-12-02, Ada)

Leave one person out on dataset v1.1 (61 sessions; 35,008 frames after dropping those within 1 fitted step of a
palm/back flip), IMG 256, **30 epochs**, one RTX 2080 Ti on Ada (jobs 111524 + 111566, resumed after a GPU failure;
`training_results/v1_1/results.json`, logs `logs/ada_train_111524.log`, `logs/ada_train_111566.log`).
Median per test session, mm:

| test person | baseline (absolute) | improved (wrist-relative + augment) | Ultraleap | mean-hand floor |
|---|---|---|---|---|
| P01 | 39.1 (wrist-rel 38.3) | **32.3** (wrist-rel **23.5**) | 17.0 (offset-removed 8.4) | 52.2 |
| P02 | 34.3 (42.7) | **29.8** (**28.2**) | 16.9 (7.1) | 67.2 |
| P03 | 36.3 (41.4) | **35.9** (**36.6**) | 18.2 (7.7) | 73.4 |
| mean | 36.6 (40.8) | **32.7** (**29.4**) | 17.4 | |

- The improved model is better for every test person: **-3.9 mm absolute (-11 %) and -11.4 mm wrist-relative (-28 %)**
  on average. The gain is mostly in the hand's pose (wrist-relative), as the root-relative literature predicts
  (RELATED_WORK.md section 3); P03 gains least.
- Neither model beats Ultraleap on an unseen person (about 1.9x its error). Ultraleap's offset-removed error (7-8 mm)
  against the model's wrist-relative 24-37 mm shows the gap is in the finger pose, not only the hand's position.
- Held-out frames of the training people reach ~12 mm, an unseen person 30-36 mm: generalising across people, with
  only two people to train on per fold, remains the limit. More people is the most direct fix.
- Not directly comparable with the v1 baseline (40.8 mm mean): v1 used 15 epochs and included the 7 sessions in the
  other camera layout.
- Ada notes: PyTorch saw no usable GPU on gnode011 and gnode066 (and lost it mid-run on gnode069); the job script
  excludes them and checks the GPU before downloading. RESUME = True finishes a stopped run.

## Ultraleap + learned correction beats Ultraleap on unseen people (2026-12-02)

`tools/leap_correct.py` (log `logs/leap_correct_20261202.log`, `training_results/leap_correct/results.json`): no images.
Input is only what Ultraleap gives at run time: its 21 joints (cam_A's tracking, else cam_B's moved over with
rig.json, as `tools/evaluate.py` does), expressed in the hand's own frame, plus side, confidence and palm width. Output
is a per-joint correction in that frame. Leave one person out on dataset v1.1, same frames as the image model (flip
rule MAX_FLIP 1), where Ultraleap tracks the hand (93.1 %); the MLP's checkpoint is chosen on the training people's
last 20 % in time. CPU, 90 s in all.

Median per test session, mm (ultraleap metric = per-frame median over joints, per-session median, as in the
manifest; model metric = per-frame mean over joints, per-session mean, as the image model is scored):

| test person | Ultraleap | + mean offset | + linear | **+ MLP** | Ultraleap (model metric) | **+ MLP (model metric)** |
|---|---|---|---|---|---|---|
| P01 | 16.6 | 13.6 | 11.5 | **11.3** | 18.3 | **13.1** |
| P02 | 16.7 | 13.3 | 10.5 | **9.7** | 18.5 | **12.1** |
| P03 | 18.2 | 14.3 | 11.9 | **11.2** | 19.9 | **12.4** |
| mean | 17.2 | 13.8 | 11.3 | **10.7** | 18.9 | **12.5** |

- **Beats Ultraleap for every unseen person: -6.5 mm (-38 %) on the manifest's metric, -6.4 mm (-34 %) on the
  model's.** The raw Ultraleap column reproduces the manifest (17.0 / 16.9 / 18.2; small differences: every frame here,
  every 2nd in evaluate.py). Wrist-relative: 16.3 -> 11.5 mm.
- A constant offset alone gives ~3.4 mm (largely the joint-definition difference: Ultraleap's joints sit inside the
  bones, MANO's are regressed); a pose-dependent correction gives the rest.
- Metric note: the image model's 32.7 mm (previous section) is on the model metric, where raw Ultraleap scores 18.9 mm,
  not 17.4.
- Caveats: (1) output only where Ultraleap tracks the hand (93 %); (2) the labels are not fully independent of
  Ultraleap: each MANO fit starts from its joints and keeps a weak pull to them (w_joint 0.02, fit_mano.py), which
  favours any Ultraleap-based method. The check below does not depend on it.

**Independent check against the hand-clicked joints** (same script; 74 moments clicked in both cameras and
triangulated, P01 21 / P02 34 / P03 19, 1,212 joints; each frame corrected by the fold that never trained on its
person). 3D error to the clicks, median over clicked joints, mm (mean per moment in brackets):

| | P01 | P02 | P03 | all |
|---|---|---|---|---|
| MANO label (reference) | 10.8 (12.7) | 9.3 (13.1) | 12.1 (13.8) | 10.6 (13.1) |
| Ultraleap | 19.2 (21.0) | 19.1 (22.2) | 19.2 (21.0) | 19.1 (21.6) |
| + mean offset | 14.8 (17.7) | 15.7 (19.4) | 14.8 (16.4) | 15.2 (18.1) |
| + linear | 12.6 (14.9) | 14.0 (17.4) | 13.4 (14.2) | 13.4 (15.9) |
| **+ MLP** | **12.9 (15.1)** | **13.2 (16.7)** | **12.7 (14.9)** | **13.0 (15.8)** |

- The win holds against clicks that never saw Ultraleap: **19.1 -> 13.0 mm (-32 %), every person**, within ~2.4 mm of
  the labels the correction was trained on.
- By joint type the gain is in the fingers: tips 31.3 -> 17.2 mm, end joints 20.3 -> 12.2, knuckles 17.6 -> 12.1. The
  wrist stays ~20 mm for every method, labels included: the clicked wrist is a different landmark (where the hand meets
  the arm in the image) from MANO's and Ultraleap's.
- Not fully separate: hand shapes (betas) were fitted from triangulated clicks, so the labels' 10.6 mm may be a little
  optimistic; the comparison between Ultraleap and its correction is unaffected.

**Where the correction helps** (`leap_correct.py`, same run; every frame corrected by the fold that never trained on
its person; per-frame mean joint error, median over frames, mm):

| group | frames | Ultraleap | + MLP | frames better |
|---|---|---|---|---|
| open / spread still | 1,602 | 20.0 / 20.1 | **10.0 / 10.7** | 100 % |
| pinch still | 1,397 | 18.3 | **11.0** | 99 % |
| free fast | 6,543 | 17.1 | **11.0** | 98 % |
| free slow | 4,264 | 17.3 | **11.3** | 95 % |
| open close slow | 4,239 | 18.6 | **12.1** | 95 % |
| finger counting | 4,457 | 18.4 | **12.7** | 97 % |
| pinches each finger | 4,482 | 18.8 | **12.8** | 96 % |
| point still | 1,292 | 18.9 | **15.5** | 97 % |
| fist still | 1,353 | 21.7 | **16.0** | 98 % |
| grasping object | 262 | 23.6 | **17.7** | 88 % |
| wrist rotation | 1,272 | 21.0 | **18.0** | 82 % |
| edge of view | 1,427 | **18.4** | 19.4 | 64 % |
| tracked by cam_A itself / by cam_B, moved over | 26,115 / 6,475 | 18.2 / 19.2 | **11.5 / 16.1** | 97 / 86 % |
| left / right hand | 15,027 / 17,563 | 19.1 / 17.9 | **11.8 / 12.9** | 97 / 94 % |

- Largest gains on open hands and ordinary motion, including fast motion (17.1 -> 11.0 mm).
- Smallest where the hand is self-occluded or turned: fist, grasping, wrist rotation, pointing; and on frames that
  only cam_B tracked (the hand seen from the other side). The correction only sees Ultraleap's joints, so it cannot
  fix a pose Ultraleap got wrong; this is where the images should help (Ada job 112145).
- **Edge of view is the one pose where it is worse** (19.4 vs 18.4 mm; 64 % of frames better): those frames are
  rare in training and the hand is partly outside the image, so Ultraleap's errors there are not the usual bias.
  A deployed correction should fall back to raw Ultraleap near the edge of the view.

## Dataset v2 frozen: v1.1 + P01's missing poses (2026-12-02)

`dataset_v2.json`: **71 sessions, 39,695 labelled frames** = dataset v1.1 + P01's 10 sessions of 2026-12-01 (open and
spread still, wrist rotation, grasping an object, edge of view; both hands; 4,424 frames). Same camera layout (cam_B
at (217, -38, 167) mm), fitted with P01's existing shapes, flip_dist present, surface 2.0-3.3 mm. The 10 zips on the
Drive match `drive_upload/` (rclone check, `logs/rclone_check_v2_p01_zips.log`). Per person: P01 25 sessions / 13,375
frames, P02 24 / 13,468, P03 22 / 12,852. v1.1 stays frozen for the results above.

Ultraleap + correction on v2 (`tools/leap_correct.py --manifest dataset_v2.json`, `logs/leap_correct_v2_20261202.log`,
`training_results/leap_correct_v2/results.json`), median mm per test session:

| test person | Ultraleap | + MLP (v1.1) | **+ MLP (v2)** | vs clicked joints: v1.1 -> v2 |
|---|---|---|---|---|
| P01 | 16.5 | 11.3 | **11.3** | 12.9 -> 12.9 |
| P02 | 16.7 | 9.7 | **9.2** | 13.2 -> 13.1 |
| P03 | 18.2 | 11.2 | **10.8** | 12.7 -> **10.7** |
| mean | 17.1 | 10.7 | **10.4** | 13.0 -> **12.3** |

- More P01 data helps the people tested against it (P02 -0.5, P03 -0.4 mm; P03 vs the clicks -2.0 mm).
- P01's own row now includes the 10 harder sessions in its test set, so v1.1 and v2 P01 numbers are not the same test.
- **Edge of view flips from worse to better** than Ultraleap (19.4 -> 16.3 mm vs 17.2): the training people now
  include edge-of-view takes. Grasping is still the weakest (17.9 vs 20.6 mm, only 52 % of frames better).

## Ultraleap + IR images: the images add nothing (2026-12-02, Ada job 112145)

`tools/leap_images.py` inside `train_kaggle_v1.ipynb`'s data and augmentation (dataset v1.1, IMG 256, 30 epochs,
leave one person out; the three folds in parallel on gnode020's 3 GTX 1080 Ti via `tools/ada_folds.sbatch`, zips
copied from the PC into the node's /scratch; 55 min in all). Both models predict a per-joint correction to Ultraleap in
the hand's frame, starting from zero, on the same 93 % of frames Ultraleap tracks. Logs `logs/ada_folds_112145*.log`,
results `training_results/leap_images_v1_1/<person>/leap_images_results.json`. Median mm per test session:

| test person | Ultraleap | + correction from its joints | + correction from its joints and the 4 IR images |
|---|---|---|---|
| P01 | 16.6 | 12.0 | 11.6 |
| P02 | 16.7 | 10.8 | 11.2 |
| P03 | 18.2 | 11.7 | 11.2 |
| mean | 17.2 | 11.5 | 11.3 |
| mean, model metric (mean/mean) | 18.9 | **13.2** | 13.4 |
| mean, wrist-relative | 16.3 | **12.0** | 12.2 |

- **No consistent gain from the images**: -0.2 mm on one metric, +0.1 to +0.5 mm on the others, and the sign flips
  between people. Within noise; the simpler joints-only correction is the one to use.
- Consistent with the image-only model: with three people, image features fit the training people (held-out frames of
  training people ~8-9 mm) without carrying over to a new person. More people is still the lever for the images.
- This run's joints-only control (11.5 mm) is 0.8 mm behind `tools/leap_correct.py` (10.7 mm): the notebook's
  settings (batch 64, 30 epochs, its frame list) vs leap_correct's (batch 256, 60 epochs). leap_correct.py stays the
  reference result.

## The Ultraleap correction as a tool: models/leap_correct_v2.pt + tools/apply_correction.py (2026-12-02)

- `tools/leap_features.py` holds the correction's pieces (Ultraleap joints into cam_A's frame, hand frame, features,
  network), shared by `leap_correct.py` (evaluation) and `apply_correction.py` (use). Refactor checked: the dataset v2
  evaluation gives byte-identical results.
- `python tools/leap_correct.py --manifest dataset_v2.json --save-model models/leap_correct_v2.pt` trains the final
  model on all three people (28,816 frames; checkpoint chosen on 7,120 held-out-in-time frames, 9.6 mm; 0.4 MB).
- `python tools/apply_correction.py sessions/<session>` corrects every frame Ultraleap tracks (not only the labelled
  ones) and writes `corrected_joints.csv` (corrected + raw, 21 joints, MANO order), in cam_A's frame or with
  `--leap-space` in cam_A's Ultraleap tracking space (round trip to tracking.csv exact to 0.005 mm).
- End-to-end test on an unseen person (model trained with `--exclude-person P03`, applied to P03 sessions; per-frame
  mean joint error, median): spread still 18.1 -> 11.3 mm, free fast 18.3 -> 12.2, free fast (left) 17.4 -> 10.9,
  213020 20.4 -> 7.7; 97-100 % of frames better. Matches the leave-one-person-out evaluation.

## Making the correction better: 15 variants tried on dataset v2 (2026-12-02)

All leave one person out on dataset v2 with `tools/leap_correct.py` (flags below), scored as before; full table in
`logs/leap_correct_tuning_20261202.log`, result files in `training_results/leap_correct_v2/tuning/`. Mean over the
three test people, mm (lower is better):

| variant | flags | median metric | mean metric | wrist-rel | vs clicks | wrist rot. | edge |
|---|---|---|---|---|---|---|---|
| Ultraleap | | 17.14 | 18.86 | 16.92 | 19.13 | 21.6 | 17.2 |
| single MLP (before) | defaults | 10.45 | 12.77 | 11.38 | 12.35 | 19.2 | 16.3 |
| + cam_B's view as a 2nd input | `--second-view` | 10.84 | 13.12 | 11.80 | 12.48 | 19.0 | 17.0 |
| + past frames | `--window=-8,-4,-2` | 10.51 | 12.88 | 11.50 | 12.65 | 19.1 | 16.5 |
| + past and future frames | `--window=-4,-2,2,4` | 10.58 | 12.75 | 11.79 | 12.64 | 18.9 | 15.6 |
| hand-size normalised | `--scale-norm` | 10.87 | 13.03 | 11.61 | 12.77 | 18.9 | 16.2 |
| no position / orientation | `--pose-only` | 11.14 | 13.30 | 12.00 | 13.16 | 18.9 | 16.0 |
| train on labels far from flips | `--train-max-flip 20` | 10.68 | 12.78 | 11.66 | 12.44 | 18.9 | 16.4 |
| robust (Huber) loss | `--huber 10` | 10.76 | 12.96 | 11.47 | 12.61 | 19.6 | 16.0 |
| smoothed over time | `--smooth 1.5` | 10.34 | 12.69 | 11.29 | 12.46 | 19.2 | 16.4 |
| more regularisation | `--dropout 0.3 --wd 1e-2` | 10.31 | 12.51 | 11.47 | 12.53 | 18.2 | 15.2 |
| ensemble of 5 | `--ensemble 5` | 10.23 | 12.35 | 11.15 | 12.26 | 18.9 | 15.9 |
| ensemble of 10 | `--ensemble 10` | 10.31 | 12.40 | 11.26 | 12.24 | 18.8 | 15.8 |
| **ensemble of 5 + regularisation** | `--ensemble 5 --dropout 0.3 --wd 1e-2` | **10.20** | **12.35** | 11.25 | **12.24** | **18.1** | **15.2** |

- **Chosen: ensemble of 5 + more regularisation**, now `models/leap_correct_v2.pt` (2 MB; `--save-model` with those
  flags). Gain over the single MLP: -0.25 mm (median metric), -0.42 (mean metric), -0.11 vs the clicks; best on the hard
  poses (wrist rotation 19.2 -> 18.1, edge of view 16.3 -> 15.2). End to end on unseen P03 (`--exclude-person P03`,
  `apply_correction.py`): 11.3 / 11.8 / 11.3 / 7.6 mm on the four sessions tried (single MLP 11.3 / 12.2 / 10.9 / 7.7).
- **More inputs hurt** (cam_B's view, time windows, both slightly worse overall though a little better on fists and
  pointing): with two training people per fold, extra inputs give more ways to fit those two people.
- **Removing position / orientation or normalising hand size hurts**: Ultraleap's error depends on where the hand is
  relative to the camera, so those inputs carry real information.
- Cleaner training labels, a robust loss and smoothing are within run-to-run noise (~0.2 mm).
- **A floor at ~9-10 mm**: on held-out frames of the people it trained on the model reaches ~9.5 mm, only ~1 mm better
  than on a new person. What remains is mostly label noise and what Ultraleap's joints cannot show, not over-fitting
  to people. Past this, the levers are better labels and more people, not a bigger model.

## Live demo: tools/live_correct.py (2026-12-02)

- **Live** (cam_A plugged in, Ultraleap Control Panel closed): `python tools/live_correct.py`. Each tracking event of
  cam_A -> its joints in cam_A's rectified-left frame (the stereo baseline from LeapC's calibration, as capture records
  it) -> `models/leap_correct_v2.pt` -> drawn next to the IR image: Ultraleap red, corrected green, seen from the camera
  (zoomed on the hand) and from the side, with the average shift. Not yet run with a camera (none connected when
  written); the joint pipeline was checked offline: a recorded tracking row taken through the live code gives the same
  joints as the replay path (0.0 mm difference).
- **Replay**: `python tools/live_correct.py --replay sessions/<session> [--save video.mp4]`, with the MANO labels in blue
  and the running error of both. For P01/P02/P03 recordings it uses `models/leap_correct_v2_without_<person>.pt`
  (ensemble trained without that person), so what it shows is a fair test.
- Demo videos (Drive `demo/`, git-ignored locally in `docs/demo/`): P02 right pinches 18.1 -> 10.8 mm, P03 left free
  fast 17.5 -> 11.9 mm, P01 left wrist rotation 24.1 -> 22.2 mm (mean joint error per labelled frame).

## First live test, and what it showed (2026-12-02; live logs git-ignored, on the Drive under demo/live_logs/)

The live demo ran on the camera (cam_A, 77 Hz). P01 (the user) tested pinch, grasping and the right hand; logged with
`--log` (`logs/live_P01_left_20261202.csv`):
- **Grasping: Ultraleap loses the hand.** The log has 8 s and 6 s with no hand while holding the object (as in the
  recordings: cam_A tracked 117 of 508 left-grasp frames). The correction cannot fix a hand that is not tracked.
- **Pinch: corrected as trained, but it does not look like a pinch.** Where Ultraleap's thumb and index tips nearly
  touch (10-14 mm) the correction moves them to 24-27 mm apart: exactly what the labels give in a real pinch (24-34 mm),
  because MANO's tip point is the nail end and a pinch touches at the pads. Offline, pinch error 18.3 -> 11.0 mm.
  The window now shows the gap with that reference.
- **Right hand: no frames from cam_A at all.** The protocol had right hands face cam_B, and in training cam_A tracked a
  right hand in an open, spread or point still or a wrist rotation zero times. Live mode now uses both cameras exactly
  as the recordings did (cam_A, else cam_B through `rig.json`); the cam_B path gives the same joints as the training
  code (0.0 mm, checked offline).
- **Mirror augmentation tried for the right-hand gap** (`leap_correct.py --mirror-aug`: every frame also mirrored
  through the device's centre plane, as the other hand; `training_results/leap_correct_v2/tuning/mir.json`,
  `leftmir.json`). Trained on left hands only, mirroring takes real right hands from 17.1 to 14.7 mm (real right data:
  11.2), so it partly transfers; with all the real data it slightly hurts (10.45 -> 10.80 mm, clicks 12.35 -> 12.81).
  Not adopted; the two-camera live mode covers the gap with real data.
- **Third live test, with the fallback** (`logs/live_P01_right3_20261202.csv`, right hand, 90 s): corrected in **95 %** of
  the hand frames (was 74 %), a corrected hand on screen **98 %** of the time (was 82 %); latency low (user). The
  remaining delay is Ultraleap locking on to a new hand.

## Point-cloud model: tried, not adopted (2026-12-02)

Question: the labels come from the fused point cloud (MANO 10.6 mm from the hand clicks); does giving the cloud to the
model beat correcting Ultraleap's joints alone? `tools/cloud_prep.py` cut each tracked frame's fused cloud (both
cameras) to 1,024 points within 140 mm of Ultraleap's hand (all 36,175 tracked frames; `training_results/cloud/
cloud_v2.npz`, git-ignored). `tools/cloud_correct.py`: a PointNet (per-point MLP, max + mean pooling) on the points in
Ultraleap's hand frame + Ultraleap's features -> the same per-joint correction, same leave-one-person-out split; scored
by `tools/leap_correct.py --external` exactly like the joints-only model. Run on this PC's CPU (Ada unreachable):
256 points per step, 25 epochs, one network (`logs/cloud_local_P0x.log`, `training_results/cloud/local_p256_e25/`).

| model | median metric | mean metric | wrist-rel | vs clicks | fist | grasping | wrist rot. |
|---|---|---|---|---|---|---|---|
| joints only, ensemble of 5 (shipped) | **10.20** | **12.35** | **11.25** | **12.24** | 16.3 | 17.6 | **18.1** |
| joints only, one network | 10.45 | 12.77 | 11.38 | 12.35 | 16.5 | 17.9 | 19.2 |
| cloud + joints, one network | 10.60 | 12.92 | 12.04 | 12.52 | **15.7** | **17.1** | 19.5 |

- **Not adopted.** Slightly worse overall and against the clicks, clearly worse on the finger pose (wrist-relative).
- **It over-fits the training people**: on their held-out frames it beat the joints-only model (8.6 vs 9.0 mm), on a
  new person it does not. Same as the IR images: with three people, rich inputs are memorised.
- It helps exactly where Ultraleap fails (fist -0.6, grasping -0.5 mm): with more people the cloud is the input to try
  again. Using it live would also need stereo depth and fusion every frame.

## Is the cloud's fist / grasp gain repeatable across people? (2026-12-02)

`tools/compare_models.py` compares models frame by frame on exactly the same frames (35,936; per-frame predictions from
`tools/leap_correct.py --save-pred`, `training_results/compare/`, log `logs/compare_models_20261202.log`). Cloud model
minus the single joints-only network (the like-for-like control: both one network; the shipped model is an ensemble of
5), per-frame mean joint error, median, mm (negative = cloud better):

| pose | P01 | P02 | P03 | frames cloud better | ensemble of 5 |
|---|---|---|---|---|---|
| fist still (5 sessions) | -1.1 | -0.6 | -2.3 | 81 % | cloud also beats it for all three |
| grasping object (4 sessions) | -1.3 | -0.9 | -0.4 | 68 % | cloud also beats it for all three |
| wrist rotation | +0.5 | 0.0 | -0.4 | 47 % | |
| point still | +1.3 | -1.8 | -2.1 | 58 % | |
| pinch still / pinches each finger | ~0 | ~0 | ~0 | 61 % / 53 % | |
| all frames | -0.15 | +0.01 | -0.15 | 53 % | ensemble best: 12.0 vs 12.2 / 12.2 |

- **Fist: repeatable**, same sign for all three people, 70-98 % of frames. **Grasp: same sign for all three but thin**
  (P02 51 frames, P03 one session): a hint, not yet a result.
- **Not a thumb-index effect**: in grasps the cloud improves the thumb tip (34 -> 31 mm vs the single network) but
  worsens the index tip (19 -> 22); the gain is spread over the curled fingers.
- Per frame, cloud and single network tie overall (12.2 vs 12.2); the 10.60 vs 10.45 headline gap is mostly how
  sessions are aggregated (median per session of per-frame medians). The 5-network ensemble stays best.
- The cloud run used 1,024 stored points per frame but 256 sampled per training step, 25 epochs, CPU.

## Point cloud on Ada: controlled runs, and the blend that beats the shipped model (2026-12-02)

Ada job 112525 (gnode055, 3 × RTX 2080 Ti, 15 min; `tools/ada_cloud.sbatch`, logs `logs/ada_cloud_112525*.log`): the
controlled runs of PLAN.md on dataset v2, one GPU per held-out person, full settings (512 points per step, 40 epochs).
Scored like the shipped model (`leap_correct.py --external`; `training_results/cloud/ada_<variant>/scored.json`):

| model | median metric | mean metric | wrist-rel | vs clicks | fist | grasp | wrist rot. | point | edge |
|---|---|---|---|---|---|---|---|---|---|
| joints only, ensemble of 5 (shipped until now) | 10.20 | 12.35 | 11.25 | 12.24 | 16.3 | 17.6 | 18.1 | 15.5 | 15.2 |
| cloud, one network | 10.50 | 12.85 | 11.74 | 12.85 | 16.1 | 18.1 | 20.1 | 14.1 | 15.4 |
| cloud, smaller network (`--small`) | 10.81 | 13.15 | 12.20 | 12.48 | 16.4 | 17.7 | 19.7 | 16.6 | 15.1 |
| cloud, stronger augmentation (`--aug-strong`) | 10.69 | 13.09 | 12.16 | 12.64 | 16.1 | 18.3 | 20.3 | 15.2 | 15.4 |
| cloud, small + strong augmentation | 11.04 | 13.42 | 12.22 | 12.55 | 16.6 | 18.1 | 20.0 | 15.9 | 15.5 |
| cloud, ensemble of 5 | 10.19 | 12.39 | 11.45 | 12.40 | 15.8 | **16.6** | 19.1 | **14.4** | **14.3** |
| **average of the joints and cloud ensembles** | **9.98** | **12.16** | **11.18** | **12.14** | **15.6** | 16.8 | 18.2 | 14.7 | 14.5 |

- **Less capacity and stronger augmentation do not help** (both worse): the cloud model's limit is the number of
  people, not its size or robustness.
- **The two ensembles make different errors** (cloud: grasp, point, edge, fist; joints: wrist rotation, finger pose),
  so their **average beats both on every headline measure, for every person** (P01 10.9 -> 10.7, P02 9.2 -> 8.9, P03
  10.5 -> 10.3), including the hand clicks (12.24 -> 12.14). Frame by frame (`tools/compare_models.py`,
  `logs/compare_blend_20261202.log`): better in 70 % of frames, in 53 of the 69 test sessions (median session -0.27 mm,
  worst +0.70); fist -0.9 (90 % of frames), grasp -0.8 (83 %), point -0.6, edge -0.4; wrist rotation and pinch tie.
- **Adopted, as the two-stage system of PLAN.md**: for recordings, the joints correction averaged with the cloud
  correction wherever the recording has a fused cloud (`tools/apply_correction.py`, default; models
  `models/leap_correct_v2.pt` + `models/cloud_correct_v2.pt`, the latter trained on all three people on Ada, job
  112559). Live stays joints-only (the cloud needs stereo depth and fusion every frame).

## Combining the models better? And where the remaining error is (2026-12-02)

**Blend search** (`tools/blend_search.py`, `logs/blend_search_20261202.log`, `training_results/blend/`): every weight
used for a test person is chosen on the other two people's held-out predictions only. Candidates: one cloud weight,
one per joint, one per hand-curl tercile (curl from Ultraleap's own joints, known live), joints + cloud + linear
model, and the best of these smoothed over time. All within 0.05 mm of the plain average on the mean error; scored
fully (`--external`):

| combination | median metric | vs clicks |
|---|---|---|
| **50/50 average (kept)** | 9.98 | **12.14** |
| joints + cloud + linear (weights ~0.2 / 0.5-0.7 / 0.2) | 9.96 | 12.18 |
| cloud weight by hand curl (0.35-0.55 open ... 0.70-0.90 curled) | 10.02 | 12.31 |

The plain average stays: the three-model mix ties (better on the labels by 0.02, worse on the clicks by 0.04) with an
extra model and tuned weights. The chosen weights agree with the earlier finding (the cloud matters more for curled
hands) but the gain is hundredths of a millimetre.

**Error analysis of the final blend** (`tools/error_analysis.py`, `logs/error_analysis_blend_20261202.log`; every
frame from a model that never saw its person; per-frame mean joint error, median):
- **Bias vs scatter.** Ultraleap's error is about half a steady per-joint bias (8.7-10.3 of 18.6-19.6 mm, per
  person, in the hand frame); the model leaves 2.3-3.6 mm of bias in 12.4-13.4 mm. Most of what is left is scatter,
  and the leftover bias differs per person (hand shape): only seeing more people, or a short per-user calibration, can
  remove it.
- **Fingertips are 35 % of the remaining error** (thumb tip 29.7 -> 17.8 mm, index tip 25.3 -> 16.4); wrist 5.6 mm.
- **Ultraleap's confidence predicts the model's error**: lowest quarter (< 0.34) 14.4 mm, highest (>= 0.55) 10.3 mm.
  A free reliability signal live.
- **Distance from cam_A**: best at 250-300 mm (11.0), worse closer than 200 mm (13.6) and beyond 300 mm (12.5); 63 % of
  the frames are at 200-250 mm. The protocol should cover near and far.
- **Frames tracked only by cam_B** (right hands, moved over through the rig) are the weakest: 15.6 mm, gain 3.6
  (cam_A left 10.9, cam_A right 10.8).

## Per-person shape features and an anatomical bone-length loss (2026-12-02)

From the literature review: (1) condition on the person's hand shape (identity-aware hand models; MEgATrack's per-user
scale), here the median of Ultraleap's own 20 bone lengths over the recording, `leap_correct.py --shape-feats`;
(2) an anatomical prior (Spurr et al., ECCV 2020), here a bone-length loss on the corrected hand, `--bone-w`.
Dataset v2, leave one person out; results in `training_results/leap_correct_v2/shape_bone/`:

| model | P01 | P02 | P03 | median metric | mean metric | wrist-rel | vs clicks |
|---|---|---|---|---|---|---|---|
| one network (reference) | 11.3 | 9.2 | 10.8 | 10.45 | 12.77 | 11.38 | 12.35 |
| + shape features | 11.4 | 9.7 | 11.1 | 10.74 | 12.86 | 11.75 | 12.97 |
| + bone loss 0.3 | 11.7 | 9.6 | 10.7 | 10.63 | 12.93 | 11.53 | 12.41 |
| + bone loss 1 | 11.2 | 9.4 | 10.4 | 10.35 | 12.62 | 11.54 | 12.37 |
| + both | 11.4 | 9.3 | 11.6 | 10.78 | 12.97 | 11.89 | 12.56 |
| ensemble of 5 (live model until now) | 10.9 | 9.2 | 10.5 | 10.20 | 12.35 | 11.25 | 12.24 |
| **ensemble of 5 + bone loss 1** | 10.9 | **8.7** | **10.4** | **10.00** | 12.39 | **11.07** | **12.03** |
| blend (joints ensemble + cloud ensemble) | 10.7 | 8.9 | 10.3 | 9.98 | 12.16 | 11.18 | 12.14 |
| **blend with the bone-loss ensemble** | **10.5** | **8.8** | 10.3 | **9.87** | 12.15 | 11.18 | 12.15 |

- **Shape features over-fit**: with two training people per fold the model sees two hand shapes, so the bone lengths
  only identify the person. Per-person conditioning needs many people.
- **The bone-length loss helps at ensemble scale** (single networks are too noisy to tell): live model 10.20 -> 10.00,
  finger pose 11.25 -> 11.07, **hand clicks 12.24 -> 12.03**; blend 9.98 -> 9.87. Frame by frame the gain is small:
  -0.05 mm per frame, 54 % of frames, 38 of 69 sessions (`logs/compare_bone_live_20261202.log`); mostly P02 (-0.13),
  P03 about even. **Adopted**: the live and blend models are retrained with `--bone-w 1` (no cost at run time).
- On the clicks the bone-loss live model (12.03) now edges the blend (12.15) while the blend wins on the labels (9.87
  vs 10.00); the click set is small (74 moments), so both are within its noise. The blend stays the recordings model.

## Uncertainty-weighted blending: tried, the plain average stays (2026-12-03)

Item 3 of the literature review: weight the joints and cloud corrections per frame and per joint by how reliable each
is, instead of 50/50. Both models with the bone-length loss; mean per-frame joint error (mm), each person scored with
nothing chosen on them (`logs/gate_blend_20261203.log`, `logs/disagree_blend_*_20261203.log`):

| combination | P01 | P02 | P03 |
|---|---|---|---|
| **plain average (kept)** | **13.37** | 12.36 | **13.15** |
| learned gate (mixture of experts; Ultraleap features + model disagreement; `tools/gate_blend.py`) | 13.50 | 12.52 | 13.45 |
| joints-ensemble disagreement, constant chosen on the other two (`tools/disagree_blend.py`) | 13.42 | 12.50 | 13.19 |
| inverse variance from both ensembles' disagreement (deep ensembles, Lakshminarayanan et al. 2017; Ada job 112708) | 13.49 | **12.34** | 13.40 |

- The **gate** switches hard between the models (weights 0.01-1.00) on patterns from two people and loses the error
  cancellation of averaging.
- **Ensemble disagreement does not track the error here**: the joints ensemble's five networks agree within 1.6 mm per
  joint (the cloud's within 3.3 mm) while the error is ~13 mm. Most of the error is shared by all the networks (label
  noise, what Ultraleap cannot see), so inverse variance gives the cloud only 21 % weight although it is not less
  accurate. With three people the plain average remains the best combination.

## Hand-size augmentation ("virtual people"): worse (2026-12-03)

`leap_correct.py --size-aug S`: training copies of each recording with the hand (Ultraleap's joints and the label)
scaled about Ultraleap's wrist by one factor per recording in [1-S, 1+S], as other people's hand sizes. Ada job 112786
(`tools/ada_leap.sbatch`, CPU; `training_results/leap_ada/`), one network each:

| variant | P01 | P02 | P03 | median metric | mean metric | wrist-rel |
|---|---|---|---|---|---|---|
| reference (no augmentation) | 11.7 | 9.6 | 10.8 | **10.68** | **12.71** | **11.59** |
| +-10 % | 11.5 | 9.9 | 11.3 | 10.90 | 13.19 | 12.37 |
| +-15 % | 11.9 | 10.1 | 11.1 | 11.05 | 13.13 | 12.51 |
| +-10 %, two copies | 11.5 | 10.1 | 11.4 | 11.00 | 13.24 | 12.19 |

- Worse on every measure: Ultraleap's error does not scale with the hand, so a scaled hand is not a believable person.
  Not adopted.
- The same reference gives 10.68 on Ada and 10.45 on the PC (PyTorch versions and threads): single networks differ by
  ~0.2 mm between runs, which is why every adopted change was confirmed with the 5-network ensemble and frame by frame.
- With three people the joint-level ideas are used up (bone loss and the blend kept; shape features, size augmentation,
  gating and uncertainty weighting not). The next real test is dataset v3 (P04): three training people per fold.
  `tools/ada_cloud.sbatch` now takes any number of people (`PEOPLE`, `DATA`).

## Is a person's shape measurable? Diagnostic from the review in docs/prompt.md (2026-12-03)

The review asked for a check before any shape conditioning: are Ultraleap's bone lengths stable and person-specific?
`tools/shape_diag.py` on the held-out predictions (69 sessions, P01-P03; `logs/shape_diag_20261203.log`):

| | Ultraleap bones | label (MANO fit) bones |
|---|---|---|
| spread of a session's median bone length within one person | 2.67 mm | 1.05 mm |
| spread between the three people's means | 0.56 mm | 0.59 mm |
| ratio between / within | 0.2 | 0.6 |

- **Ultraleap's bone lengths do not identify the person**: the session-to-session spread within one person is 5x the
  difference between people, and they track the MANO lengths across sessions at r = 0.10 only. The total hand size
  agrees with the label's at r = 0.07. It reports a hand size that moves with pose and view, not the anatomy (it is
  also a constant 0.85 of the MANO size for every person). This is why the earlier shape features only over-fitted.
- **The three people have almost the same hand**: label bone totals 888 / 868 / 878 mm (2 % apart), and even the MANO
  lengths differ between people by little more than between one person's sessions. Shape is not yet an axis the data
  can teach; per-person MANO shape (the review's fallback: one beta per person from fused clouds) would give the model
  three nearly equal numbers.
- **Decision**: no shape conditioning now. Revisit when the people differ more (P04 first: check its label bone totals
  against these; ideally a child or very large hand). The review's zero-shot vs personalised evaluation protocol is
  kept for that experiment. The anatomical loss is already in (bone-length, adopted); joint-angle and palm terms are
  the remaining part of Spurr et al. and a possible small experiment.

## Joint-angle and palm-structure losses: no gain (2026-12-03)

Priority 1 of the second review (`docs/prompt1.md`): extend the adopted bone-length loss with the other two soft
priors of Spurr et al. (ECCV 2020): `--angle-w` (degrees the 15 finger-joint bend angles fall outside the range the
training labels span, 0.5-99.5 percentile) and `--palm-w` (the 15 wrist/knuckle distances kept as in the label). Each is
added to the adopted 5-network ensemble with bone loss 1 (dropout 0.3, wd 1e-2), leave one person out, Ada job 112833
(`training_results/leap_ada/e*.json`, `logs/ada_leap_112833_*.log`). Mean of the three people's session medians (mm):

| variant | P01 | P02 | P03 | mean | wrist-rel |
|---|---|---|---|---|---|
| E1 bone loss only (reference) | 10.73 | 8.69 | 10.27 | **9.90** | **11.07** |
| E2 + angle limits, weight 0.1 | 10.79 | 8.69 | 10.30 | 9.93 | 11.09 |
| E2 + angle limits, weight 0.5 | 10.78 | 8.66 | 10.28 | 9.91 | 11.07 |
| E3 + palm structure, weight 1 | 10.94 | 8.74 | 10.39 | 10.02 | 11.17 |
| E3 + palm structure, weight 3 | 11.26 | 8.79 | 10.54 | 10.20 | 11.38 |
| E4 angle 0.1 + palm 1 | 10.90 | 8.75 | 10.39 | 10.01 | 11.21 |

- **Angle limits do nothing**: the corrected hand already stays inside the range the labels span, so the penalty is almost
  never active (9.90 -> 9.91-9.93 is noise).
- **Palm structure hurts, more with more weight**: the labels' palm is not perfectly rigid (MANO fit noise), so matching
  it pulls the correction away from the label elsewhere.
- **Not adopted.** The bone-length loss stays the only anatomical term. The remaining structure error is in the
  fingertips (the label's finger lengths vs the clicked landmarks), which a prior on the same labels cannot fix:
  better labels (more clicked tips and distal joints) are the next lever.

## HaMeR (RGB hand-mesh transformer) on our IR images, off the shelf: not better (2026-12-03)

Feasibility test of step 1 of the HaMeR plan (Pavlakos et al., CVPR 2024, MIT; ViT-H, trained on RGB): 1,696 labelled
frames of dataset v2 (up to 25 per session, from all 69 sessions), the rectified left IR image of the camera the hand
faces, cropped from a box around Ultraleap's joints (no label used), run through the released checkpoint on Ada
(`tools/hamer_crops.py`, `hamer_infer.py`, `ada_hamer.sbatch`, `mano_np1.py`; scored by `tools/hamer_score.py`,
`logs/hamer_score_20261203.log`). Scored the standard way for hand pose: **PA-MPJPE** (each predicted hand rotated,
scaled and moved onto the label first, so it measures the articulation only), median over frames, mm. Our models are
held-out, HaMeR never saw any of our data:

| | Ultraleap | our live model | our blend | HaMeR |
|---|---|---|---|---|
| all | 11.9 | 9.7 | **9.6** | 12.5 |
| P01 / P02 / P03 | 11.8 / 12.0 / 11.8 | 9.5 / 9.6 / 9.9 | 9.5 / 9.6 / 9.7 | 12.4 / 11.7 / 13.3 |
| knuckle / middle / end joint | 10.4 / 9.5 / 10.0 | 6.9 / 8.0 / 8.5 | 6.6 / 8.0 / 8.4 | 9.2 / 9.3 / 10.2 |
| tip | 16.4 | 13.2 | 13.3 | 18.5 |
| fist still / grasping object | 15.6 / 15.6 | 11.6 / 13.8 | 12.2 / 13.3 | 15.4 / 16.7 |

- **HaMeR is about as good as Ultraleap (12.5 vs 11.9) and clearly worse than our corrections (9.6)**, on every person
  and on every joint type; it is better than our blend on 14 % of frames. Even where Ultraleap is weakest (fists,
  grasps) it only matches Ultraleap, and its tips (18.5) are the worst of the four.
- **As a third expert**: aligned onto our blend (rigid and scale, no label used) and averaged with it, weight 0.2 gives
  11.83 -> 11.66 mm (the weight was picked on the same frames, so an upper bound) and 0.5 is worse (12.21). That is
  inside the noise, for a ViT-H that is far too heavy for the live path.
- **Decision: stop here.** Step 2 (a third expert) is not worth building, and step 3 (fine-tuning the head on our labels)
  would train a 600 M-parameter model on three people. An IR-trained or synthetic-pretrained model (item 4) is the
  better use of effort once P04 is in. HaMeR stays on the list of baselines for the paper: the RGB-trained
  state of the art is no better than the sensor's own tracking on this IR data.

## P04 fusion finished; waiting for the shape clicks (2026-12-03)

`process.py --refine` on the 26 kept takes with their per-take rigs (`logs/process_P04_20261203.log`): 13 pass the rig
check (gap <= 3 mm: left 6, right 7; the right hand is the cleaner side, 1.5-2.4 mm on the stills) and are fused,
waiting for the hand-shape clicks; 13 are over 3 mm (left spread, open-close, counting, pinches, wrist rotation, grasp,
free slow, depth sweep; right open still, wrist rotation, grasp, ...) and are not packed. Next: the user clicks the open
and spread stills of each hand (`tools/click_joints.py --person P04 --hand left|right --poses open spread --per 8`),
then `process.py --no-fuse` on the fused sessions fits the shapes and packs them.

P04 shapes fitted and 13 takes packed (2026-12-03, `logs/process_P04_pack*_20261203.log`): left shape from 26 clicked
moments (cloud distance 2.57 mm), right from 16 (2.84 mm). **P04 has the broadest hand so far**: palm width 79.7 mm
(left) / 86.4 mm (right) against P01 68.9 / 70.4, P02 68.8 / 73.7, P03 76.3 / 82.8, so the shape range is now real, and
the shape-conditioning experiment (zero-shot vs personalised, `docs/prompt.md`) can be rerun once dataset v3 exists.
Packed: left 6 (open, fist, pinch, point stills, free fast, edge of view), right 7 (fist, pinch, spread, counting,
pinches, free slow, free fast); the 13 takes with a rig gap over 3 mm stay out for now. The 13 fit inputs are staged
in `kaggle_upload_p04/` (git-ignored) for the Kaggle MANO fit.

## Per-person offset calibration: a constant offset does not help (2026-12-04)

The blend leaves a steady per-joint offset per person and hand (2.3-5.4 mm in the hand frame, tips 3.0-8.2 mm). Could a
short calibration remove it? `tools/personal_calib.py` on the held-out predictions: take the mean leftover offset (label
minus prediction, in the hand's own frame) from one calibration take, subtract it from the same person's and hand's
other sessions, score only those other sessions (`logs/personal_calib_v2_20261204.log`). Labels for the calibration come
from our own stereo pipeline, so a new user would need a fused take, not clicks.

- Open still only, no shrinkage: P01/P02/P03 10.55/8.89/10.84 -> 13.49/11.82/13.39, clearly **worse**; with shrinkage
  (k = 300) back to about equal. Open + spread stills: worse or equal at every shrinkage. A moving take (open-close
  slow) with k = 300: -0.5 mm for P03 only, +0.5 for P01, 0 for P02: noise.
- Why: the leftover offset is not constant, it depends on the pose (the same reason the correction is a pose-dependent
  network and not one offset per joint). An offset measured at an open hand is wrong for a fist.
- **Decision: no per-person offset calibration.** A calibration that carries over would have to be pose-dependent, i.e.
  a per-person adapter on the network itself (few-shot adaptation) which needs far more calibration frames than a still.
  Shape conditioning with P04 (broadest hand) is the remaining personalisation test, after dataset v3 models exist.

## Literature and code surveyed for the next gains (2026-12-04)

Matched to the measured error sources (fingertips 35 % of the rest, label noise 10.6 mm from clicks and 108 palm/back
flips, curled hands, cam_B-only frames). Search results only, none of these is run yet:

| source of error | idea | references |
|---|---|---|
| labels from the cloud alone (flips, hidden fingers) | add the learned correction's joints as a pose prior in the MANO fit, refit, retrain; check against the clicks to catch circularity | multiview bootstrapping (Simon et al. 2017, arXiv 1704.07809); HaMuCo (Zheng et al., ICCV 2023) learns from noisy multi-view pseudo labels with MANO as decoder; Ren et al. (CVPR 2022) learned cross-view fusion instead of a median; UST-Hand (arXiv 2605.17742) |
| joint offsets can be anatomically invalid | predict MANO pose + a per-person shape instead of 63 free offsets (IK network): bones fixed by the shape, tips follow the pose | IKNet (Zhou et al., CVPR 2020); biomechanical IK net (arXiv 2303.14838); HybrIK (arXiv 2011.14672) |
| point cloud network over-fits 3 people | point-wise regression (offsets/heat-maps per point) instead of one global vector | Hand PointNet (Ge et al., CVPR 2018), point-to-point regression PointNet (Ge et al.), HandFoldingNet (ICCV 2021; github cwc1260/HandFold), HandDAGT (github cwc1260/HandDAGT), IPNet (github PengfeiRen96/IPNet) |
| per-user and per-session drift | test-time adaptation with a self-supervised consistency loss; here the two cameras' own tracking give a free consistency signal | V-HPOT (WACV 2026, egocentric 3D hand pose, test-time optimisation); body-pose online TTA (AAAI 2026) |
| fingertip definition | label/click disagreement on tip and finger length is a convention gap, not a model gap | MANO tip vertices differ between datasets (DexYCB, InterHand2.6M annotate the tip themselves) |

## First four-person run (dataset v3) and a flipped P04 label found (2026-12-04)

Adopted joints ensemble (5 networks, bone loss 1), leave one person out over four people (`logs/leap_correct_v3_ens5_bone1_20261204.log`,
median per person, mm): P01 11.03, P02 8.89, P03 10.05, **P04 13.13** (Ultraleap 16.5 / 16.7 / 18.2 / 17.7). Mean of P01-P03
9.99 vs 9.90 with two training people: a third person did not help the other three (inside the 0.2 mm noise), and P04
is the hardest person. P04's gain is concentrated where it is large (left open/edge/point stills 41-43 %) and near zero
on the right spread still (24.5 -> 24.3) and the pinch stills.
- **Cause of the right spread still: its label is flipped.** `tools/eval_clicks.py` (now skips clicked sessions that have
  no fit) puts P04's right spread still at 61 mm from the hand clicks (P03's right open/spread stills: 4.0 / 12.4 mm; P04's
  left open still 11.8 mm). Overlaying the label on the image shows the thumb tip on the pinky side of the hand: palm and
  back are swapped for the whole take. The fit looked fine (2.6 mm from the cloud, 0 palm/back switches) because a
  flat spread hand is almost mirror-symmetric to the cloud, and Ultraleap, which seeds the fit, agrees with the flipped
  hand. A contact sheet of the other 12 packed P04 takes (mid-take frame each) shows the thumb tip on the thumb in all of them.
- **Fix**: that take is left out of `dataset_v3.json` (now 83 sessions, 46,771 frames; P04 12 sessions: left 6, right 6)
  and listed in its excluded sessions; the four-person run is repeated without it. Its zip stays on the Drive (as v2's
  excluded takes did). A check to add to every new person: overlay the label on a mid-take frame of each session, and
  score the clicked stills against the labels, before training.

Repeated without the flipped take (`logs/leap_correct_v3_ens5_bone1_b_20261204.log`, `training_results/leap_correct_v3/`):
P01 11.03, P02 8.98, P03 10.12, **P04 12.78** (Ultraleap 16.5 / 16.7 / 18.2 / 17.2); mean of P01-P03 10.04 vs 9.90 when trained
on two people. **A third training person does not help the other three** (within noise, slightly worse), and P04, the
broadest hand, is corrected least (25 % vs 33-46 %). Clicks (now 91 moments with P04's 17): model 13.1, labels 11.2,
Ultraleap 20.7 mm. Reading: the correction has stopped gaining from more of the same kind of data; the leftover is
person-specific (P04's hand is outside the training range) and in the label floor, which is why the fingertip refiner
reads the fused cloud directly, and why shape conditioning is retested now that the shape range is real.

## Fingertip refiner on the fused cloud: every person's tips improve (2026-12-04)

The fingertips are 35 % of what the correction leaves, and the whole-hand cloud model sees 1,024 points for the entire
hand. Option A of the review (`docs/prompt1.md`: joint-conditioned local point-cloud features), for the five tips:
`tools/tip_cloud_prep.py` takes the fused-cloud points within 60 mm of each tip the held-out correction model predicts
(5,000-24,000 points there; 512 kept), relative to that tip in the hand frame; `tools/tip_cloud_refiner.py` (a small
PointNet, last layer starting at zero = no change) predicts the 3D offset to the label's tip. Training moves the tip by a
random error (6 mm per axis) on two thirds of the steps, so the net has to find the tip in the cloud rather than learn one
offset. Leave one person out over the four people, 200 frames per session (77,035 tips), Ada job 115337
(`logs/ada_tips_115337.log`, `training_results/tips_ada/`). Mean tip error per held-out person (mm):

| | P01 | P02 | P03 | P04 | mean |
|---|---|---|---|---|---|
| correction model (live, v3) | 19.73 | 19.27 | 18.91 | 21.46 | 19.84 |
| + cloud tip refiner | 17.43 | 16.27 | 16.12 | 19.27 | 17.27 |
| + cloud tip refiner, no camera id | 17.41 | 15.90 | 16.19 | 19.23 | **17.18** |
| median tip error, correction / refined (no camera id) | 16.1 / 12.1 | 16.3 / 11.6 | 15.6 / 12.2 | 17.0 / 14.7 | |

- **Every person and every finger improves** (62-68 % of tips better); the median tip error falls by about a quarter
  (P04, the broadest hand, by 14 %). Full strength beats half strength (17.71), so it is not over-correcting.
- The per-point camera id adds nothing: the variant without it is kept (fewer inputs).
- Still to check before adoption: the whole-hand metric and the hand clicks (does it find the real fingertip or the
  label's tip convention?). For that every frame is refined by the fold that never saw its person (`--apply`) and scored
  with `leap_correct.py --external` (`tools/tip_external.py` builds the files).

### Point-wise voting, whole-hand score and the hand clicks: adopted (2026-12-04)

Point-wise regression (`--vote`, after Ge et al., Point-to-Point, ECCV 2018: every point predicts its own offset to the
tip and a weight; the tip is the weighted average of the votes), Ada job 115363: mean tip error 19.84 -> **16.81 mm**
(pooled 17.18); median per person 11.1 / 10.7 / 11.1 / 13.9 (pooled 12.1 / 11.6 / 12.2 / 14.7). Trained against 10 mm
random errors instead of 6: 16.79, the same (6 mm kept). Every frame refined by the fold that never saw its person (`--apply`,
jobs 115367 pooled / 115368 vote), turned into prediction files (`tools/tip_external.py`) and scored by
`leap_correct.py --external` (`logs/tip_score_{pooled,vote}_20261204.log`, `training_results/tips/`):

| model (four people, held out) | P01 | P02 | P03 | P04 | mean | clicks, all joints | clicks, fingertips |
|---|---|---|---|---|---|---|---|
| Ultraleap | 16.5 | 16.7 | 18.2 | 17.2 | 17.1 | 20.7 | 33.7 |
| joints correction (live model, v3) | 11.03 | 8.98 | 10.12 | 12.78 | 10.73 | 13.1 | 18.2 |
| + cloud tip refiner, pooled | 10.24 | 8.45 | 9.23 | 12.52 | 10.11 | 12.4 | 12.7 |
| **+ cloud tip refiner, point voting** | **10.07** | **8.43** | **9.15** | **12.43** | **10.02** | **12.1** | **11.4** |
| the labels themselves | | | | | | 11.2 | 10.9 |

- **Every person's whole hand improves** (P01 -0.96, P02 -0.55, P03 -0.97, P04 -0.35 mm), and so does the finger pose
  (wrist-relative P01 11.6 -> 11.4, P03 11.1 -> 10.4, P04 14.8 -> 14.1; P02 9.7 -> 9.3).
- **The hand clicks confirm it, strongly: the clicked fingertips go from 18.2 to 11.4 mm**, almost the labels' own
  10.9 (Ultraleap 33.7). The refiner finds the real fingertip in the cloud, not just the label's convention; the
  click metric over all joints falls 13.1 -> 12.1.
- **Adopted for recordings**: correction model + point-voting tip refiner (needs the fused cloud, like the blend).
  The biggest single gain since the correction itself; the fingertip, 35 % of the leftover, is now near the label floor.
- Next: the same local voting for all 21 joints (knuckles 13.0 and middle/end joints 11.6 mm from the clicks are now the
  larger share); a final model trained on all four people with a saved checkpoint, applied in `tools/apply_correction.py`;
  the cloud ensemble retrained on v3 and the order blend / refiner decided; live use needs the cloud (about 4 fps).

## 2026-12-04: v3 cloud ensemble, and the local voting refiner on all 21 joints

Ada: cloud ensemble (5 nets, full settings) retrained on dataset v3, four people held out (job 115502; final model on all
four people, `models/cloud_correct_v3.pt`, job 115503); the voting refiner on all 21 joints, every frame refined by the
fold that never saw its person (job 115504, `training_results/tips_ada/j21_vote_all/`). Scored on the saved held-out
predictions with `tools/score_variants.py` (headline metric; `logs/score_variants_20261204.log`). The 5-fingertip row
reproduces the earlier full scoring exactly (10.02).

| variant (mm) | P01 | P02 | P03 | P04 | mean | wrist | knuckle | middle | end | tip |
|---|---|---|---|---|---|---|---|---|---|---|
| joints correction (v3) | 11.03 | 8.98 | 10.12 | 12.78 | 10.73 | 6.4 | 8.7 | 9.7 | 10.9 | 15.9 |
| cloud ensemble (v3) | 10.38 | 9.38 | 9.76 | 12.75 | 10.57 | 6.1 | 8.5 | 9.7 | 10.9 | 15.9 |
| blend (50/50) | 10.66 | 8.94 | 9.64 | 12.66 | 10.48 | 6.1 | 8.4 | 9.6 | 10.6 | 15.5 |
| joints + 5-tip refiner (previous best) | 10.07 | 8.43 | 9.15 | 12.43 | 10.02 | 6.4 | 8.7 | 9.7 | 10.9 | 11.2 |
| blend + 5-tip refiner | 9.96 | 8.31 | 9.04 | 12.35 | 9.92 | 6.1 | 8.4 | 9.6 | 10.6 | 11.8 |
| joints + 21-joint refiner, finger joints (15) | 8.95 | 7.84 | 8.53 | 11.45 | 9.19 | 6.4 | 8.7 | 9.1 | 9.2 | 11.5 |
| blend + 21-joint refiner, finger joints | 9.12 | 7.99 | 8.61 | 11.31 | 9.26 | 6.1 | 8.4 | 9.2 | 9.5 | 12.1 |
| blend + 21-joint refiner, all joints | 8.97 | 8.24 | 8.63 | 11.04 | 9.22 | 6.7 | 8.9 | 9.2 | 9.5 | 12.1 |
| **blend + 21-joint refiner, all joints, half strength** | **8.66** | **7.94** | **8.47** | **11.34** | **9.10** | 5.7 | 8.1 | 8.9 | 9.3 | 12.7 |

- **With four people the cloud ensemble now beats the joints model on its own** (10.57 vs 10.73; P01 -0.65, P03 -0.36),
  where with three it only tied: more people is what the richer model needed. The blend is still better (10.48).
- **The 21-joint refiner is the largest step since the correction itself**: 10.02 -> 9.1-9.3 mm, better for every
  person. The gain is on the middle and end joints (end joint 10.9 -> 9.2), on top of the tips.
- The refiner's offsets were computed around the joints model's prediction; on the blend they are applied to slightly
  different positions (within the 6 mm training jitter), which is why the tip is a little worse on the blend rows.
- **The hand clicks disagree with the labels at the fingertips** (91 moments, P01-P03; median mm):

| vs clicks | all | wrist | knuckle | middle | end | tip |
|---|---|---|---|---|---|---|
| joints + 5-tip refiner (previous best) | **12.1** | 19.8 | 13.0 | 11.6 | 11.6 | **11.4** |
| blend + 21-joint, all joints, half | 12.2 | **18.2** | **11.7** | **11.3** | 10.8 | 13.7 |
| joints + 21-joint, finger joints | 12.3 | 19.8 | 13.0 | 11.7 | **10.7** | 12.6 |
| blend + 21-joint, finger joints | 12.5 | 19.1 | 12.6 | 11.9 | 11.2 | 13.2 |

  The 21-joint refiner helps every joint but the tip; at the tip the 5-tip refiner stays closest to the real fingertip
  (it was trained on tips only, with every point voting for one joint). Combined: the 21-joint refiner on the 16 non-tip
  joints (half strength) + the 5-tip refiner on the tips: **8.79 mm** on the labels (joints base; blend base 8.94),
  P01 8.52, P02 7.66, P03 8.26, P04 10.72.
- **Adopted: joints correction + 21-joint refiner (non-tips, half) + 5-tip refiner**, confirmed by the clicks:

| | labels, 4 people | clicks, all | wrist | knuckle | middle | end | tip |
|---|---|---|---|---|---|---|---|
| joints + 5-tip refiner (previous) | 10.02 | 12.1 | 19.8 | 13.0 | 11.6 | 11.6 | 11.4 |
| **joints + 21-joint (non-tips, x0.5) + 5-tip** | **8.79** | **11.6** | 18.7 | 12.0 | 11.3 | **10.3** | **11.4** |
| blend + 21-joint (non-tips, x0.5) + 5-tip | 8.94 | 11.7 | 18.2 | 11.7 | 11.3 | 10.8 | 11.8 |
| the labels themselves | | 11.2 | 20.6 | 12.3 | 11.0 | 9.4 | 10.9 |

  The corrected hand is now 0.4 mm from the labels' own distance to the clicks (Ultraleap 20.7). With the local
  refiners reading the cloud, the whole-hand cloud blend no longer adds anything (it is slightly worse at the tips), so
  it is off by default.
- `tools/apply_correction.py`: joints correction, then `joint_refiner_v3.pt` on the 16 non-tip joints (x0.5,
  `--joint-scale`) and `tip_refiner_v3.pt` on the tips, both offsets computed around the same hand (as scored),
  interpolated between cloud frames; `--blend` puts the whole-hand cloud model (`cloud_correct_v3.pt`) back in.

## 2026-12-04: how much the correction depends on Ultraleap (`tools/leap_loss.py`, `tools/side_check.py`)

`logs/leap_loss_20261204.log`. Dataset v3: **Ultraleap gives no hand of the recording's side in 10.7 % of the labelled
frames** (P01 11.8 %, P02 9.3 %, P03 4.8 %, P04 21.8 %). By pose: grasping 38.8 %, spread still 37.3 %, open still
23.9 %, edge of view 15.1 %, free slow 12.7 %, counting 11.6 %, wrist rotation 11.1 %; fist, pinch and pinching each
finger almost never. Stills lose whole takes (median gap 185 labelled frames for spread still): not a lost hand but a
wrong side.

**What the two cameras say on those frames** (68 sessions on disk, 37,820 labelled frames): cam_A right side 66.5 %,
cam_A nothing + cam_B right side 21.6 %, **cam_A wrong side + cam_B right side 3.7 %**, **cam_A nothing + cam_B wrong
side 7.7 %**, other wrong-side cases 0.5 %, **no camera seeing anything: 0** (labels only exist where the segmentation,
guided by Ultraleap, found a hand). So the loss is almost entirely Ultraleap naming the side wrong, not losing the hand.

- **cam_B fallback (3.7 %):** `leap21` gave up when cam_A named the wrong side, without trying cam_B (live mode already
  falls back). New `b_fallback=True` in `tools/apply_correction.py`: P02 right open still 46 -> 742 corrected frames,
  spread still 0 -> 716 (both ~8 mm from the labels; P02 is in training, so not a held-out figure). Training on the
  rescued frames: `tools/leap_correct.py --b-fallback` (own cache) running.
- **Wrong-side hands (7.7 %, mostly cam_B seeing the left hand from behind and calling it right):** the skeleton is a
  mirrored pose near the hand. Next: give the correction these frames with a "named wrong side" input (or mirror them)
  and let it learn the fix; the local cloud refiners then pull the joints onto the surface.
- **Badly wrong but present** (Ultraleap >= 40 mm; 480 frames, 369 of them edge of view): best model 54.4 -> 45.9 mm,
  still bad in 99.8 %; 25-40 mm: 26.8 -> 21.4, a quarter still >= 25 mm. Next: refiners trained from 15-25 mm starting
  errors, and a cloud model trained with Ultraleap's input corrupted.
- **Wrong-side hands are not a mirror of the right answer** (`tools/wrong_side_diag.py`,
  `logs/wrong_side_diag_20261204.log`; `leap21(..., wrong_ok=True)` returns them flagged): right-side Ultraleap 18.8 mm
  from the label (wrist-relative 18.0); wrong-side 56.9 (59.5); with the fingers relabelled (thumb<->pinky,
  index<->ring) 45.3 (50.9). The pose itself is wrong, and relabelling helps some takes and hurts others, so no rule
  recovers them: they need a model that places the hand from the cloud with Ultraleap only as a rough hint (cloud model
  trained with Ultraleap's input corrupted).
- With `--b-fallback` the training pairs cover 93.0 % of labelled frames (was 89.3 %; cam_B 9,361 -> 11,047).

## 2026-12-04: is MANO's fingertip the clicked fingertip? (`tools/tip_convention.py`, `tools/tip_extend.py`)

`logs/tip_convention_20261204.log`, 347 fingertips clicked in both cameras. Offset to the click along the finger's last
bone (+ = click beyond the tip) / across it, median mm:

| | thumb | index | middle | ring | pinky | all |
|---|---|---|---|---|---|---|
| labels, along / across | -4.1 / 7.4 | +1.6 / 6.3 | +4.6 / 4.7 | +5.5 / 13.0 | +0.3 / 8.0 | **+1.4 / 6.7** |
| best model, along / across | -0.4 / 8.4 | +5.4 / 7.5 | +11.3 / 6.6 | +6.5 / 12.9 | +4.7 / 8.0 | +5.6 / 7.9 |

- **No convention bias in the labels**: +1.4 mm along the bone overall, varying by person (P02 -0.9, P03 +1.4, P04
  +6.4); a per-finger shift learned on the other people makes the label tips worse (9.8 -> 12.2 mm). MANO's tip point
  is where people click, within the labels' scatter.
- **The model's tips sit 2.5-4.7 mm short of the labels along the label's last bone** (every finger, nearly every
  person), but **about 0 along the model's own last bone**: a per-finger shift along the predicted bone, learned
  leave-one-person-out on the labels, changes nothing (8.79 -> 8.82 mm; `logs/tip_extend_20261204.log`). The tip is
  at the right distance from the model's end joint; the last segment points differently, i.e. the remaining tip error
  is finger **bend**, not length. Not adopted.
- So the fingertip item reduces to the labels (their scatter, 6-13 mm across the bone, is the floor) and to bend:
  next is label repair, then finger-bend features for the refiner (the local cloud along the whole finger, not only
  around the tip).
- **cam_B fallback in training adopted** (`tools/leap_correct.py --b-fallback`, own cache;
  `logs/leap_correct_v3_bfb_20261204.log`): on the 41,398 frames both runs score, 10.73 -> **10.67 mm** (P01 11.03 ->
  11.04, P02 8.98 -> 8.92, P03 10.12 -> 10.10, P04 12.78 -> 12.62); the 1,686 rescued frames go from Ultraleap's 18.3 to
  9.9 mm. Final model `models/leap_correct_v3_1.pt` (trained with the fallback).
- **Flips are mostly not label errors** (`tools/flip_stretches.py`, `logs/flip_stretches_20261204.log`; 17 sessions on
  disk with 127 flips): stretches of 1-5 fitted frames between flips are wrong (+36 mm from Ultraleap vs the session's
  best stretch, 72 % > +10 mm); stretches of 5-20 +4.4, 20-100 +3.0, 100+ +1.2 mm: most flips are real fast turns
  (wrist rotation, edge of view). The labels' palm direction agrees with Ultraleap's in all but 48 frames
  (palm-normal angle 8.8 deg in takes without flips, 17.5 at 0-1 steps from one). The wrong short stretches are ~50
  frames: repairing them cannot move any score; `flip_stretches.py` stays as the flip check for new people. Label
  flags vs clicks (`tools/label_flags.py`): 4 clicked moments within 4 steps of a flip 26 mm, label jump >= 4x 22 mm,
  others 11.5 mm; model-label disagreement a weak flag. The labels' 11.2 mm to the clicks includes click error (e.g.
  knuckles clicked on the bump); the left-hand shapedirs fix (~1 mm on left hands, 2026-12-01) is the one known
  systematic label error, to apply in one Kaggle batch with P05's fitting.
- **Live and recordings now use `models/leap_correct_v3_1.pt`** (four people, cam_B fallback in training);
  replays of P01-P04 use `models/leap_correct_v3_1_without_<person>.pt` (checked: P04 free fast 2026-12-02_235128 with
  the model that never saw P04, 20.5 -> 17.5 mm mean per frame, joints only).
- **Ultraleap-free cloud model** (`tools/free_prep.py` -> `training_results/cloud/free_v3.npz`, every labelled frame,
  cloud cropped around its own centre, Ultraleap's skeleton only as a flagged hint; `tools/free_model.py`,
  `tools/ada_free.sbatch`): 1-epoch smoke test on P04 already takes its 1,330 wrong-side frames from Ultraleap's 54.6
  to 38.8 mm. Full four-person run on Ada (job 116099: `base`, and `nohint` = the cloud alone).

## 2026-12-04: Ultraleap-free cloud model, four people held out (Ada job 116099, `logs/ada_free_116099.log`)

Headline metric (median over sessions of each frame's median joint error), mm; `base` = Ultraleap's skeleton as an
optional flagged hint (dropped for half the training frames), `nohint` = the cloud alone in training and test.

| | P01 | P02 | P03 | P04 | mean |
|---|---|---|---|---|---|
| **wrong-side frames** (3,254): Ultraleap itself | 50.9 | 47.0 | 39.2 | 54.6 | 47.9 |
| wrong-side frames: `base` (wrong-side hint) | 21.6 | 23.5 | 21.0 | 26.0 | **23.0** |
| wrong-side frames: `nohint` | 24.5 | 29.2 | 21.3 | 22.1 | 24.2 |
| right-side frames: Ultraleap itself | 16.8 | 16.9 | 18.2 | 17.3 | 17.3 |
| right-side frames: `base`, cloud only (hint removed at test) | 13.0 | 13.2 | 15.5 | 16.7 | **14.6** |
| right-side frames: `nohint` | 13.1 | 13.9 | 16.1 | 17.8 | 15.2 |
| right-side frames: `base` with hint | 12.3 | 12.1 | 13.7 | 16.0 | 13.5 |
| right-side frames: current pipeline (joints + local refiners) | 8.52 | 7.66 | 8.26 | 10.72 | 8.79 |

- **The frames Ultraleap gets wrong are now usable: 47.9 -> 23.0 mm** on people never trained on. Before, these 7 % of
  frames had no correction at all.
- **From the cloud alone, without Ultraleap, the model beats Ultraleap** (14.6 vs 17.3 mm; 3 of 4 people clearly, P04
  16.7 vs 17.3): the first model in this project that does not need Ultraleap's pose and still beats it on new people.
- Where Ultraleap names the side right, the correction + local refiners stay far better (8.8): the free model is a
  fallback for the frames Ultraleap gets wrong, not a replacement. Its output is 23 mm off there, beyond the 6 mm the
  local refiners were trained to pull in; refiners trained from larger starting errors are the next step for them.
- Final model on all four people: Ada job 116114 -> `models/free_v3.pt`; then `apply_correction.py` uses it on
  frames with a fused cloud but no right-side Ultraleap hand.
- **Wired in for recordings**: `models/free_v3.pt` (all four people, job 116114; run-time class `tools/free_net.py`).
  `tools/apply_correction.py` now also writes every frame that has a fused cloud but no Ultraleap hand of the
  recording's side (method "cloud only (Ultraleap: other side)" / "(no Ultraleap)", source "none" when no camera has
  a hand; raw columns = the wrong-side hand or empty; `--no-free` to leave them out). Check on P04 right counting
  (2026-12-03_000019; P04 is in the final model's training, so not a held-out figure): 619 more frames, Ultraleap's
  wrong-side hand 67.7 mm -> 12.0 mm; the 252 tracked frames 21.2 -> 10.8 mm.
- Next: refiners for the free model's output (training data = its held-out cloud-only predictions, starting errors
  ~17 mm: `tools/free_to_pred.py` + `tools/tip_cloud_prep.py --joints all`), tested on the wrong-side frames.

## 2026-12-04: refiner on the Ultraleap-free model's output; disagreement flag

**Refiner for the free model (Ada 116169).** The 21-joint point-cloud refiner (`--no-cam --vote --sub 128 --jitter 10`)
was trained on the free model's held-out cloud-only predictions (`tools/free_to_pred.py --which cloud_only`, 346,070
joints; starting error 20.1 mm mean, much larger than the correction's). Leave one person out; applied to each test
person's wrong-side frames (`pred_free_wrong.npz`, 3,254 frames). Headline (median over sessions of the per-frame median
joint error), scored with `tools/score_apply.py`:

| on wrong-side frames | P01 | P02 | P03 | P04 | all |
|---|---|---|---|---|---|
| free model | 21.6 | 23.5 | 21.0 | 26.0 | 21.4 |
| + refiner, tips x1 | 19.5 | 23.7 | 17.3 | 24.2 | **20.0** |
| + refiner, all joints x0.5 | 19.3 | 25.1 | 16.7 | 23.7 | 19.4 |
| + refiner, all joints x1 | 20.2 | 26.7 | 16.3 | 21.5 | 19.7 |

Tips only is the safe choice (3 people better, P02 flat); all joints gains more overall but makes P02 worse. Final model
`models/free_j21_refiner_v3.pt` (Ada 116198, validation 20.4 -> 18.7 mm). Wired into `apply_correction.py` as opt-in
`--free-tips` (tips only, x1). Not default: on a training person's own recording (2026-12-03_000019, 619 cloud-only frames)
it over-corrects, 12.0 -> 13.0 mm, because the final free model already fits that person and the refiner learned the
larger errors it makes on unseen people. Check on P05 (the first truly new person) before switching it on.

**The free model as a confidence flag, not a replacement.** On the 41,398 held-out frames with both, the correction
(joints + refiners) and the free model's cloud-only prediction disagree (mean joint distance) by >= 25 mm on 12.3% of
frames. Disagreement ranks the correction's error (Spearman 0.47), but where they disagree the free model is the one that
is wrong (correction 16.1 mm, free 39.4 mm median of mean joint error); replacing or averaging there makes the overall
error worse (9.95 -> 10.06). So the free model stays for frames Ultraleap does not track, and the disagreement is a flag.
**Large-start refiner on the correction's hard frames: no (Ada 116197).** The same refiner applied to the correction's
5,310 flagged frames (disagreement >= 25 mm; label-free rule) makes them worse at every strength: headline 13.25 ->
13.35 (non-tips x0.5) .. 15.66 (all x1); P01 worse in every variant. The correction's remaining large errors are not the
kind the free model's errors teach. Not adopted.
