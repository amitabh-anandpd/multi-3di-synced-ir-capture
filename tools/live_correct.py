"""Live demo: Ultraleap's hand tracking, and the same tracking corrected by models/leap_correct_v3_1.pt, side by side.

  python tools/live_correct.py                                   # live, cam_A (close the Ultraleap Control Panel)
  python tools/live_correct.py --replay sessions/2026-11-30_214241                 # a recording, with its labels
  python tools/live_correct.py --replay sessions/2026-11-30_214241 --save demo.mp4  # the same, to a video

Window (q or Esc quits, space pauses a replay): the camera's IR image (live, or a replay whose frames.bin is still on
disk), the hand seen from the camera, and seen from the side. Green: THE MODEL'S OUTPUT (Ultraleap corrected). Red: Ultraleap
as is (the model's input; --model-only hides it). Blue (replay only):
our MANO label, where the frame has one, with the running error of red and green against it.

Live uses both cameras as the recordings did (tools/leap_features.leap21): cam_A's own tracking when it sees the hand,
else cam_B's, moved into cam_A's frame with ./rig.json (valid while the cameras stay where its board was recorded;
when both see the hand the window shows how far apart they put the wrist). --hand left|right applies the training
rule: a hand Ultraleap names the other side is mirrored, so it is shown but not corrected. --log keeps every frame.
A replay of P01-P04 uses models/leap_correct_v3_1_without_<person>.pt, which never saw that person, so the numbers
on screen are a fair test; live (anyone new) uses models/leap_correct_v3_1.pt, trained on all four.
Pinch: MANO's tip points are the nail ends, so in a real pinch they are ~25-35 mm apart, not touching.
Grasping: Ultraleap often loses a hand holding an object; the correction cannot fix a hand that is not tracked.
"""
import argparse
import csv
import ctypes
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from depth import hand_joints, leap_to_unit  # noqa: E402
from fit_mano import MANO_TO_LEAP  # noqa: E402
from leap_features import Correction, features, leap21  # noqa: E402
from stereo import Unit, rig_path  # noqa: E402

CHAINS = [[0, 13, 14, 15, 16], [0, 1, 2, 3, 17], [0, 4, 5, 6, 18], [0, 10, 11, 12, 19], [0, 7, 8, 9, 20]]  # MANO order
RED, GREEN, BLUE, GREY = (60, 60, 230), (80, 220, 80), (240, 160, 40), (150, 150, 150)
S = 420  # panel size, px

ap = argparse.ArgumentParser()
ap.add_argument("--replay", metavar="SESSION", help="play a recorded session instead of the live camera")
ap.add_argument("--hand", choices=["left", "right"], help="replay: the hand (default: dataset.json, else cam_A's); "
                "live: the hand you show; frames where Ultraleap names the other side are not corrected (as in training)")
ap.add_argument("--model-only", action="store_true", help="draw only the model's output (green), not Ultraleap's (red)")
ap.add_argument("--cam-a-only", action="store_true", help="live: cam_A only (default: cam_A, else cam_B)")
ap.add_argument("--log", help="live: write every tracking frame (side, confidence, raw and corrected joints) to this CSV")
ap.add_argument("--model", default=os.path.join(ROOT, "models", "leap_correct_v3_1.pt"),
                help="default: live uses this; a replay of a dataset person uses models/leap_correct_v3_1_without_<person>.pt "
                     "if present (a model that never saw that person: a fair demo)")
ap.add_argument("--speed", type=float, default=1.0, help="replay speed")
ap.add_argument("--save", help="replay: write a video (.mp4) instead of opening a window")
args = ap.parse_args()
model = args.model
if args.replay and "--model" not in sys.argv:
    person = json.load(open(os.path.join(ROOT, "dataset.json")))["sessions"].get(
        os.path.basename(args.replay.rstrip("/\\")), {}).get("person")
    held_out = os.path.join(ROOT, "models", f"leap_correct_v3_1_without_{person}.pt")
    if person and os.path.exists(held_out):
        model = held_out
        print(f"{person}'s recording: using {os.path.basename(held_out)}, a model that never saw {person}")
corr = Correction.load(model)


def correct(P, left, src, conf, pw):
    """Ultraleap's joints (n, 21, 3), cam_A frame -> corrected joints."""
    X, F = features(P, np.asarray(left), np.asarray(src), np.asarray(conf), np.asarray(pw))
    return corr.apply(P, F, X)


def draw_skeleton(img, pts, colour, width=2):
    for ch in CHAINS:
        for a, b in zip(ch, ch[1:]):
            if np.isfinite(pts[[a, b]]).all():
                cv2.line(img, tuple(int(v) for v in pts[a]), tuple(int(v) for v in pts[b]), colour, width, cv2.LINE_AA)
    for p in pts:
        if np.isfinite(p).all():
            cv2.circle(img, tuple(int(v) for v in p), 3, colour, -1, cv2.LINE_AA)


ZOOM_MM = 230  # each skeleton panel spans this many mm around the hand


def panels(ir, hands, lines, show_ir=True):
    """One frame of the window. hands: [(joints (21, 3) cam_A frame or None, colour)]; the last finite one (the
    corrected hand) centres both views. lines: text for the top bar. show_ir: include the IR image panel."""
    cam = np.full((S, S, 3), 25, np.uint8)  # the hand seen from the camera, zoomed on it
    side = np.full((S, S, 3), 25, np.uint8)  # from the side: depth across, height down
    ref = next((P for P, _ in reversed(hands) if P is not None), None)
    if ref is not None:
        c = ref.mean(0)  # centre of the hand, mm
        k = S / ZOOM_MM  # px per mm at the hand
        for P, colour in hands:
            if P is None:
                continue
            z = np.where(P[:, 2] > 1, P[:, 2], np.nan)
            # perspective from the camera, scaled so one mm at the hand's depth is k px
            uv = np.stack([P[:, 0] / z - c[0] / c[2], P[:, 1] / z - c[1] / c[2]], 1) * c[2] * k + S / 2
            draw_skeleton(cam, uv, colour)
            draw_skeleton(side, np.stack([(P[:, 2] - c[2]) * k + S / 2, (P[:, 1] - c[1]) * k + S / 2], 1), colour)
        cv2.putText(cam, f"{c[2]:.0f} mm from the camera", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREY, 1)
    cv2.putText(cam, "camera view", (8, S - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREY, 1)
    cv2.putText(side, "side view (depth ->)", (8, S - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREY, 1)
    cv2.line(side, (S - 60, S - 30), (S - 60 + int(50 * S / ZOOM_MM), S - 30), GREY, 1)
    cv2.putText(side, "50 mm", (S - 60, S - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.4, GREY, 1)
    out = [cam, side]
    if show_ir:
        a = np.zeros((S, S, 3), np.uint8)
        if ir is not None:
            a = cv2.cvtColor(cv2.resize(ir, (S, S)), cv2.COLOR_GRAY2BGR)
        else:
            cv2.putText(a, "no IR image", (S // 2 - 70, S // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, GREY, 1)
        out = [a] + out
    out = np.hstack(out)
    bar = np.full((70, out.shape[1], 3), 15, np.uint8)
    for k, (txt, colour) in enumerate(lines[:3]):
        cv2.putText(bar, txt, (10, 20 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)
    return np.vstack([bar, out])


def replay(s):
    name = os.path.basename(s.rstrip("/\\"))
    meta = json.load(open(f"{s}/session.json"))
    side = args.hand or json.load(open(os.path.join(ROOT, "dataset.json")))["sessions"].get(name, {}).get("hand")
    if side is None:
        types = [r["type"] for r in csv.DictReader(open(f"{s}/cam_A/tracking.csv"))]
        side = max(set(types), key=types.count) if types else "right"
    get = leap21(s, meta, side)
    fr, P, src, conf, pw = [], [], [], [], []
    for f in get.frames:
        g = get(f)
        if g:
            fr.append(f); P.append(g[0]); src.append(g[1])
            conf.append(float(g[2]["confidence"])); pw.append(float(g[2]["palm_width"]))
    if not fr:
        sys.exit(f"Ultraleap never tracks a {side} hand in {s}")
    P = np.array(P)
    C = correct(P, np.full(len(P), side == "left"), src, conf, pw)
    lab = {}
    if os.path.exists(f"{s}/mano/smoothed.npz"):
        z = np.load(f"{s}/mano/smoothed.npz")
        lab = {int(f): J for f, J in zip(z["frames"], z["joints"])}
    rows = {int(r["frame_id"]): r for r in csv.DictReader(open(f"{s}/cam_A/frames.csv"))}
    has_ir = os.path.exists(f"{s}/cam_A/frames.bin")
    w, h = meta["image_size"]
    mm = np.memmap(f"{s}/cam_A/frames.bin", np.uint8, "r") if has_ir else None
    ts = {f: int(r["device_ts_us"]) for f, r in rows.items() if r.get("device_ts_us")}
    T = np.array([(ts[f] - ts[fr[0]]) / 1e6 if f in ts and fr[0] in ts else (f - fr[0]) / 88 for f in fr])  # s
    # running error against the labels, over every labelled frame up to each frame (also those skipped on screen)
    e = np.array([[np.linalg.norm(P[i] - lab[f], axis=1).mean(), np.linalg.norm(C[i] - lab[f], axis=1).mean()]
                  if f in lab else [np.nan, np.nan] for i, f in enumerate(fr)])
    m = np.isfinite(e[:, 0])
    run = np.cumsum(np.nan_to_num(e), 0) / np.maximum(np.cumsum(m), 1)[:, None]
    seen_lab = np.cumsum(m) > 0
    labf = np.array(sorted(lab), int)
    print(f"{name}: {side} hand, {len(fr)} tracked frames ({T[-1]:.1f} s), {len(lab)} labelled; "
          f"{'IR images' if has_ir else 'no frames.bin (pruned): no IR image'}")

    def frame(k):
        f = fr[k]
        ir = None
        if has_ir and f in rows:
            o = int(rows[f]["offset"])
            ir = np.asarray(mm[o:o + w * h]).reshape(h, w)
        r = run[k] if seen_lab[k] else None
        lines = [(f"{name}  {side} hand  frame {f}  t {T[k]:5.1f} s  tracked by {('cam_A', 'cam_B')[src[k]]}", GREY),
                 ("Ultraleap (red)" + (f": {r[0]:.1f} mm from the labels so far" if r is not None else ""), RED),
                 ("model output (green)" + (f": {r[1]:.1f} mm from the labels so far   |   label (blue)"
                                         if r is not None else ""), GREEN)]
        near = None  # labels exist on every 2nd-3rd frame: show the nearest within 4 frames, so it does not flicker
        if len(labf):
            j = int(np.clip(np.searchsorted(labf, f), 1, len(labf) - 1))
            g = min(labf[j - 1], labf[j], key=lambda x: abs(x - f))
            near = lab[g] if abs(g - f) <= 4 else None
        return panels(ir, [(near, BLUE)] + ([] if args.model_only else [(P[k], RED)]) + [(C[k], GREEN)], lines,
                      show_ir=has_ir)

    if args.save:  # 30 video frames per second of recording time (/ speed)
        writer = None
        for j in range(int(T[-1] * 30 / args.speed) + 1):
            k = min(int(np.searchsorted(T, j / 30 * args.speed, "right")) - 1, len(fr) - 1)
            img = frame(max(k, 0))
            if writer is None:
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 30, (img.shape[1], img.shape[0]))
            writer.write(img)
        writer.release()
        print(f"wrote {args.save}")
    else:
        t0, at, paused, k = time.monotonic(), 0.0, False, 0
        while k < len(fr):
            cv2.imshow("Ultraleap vs corrected", frame(k))
            key = cv2.waitKey(1 if not paused else 50) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
                t0, at = time.monotonic(), T[k]
            if not paused:  # real time: the frame due now
                k = max(k + 1, int(np.searchsorted(T, at + (time.monotonic() - t0) * args.speed, "right")) - 1)
        cv2.destroyAllWindows()
    if m.any():
        print(f"over {m.sum()} labelled frames: Ultraleap {run[-1][0]:.1f} mm, corrected {run[-1][1]:.1f} mm "
              f"(mean joint error per frame, averaged)")


def live():
    import leapc
    import torch
    torch.set_num_threads(1)  # a small network per frame: threads cost more than they save
    cams = json.load(open(os.path.join(ROOT, "config.json")))["cameras"]  # name -> serial
    want = [cams["cam_A"]] + ([] if args.cam_a_only else [cams["cam_B"]])
    conn, devices = leapc.connect(serials=want)
    by_serial = {d["serial"]: d for d in devices}
    if cams["cam_A"] not in by_serial:
        sys.exit(f"cam_A ({cams['cam_A']}) not found: is it plugged in, and the Ultraleap Tracking Service running?")
    names = {by_serial[s]["id"]: n for n, s in cams.items() if s in by_serial}  # device id -> cam_A / cam_B
    dev = {n: by_serial[cams[n]] for n in names.values()}
    unit = {n: Unit(cams[n]) for n in names.values()}
    rig = json.load(open(rig_path()))
    Ra, ta = np.array(rig["cameras"]["cam_A"]["R"]), np.array(rig["cameras"]["cam_A"]["t_mm"])
    Rb, tb = np.array(rig["cameras"]["cam_B"]["R"]), np.array(rig["cameras"]["cam_B"]["t_mm"])
    R, t = Ra.T @ Rb, Ra.T @ (tb - ta)  # cam_B frame -> cam_A frame (as tools/leap_features.leap21)
    st = {n: {"ir": None, "base": None, "hand": None, "t": 0.0, "fid": None, "ts": 0, "n": 0, "fps": 0.0} for n in names.values()}
    STALE = 0.15  # s: a camera's hand older than this counts as gone
    msg = leapc.LEAP_CONNECTION_MESSAGE()
    log, logged = None, None
    if args.log:
        log = csv.writer(open(args.log, "w", newline=""))
        log.writerow(["t_s", "camera", "tracking_frame", "type", "confidence", "palm_width", "corrected"]
                     + [f"raw_{j}_{a}" for j in range(21) for a in "xyz"] + [f"cor_{j}_{a}" for j in range(21) for a in "xyz"])
    t_start = t_fps = time.monotonic()

    def in_a(n, h):
        """One camera's hand -> Ultraleap's 21 joints in cam_A's frame (MANO order)."""
        J, _, wrist = hand_joints({k: str(v) for k, v in h.items()})
        P = leap_to_unit(np.vstack([J, wrist]), unit[n], st[n]["base"])
        return (P @ R.T + t if n == "cam_B" else P)[MANO_TO_LEAP]

    def choose(now):
        """cam_A's own hand when it sees one, else cam_B's (the training rule, tools/leap_features.leap21); with --hand,
        when cam_A names the other side but cam_B the right one, cam_B's (training dropped these frames; offline,
        held-out models: Ultraleap 19.7 -> corrected 11.2 mm on 1,490 of them). A hand named the other side by every
        camera that sees it is mirrored: shown, not corrected. -> (camera, hand, raw, corrected or None) or None."""
        fresh = {n: st[n]["hand"] for n in ("cam_A", "cam_B") if n in st and st[n]["hand"] is not None
                 and st[n]["base"] is not None and now - st[n]["t"] < STALE}
        order = [n for n in ("cam_A", "cam_B") if n in fresh]
        if args.hand:
            order = [n for n in order if fresh[n]["type"] == args.hand] or order[:1]
        if not order:
            return None
        n = order[0]
        h = fresh[n]
        raw = in_a(n, h)
        if args.hand and h["type"] != args.hand:
            return n, h, raw, None
        cor = correct(raw[None], [h["type"] == "left"], [int(n == "cam_B")], [h["confidence"]], [h["palm_width"]])[0]
        return n, h, raw, cor

    print(f"live on {' + '.join(sorted(dev))}; cam_B moved over with {os.path.basename(rig_path())} (board "
          f"{rig.get('board_session', '?')}); q or Esc quits" + (f"; logging to {args.log}" if log else ""))
    if "cam_B" not in dev and not args.cam_a_only:
        print("cam_B not found: cam_A only (right hands were mostly tracked by cam_B in training)")
    try:
        while True:
            for _ in range(60):  # drain the queue: newest image and hand of each camera
                if leapc.lib.LeapPollConnection(conn, 2, ctypes.byref(msg)) != leapc.RS_SUCCESS:
                    break
                n = names.get(msg.device_id)
                if n is None:
                    continue
                s = st[n]
                if msg.type == leapc.EVT_IMAGE:
                    img = leapc.image_event(msg).image[0]
                    p = img.properties
                    s["ir"] = np.frombuffer(leapc.image_bytes(img), np.uint8).reshape(p.height, p.width).copy()
                    if s["base"] is None:  # the stereo baseline, as capture_multi.py records it
                        cal = leapc.calibration(conn, dev[n]["handle"])
                        s["base"] = cal["right"]["extrinsic"][0][3] - cal["left"]["extrinsic"][0][3]
                elif msg.type == leapc.EVT_TRACKING:
                    fid, ts, rows = leapc.hands(msg)
                    s["hand"] = dict(zip(leapc.HAND_COLUMNS, rows[0])) if rows else None
                    s["t"], s["fid"], s["ts"] = time.monotonic(), fid, ts
                    s["n"] += 1
                    c = choose(time.monotonic()) if log is not None else None
                    if c is not None and (c[0], st[c[0]]["fid"]) != logged:
                        logged = (c[0], st[c[0]]["fid"])
                        cam, h, raw, cor = c
                        log.writerow([f"{time.monotonic() - t_start:.3f}", cam, st[cam]["fid"], h["type"],
                                      f"{h['confidence']:.3f}", f"{h['palm_width']:.1f}", int(cor is not None)]
                                     + [f"{v:.2f}" for v in raw.ravel()]
                                     + ([f"{v:.2f}" for v in cor.ravel()] if cor is not None else [""] * 63))
            now = time.monotonic()
            if now - t_fps > 1:
                for s in st.values():
                    s["fps"], s["n"] = s["n"] / (now - t_fps), 0
                t_fps = now
            def seen(n):  # what this camera's Ultraleap reports right now
                s = st[n]
                return s["hand"]["type"].upper() if s["hand"] is not None and now - s["t"] < STALE else "no hand"
            rate = "  ".join(f"{n} {st[n]['fps']:.0f} Hz: {seen(n)}" for n in sorted(st))
            c = choose(now)
            raw = cor = None
            ir = st["cam_A"]["ir"]
            if st["cam_A"]["base"] is None and now - t_start > 3:
                lines = [("no images from cam_A after 3 s: replug it, or restart the Ultraleap Tracking Service", RED)]
            elif c is None:
                lines = [(f"live {rate}", GREY), ("no hand" if st["cam_A"]["base"] is not None else
                                                  "waiting for the camera ...", GREY)]
            else:
                cam, h, raw, cor = c
                ir = st[cam]["ir"] if st[cam]["ir"] is not None else ir
                agree = ""
                if "cam_B" in st and all(now - st[n]["t"] < STALE and st[n]["hand"] is not None and st[n]["base"]
                                         is not None for n in ("cam_A", "cam_B")) \
                        and st["cam_A"]["hand"]["type"] == st["cam_B"]["hand"]["type"]:
                    gap = np.linalg.norm(in_a("cam_A", st["cam_A"]["hand"])[0] - in_a("cam_B", st["cam_B"]["hand"])[0])
                    agree = f"   cameras' wrists {gap:.0f} mm apart" + (" (rig moved?)" if gap > 40 else "")
                lag = (leapc.lib.LeapGetNow() - st[cam]["ts"]) / 1000  # ms from Ultraleap's frame to this screen
                lines = [(f"{rate}   latency {lag:.0f} ms   using {cam}"
                          + (f" (your hand: {args.hand.upper()})" if args.hand else "") + agree, GREY),
                         (f"Ultraleap as is (red): confidence {h['confidence']:.2f}   thumb-index tip gap "
                          f"{np.linalg.norm(raw[16] - raw[17]):.0f} mm", RED)]
                if cor is None:
                    lines += [(f"NOT corrected: Ultraleap calls this a {h['type']} hand (mirrored skeleton)", (0, 165, 255))]
                else:
                    shift = np.linalg.norm(cor - raw, axis=-1)
                    lines += [(f"model output (green): moved {shift.mean():.1f} mm (tips {shift[16:].mean():.1f})   thumb-index "
                               f"tip gap {np.linalg.norm(cor[16] - cor[17]):.0f} mm (a real pinch: ~25-35, tips are "
                               f"the nail ends)", GREEN)]
            frame = panels(ir, ([] if args.model_only and cor is not None else [(raw, RED)]) + [(cor, GREEN)], lines)
            cv2.imshow("Ultraleap vs corrected", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        leapc.close(conn, devices)
        cv2.destroyAllWindows()


if args.replay:
    replay(args.replay)
else:
    live()
