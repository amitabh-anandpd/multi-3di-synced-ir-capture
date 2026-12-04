"""Correct Ultraleap's own hand tracking with what our labels teach, and test it on people never trained on.

  python tools/leap_correct.py                    # dataset v1.1, leave one person out, all three corrections
  python tools/leap_correct.py --epochs 5          # quick check

Ultraleap's joints sit ~17 mm from our MANO labels, but only ~8 mm once each session's mean offset is removed: most of
its error is a steady bias (its joints sit inside the bones, its wrist is another landmark), which a correction learned
on other people may remove. Inputs are only what Ultraleap gives at run time (tracking.csv, cam_A's own tracking, else
cam_B's moved over with rig.json, as tools/evaluate.py does); no images.

Corrections, each trained on the training people only and applied to the test person's frames:
  offset  the mean label-minus-Ultraleap offset per joint, in the hand's own frame (moves and turns with the hand)
  linear  ridge regression from Ultraleap's pose (hand frame) to that offset
  mlp     a small network, same inputs and output; the checkpoint is chosen on the training people's last 20 % in time

Scores per test person, both ways the project uses (lower is better):
  ultraleap metric   per frame median over joints, per session median over frames, median over sessions
                     (tools/evaluate.py; the leapc_vs_label_mm in the manifest)
  model metric       per frame mean over joints, per session mean over frames, median over sessions
                     (train_kaggle_v1.ipynb; the image model's 32.7 mm is this one)
Independent check: 3D error to the hand-clicked joints (labels/joints/, triangulated from moments clicked in both
cameras), which never saw Ultraleap; each frame corrected by the fold that never trained on its person.
Frames are those of the image model's test set: MANO-fitted, not next to a palm/back flip (MAX_FLIP 1), Ultraleap
tracking the right hand side. Sessions not in sessions/ are read from drive_upload/<session>.zip (small files only).
"""
import argparse
import json
import os
import sys
import tempfile
import time
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from leap_features import Correction, features as features_of, leap21, to_cam as to_cam_of, to_local as to_local_of, train_mlp  # noqa: E402
from stereo import Unit  # noqa: E402

SMALL = ["session.json", "groups.json", "rig.json", "mano/smoothed.npz", "cam_A/tracking.csv", "cam_B/tracking.csv"]

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default=os.path.join(ROOT, "dataset_v1_1.json"))
ap.add_argument("--cache", default=os.path.join(tempfile.gettempdir(), "leap_correct"),
                help="where sessions only on the Drive zips are unpacked, and the paired joints are kept")
ap.add_argument("--max-flip", type=float, default=1)
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--out", default=os.path.join(ROOT, "training_results", "leap_correct", "results.json"))
ap.add_argument("--export", help="also write Ultraleap's joints, hand frames and input features of every frame it "
                "tracks to this .npz (for tools/leap_images.py), then stop")
ap.add_argument("--save-model", help="instead of evaluating: train the MLP correction on every person in the manifest "
                "(checkpoint chosen on their last 20 %% in time) and save it here, for tools/apply_correction.py")
ap.add_argument("--exclude-person", help="with --save-model: leave this person out (to test apply_correction.py on them)")
ap.add_argument("--second-view", action="store_true", help="also give the MLP cam_B's own tracking when both track")
ap.add_argument("--window", default="", help="neighbouring frames as input, cam_A frame offsets from "
                f"{list((-8, -4, -2, 2, 4, 8))}, e.g. -8,-4,-2 (past only: usable live) or -4,-2,2,4")
ap.add_argument("--ensemble", type=int, default=1, help="average this many MLPs (different seeds)")
ap.add_argument("--scale-norm", action="store_true", help="inputs and correction in units of the hand's size")
ap.add_argument("--pose-only", action="store_true", help="leave out the hand's position, orientation, palm width")
ap.add_argument("--width", type=int, default=256)
ap.add_argument("--dropout", type=float, default=0.1)
ap.add_argument("--wd", type=float, default=1e-3)
ap.add_argument("--train-max-flip", type=float, default=None, help="train (not test) only on frames further than this from a palm/back flip (labels near one are worse)")
ap.add_argument("--huber", type=float, default=0, help="robust loss: Huber on each joint distance, this many mm")
ap.add_argument("--train-hand", choices=["left", "right"], help="train on this hand only (tests whether --mirror-aug " "transfers to the other hand)")
ap.add_argument("--save-pred", help="also write every test frame's Ultraleap and MLP joints (rows of the cache, sess, frame, person) to this .npz, for per-frame comparisons between models")
ap.add_argument("--external", help="folder of pred_<person>.npz (rows, joints) from another model, e.g. tools/cloud_correct.py: scored as 'mlp' instead of this script's MLP (frames it has no prediction for keep the MLP's)")
ap.add_argument("--size-aug", type=float, default=0, help="also train on copies of every recording with the whole hand (Ultraleap's joints and the label, about Ultraleap's wrist) scaled by one factor per recording in [1-S, 1+S]: virtual people of other hand sizes")
ap.add_argument("--size-copies", type=int, default=1, help="with --size-aug: scaled copies per frame")
ap.add_argument("--shape-feats", action="store_true", help="also give the network the hand's bone lengths as Ultraleap measures them, the median over the recording (per-person hand shape, from Ultraleap alone)")
ap.add_argument("--angle-w", type=float, default=0, help="weight of a joint-angle range loss on the corrected hand (degrees outside the training labels' range)")
ap.add_argument("--palm-w", type=float, default=0, help="weight of a palm-structure loss (wrist and knuckle distances kept as in the label)")
ap.add_argument("--b-fallback", action="store_true", help="when cam_A calls the hand the other side, use cam_B's tracking (as live mode and apply_correction.py do); separate cache")
ap.add_argument("--bone-w", type=float, default=0, help="weight of a bone-length loss on the corrected hand (anatomical prior)")
ap.add_argument("--mirror-aug", action="store_true", help="also train on every frame mirrored left-right about cam_A's centre (a left hand seen by cam_A becomes a right hand seen by cam_A): covers poses one hand was never recorded in from cam_A")
ap.add_argument("--smooth", type=float, default=0, help="smooth the corrected joints over time (Gaussian sigma, in labelled frames; recordings only, not live)")
args = ap.parse_args()
man = json.load(open(args.manifest))
T0 = time.time()


def session_dir(s):
    d = os.path.join(ROOT, "sessions", s)
    if all(os.path.exists(os.path.join(d, p)) for p in SMALL):
        return d
    d = os.path.join(args.cache, s)
    if not all(os.path.exists(os.path.join(d, p)) for p in SMALL):
        with zipfile.ZipFile(os.path.join(ROOT, "drive_upload", f"{s}.zip")) as z:
            for p in SMALL:
                z.extract(f"{s}/{p}", args.cache)
    rf = os.path.join(d, "fused", "refine.json")  # the cam_B -> cam_A refinement fusion used (only the clicks need it)
    arc = os.path.join(ROOT, "raw_archive", "P01", "P01_raw_sessions.zip")
    if not os.path.exists(rf) and os.path.exists(arc):
        with zipfile.ZipFile(arc) as z:
            name = f"archive 1/{s}/fused/refine.json"
            if name in z.namelist():
                os.makedirs(os.path.dirname(rf), exist_ok=True)
                open(rf, "wb").write(z.read(name))
    return d


# ---- 1. pair Ultraleap's joints with the labels, frame by frame
OFFS = (-8, -4, -2, 2, 4, 8)  # neighbouring cam_A frames kept in the cache (~88 FPS: +-23-91 ms)
WIN = [OFFS.index(int(o)) for o in args.window.split(",")] if args.window else []
cache = os.path.join(args.cache, f"pairs_{os.path.basename(args.manifest)}{'_bfb' if args.b_fallback else ''}.npz")
D = dict(np.load(cache)) if os.path.exists(cache) else {}
if "LW" in D:
    print(f"paired joints from {cache}")
else:
    D = {k: [] for k in ("Y", "L", "src", "conf", "pw", "L2", "conf2", "LW", "flip", "sess", "frame", "person",
                         "left", "ht")}
    for k, r in enumerate(man["list"]):
        s, side = r["session"], r["hand"]
        d = session_dir(s)
        meta = json.load(open(f"{d}/session.json"))
        z = np.load(f"{d}/mano/smoothed.npz")
        get = leap21(d, meta, side, b_fallback=args.b_fallback)
        fd = z["flip_dist"] if "flip_dist" in z.files else np.full(len(z["frames"]), np.nan)
        n = len(z["frames"])
        for i, fa in enumerate(z["frames"].astype(int)):
            g = get(fa)
            D["Y"].append(z["joints"][i])
            D["L"].append(g[0] if g else np.full((21, 3), np.nan))
            D["src"].append(g[1] if g else -1)
            D["conf"].append(float(g[2]["confidence"]) if g else np.nan)
            D["pw"].append(float(g[2]["palm_width"]) if g else np.nan)
            o = get.other(fa) if g and g[1] == 0 else None  # cam_B's view, when cam_A is the primary
            D["L2"].append(o[0] if o else np.full((21, 3), np.nan))
            D["conf2"].append(float(o[1]["confidence"]) if o else np.nan)
            D["LW"].append(np.stack([(lambda q: q[0] if q else np.full((21, 3), np.nan))(get(fa + d)) for d in OFFS]))
            D["flip"].append(fd[i])
            D["sess"].append(s); D["frame"].append(fa); D["person"].append(r["person"]); D["left"].append(side == "left")
            D["ht"].append(i >= n - int(n * 0.2))  # last 20 % in time, as the notebook's checkpoint choice
        print(f"  {k + 1:2d}/{len(man['list'])} {s} {r['person']} {side:<5} {n} frames, "
              f"Ultraleap on {sum(1 for x in D['src'][-n:] if x >= 0)}", flush=True)
    D = {k: np.array(v, np.float32 if k in ("L2", "LW") else None) for k, v in D.items()}
    os.makedirs(args.cache, exist_ok=True)
    np.savez(cache, **D)
Y, L = D["Y"].astype(np.float64), D["L"].astype(np.float64)
flip_ok = ~((D["flip"] >= 0) & (D["flip"] <= args.max_flip))  # NaN (unknown, P01) is kept, as in the notebook
has = np.isfinite(L).all((1, 2))
use = flip_ok & has
print(f"{len(Y)} labelled frames; {flip_ok.sum()} after the flip rule; Ultraleap tracks the hand in {use.sum()} "
      f"({use.sum() / flip_ok.sum():.1%}) of those (cam_A {((D['src'] == 0) & use).sum()}, cam_B "
      f"{((D['src'] == 1) & use).sum()}); {time.time() - T0:.0f} s")


# ---- 2. inputs from Ultraleap's joints, in the hand's own frame (tools/leap_features.py)
FEAT_CFG = {"second_view": args.second_view, "window": [OFFS[k] for k in WIN], "scale": args.scale_norm,
            "pose_only": args.pose_only}
NET_CFG = {"width": args.width, "dropout": args.dropout, "wd": args.wd, "huber": args.huber, "bone_w": args.bone_w, "angle_w": args.angle_w, "palm_w": args.palm_w}
FEAT_CFG["mirror_aug"] = args.mirror_aug  # a training option, recorded with the model
FEAT_CFG["shape_feats"] = args.shape_feats
# per recording: the median of Ultraleap's own bone lengths over the frames it tracks (no labels involved)
SHAPE = np.zeros((len(L), 20))
if args.shape_feats:
    from leap_features import bone_lengths
    for s_ in dict.fromkeys(D["sess"]):
        k_ = (D["sess"] == s_) & has
        if k_.any():
            SHAPE[D["sess"] == s_] = np.median(bone_lengths(L[k_]), 0)



def features(idx):
    X, F = features_raw(idx)
    if args.shape_feats:
        X = np.concatenate([X, SHAPE[idx] / 50], 1)
    return X, F


def features_raw(idx):
    return features_of(L[idx], D["left"][idx], D["src"][idx], D["conf"][idx], D["pw"][idx],
                       P2=D["L2"][idx].astype(np.float64) if args.second_view else None,
                       conf2=D["conf2"][idx] if args.second_view else None,
                       PW=D["LW"][idx][:, WIN].astype(np.float64) if WIN else None, scale=args.scale_norm,
                       pose_only=args.pose_only)


def to_local(idx, F):  # label minus Ultraleap, in the hand frame
    return to_local_of(F, Y[idx], L[idx])


def to_cam(idx, F, d_local):  # corrected joints, camera frame
    return to_cam_of(L[idx], F, d_local)


if args.mirror_aug:  # the mirror needs cam_A's rectification and baseline (from any session of the manifest)
    _m0 = json.load(open(f"{session_dir(man['list'][0]['session'])}/session.json"))
    MIR_R1 = Unit(_m0["cameras"]["cam_A"]).R1
    MIR_B = _m0["calibration"]["cam_A"]["right"]["extrinsic"][0][3] - _m0["calibration"]["cam_A"]["left"]["extrinsic"][0][3]


def mirror(P):
    """Points (..., 3) in cam_A's frame mirrored through Ultraleap's own x = 0 plane (the device's centre): into
    Ultraleap's axes (depth.leap_to_unit backwards), x -> -x, and back."""
    Q = P @ MIR_R1  # unit -> (-x + b/2, z, y) of Ultraleap
    Q = Q * np.array([-1.0, 1, 1]) + np.array([MIR_B, 0, 0])  # x_leap -> -x_leap
    return Q @ MIR_R1.T


def size_aug(idx, X, T, Lloc):
    """Append --size-copies copies of the frames idx, the hand scaled about Ultraleap's wrist by one factor per recording
    (virtual people of other hand sizes); the palm width input scales with it."""
    rng = np.random.default_rng(len(idx))
    Xs, Ts, Ls = [X], [T], [Lloc]
    for c in range(args.size_copies):
        sess = D["sess"][idx]
        fac = {s_: rng.uniform(1 - args.size_aug, 1 + args.size_aug) for s_ in dict.fromkeys(sess)}
        k = np.array([fac[s_] for s_ in sess])[:, None, None]
        W = L[idx][:, :1]
        Lsc, Ysc = W + k * (L[idx] - W), W + k * (Y[idx] - W)
        Xc, Fc = features_of(Lsc, D["left"][idx], D["src"][idx], D["conf"][idx], D["pw"][idx] * k[:, 0, 0],
                             scale=args.scale_norm, pose_only=args.pose_only)
        if args.shape_feats:
            Xc = np.concatenate([Xc, SHAPE[idx] * k[:, 0] / 50], 1)
        Xs.append(Xc)
        Ts.append(to_local_of(Fc, Ysc, Lsc).reshape(-1, 63))
        Ls.append(np.einsum("nij,nkj->nki", Fc, Lsc - Lsc[:, :1]).reshape(-1, 63))
    return np.concatenate(Xs), np.concatenate(Ts), np.concatenate(Ls)


def train_set(idx):
    """MLP inputs and targets (n, 63); with --mirror-aug every frame also mirrored, as the other hand."""
    X, F = features(idx)
    T = to_local(idx, F).reshape(-1, 63)
    Lloc = np.einsum("nij,nkj->nki", F, L[idx] - L[idx][:, :1]).reshape(-1, 63)  # Ultraleap, hand frame
    if args.size_aug:
        X, T, Lloc = size_aug(idx, X, T, Lloc)
    if not args.mirror_aug:
        return X, T, Lloc
    assert not (args.second_view or WIN), "--mirror-aug with --second-view / --window is not implemented"
    Lm, Ym = mirror(L[idx]), mirror(Y[idx])
    Xm, Fm = features_of(Lm, ~D["left"][idx], D["src"][idx], D["conf"][idx], D["pw"][idx], scale=args.scale_norm,
                         pose_only=args.pose_only)
    if args.shape_feats:
        Xm = np.concatenate([Xm, SHAPE[idx] / 50], 1)  # bone lengths do not change under mirroring
    Lmloc = np.einsum("nij,nkj->nki", Fm, Lm - Lm[:, :1]).reshape(-1, 63)
    return (np.concatenate([X, Xm]), np.concatenate([T, to_local_of(Fm, Ym, Lm).reshape(-1, 63)]),
            np.concatenate([Lloc, Lmloc]))


if args.export:
    i = np.where(has)[0]
    Xf, Fi = features(i)
    os.makedirs(os.path.dirname(os.path.abspath(args.export)), exist_ok=True)
    np.savez_compressed(args.export, sess=D["sess"][i], frame=D["frame"][i].astype(np.int64),
                        L=L[i].astype(np.float32), F=Fi.astype(np.float32), feat=Xf.astype(np.float32))
    print(f"exported {len(i)} frames ({Xf.shape[1]} features each) to {args.export}")
    sys.exit(0)

if args.save_model:
    keep = use & (D["person"] != args.exclude_person)
    trn, val = np.where(keep & ~D["ht"])[0], np.where(keep & D["ht"])[0]
    (Xtr, Ttr, Ltr), (Xva, Tva, _) = train_set(trn), train_set(val)
    people = sorted(str(p) for p in set(D["person"][keep]))
    corrs = [train_mlp(Xtr, Ttr, Xva, Tva,
                       args.epochs, seed=k, Ltr=Ltr, **NET_CFG) for k in range(args.ensemble)]
    vbest = float(np.mean([b for _, b in corrs]))
    corr = Correction.ensemble([c for c, _ in corrs], meta={
        "manifest": man["name"], "people": people, "train_frames": int(len(trn)), "checkpoint_frames": int(len(val)),
        "epochs": args.epochs, "ensemble": args.ensemble, "net": NET_CFG, "features": FEAT_CFG,
        "checkpoint_val_mm": round(vbest, 2), "made": time.strftime("%Y-%m-%d"),
        "coordinates": "cam_A rectified-left (unit) frame, mm"})
    corr.save(args.save_model)
    print(f"trained on {people} ({len(trn)} frames; checkpoint choice {len(val)}, {vbest:.1f} mm) -> {args.save_model}")
    sys.exit(0)


def scores(idx, P):
    e = np.linalg.norm(P - Y[idx], axis=-1)  # (n, 21)
    rel = lambda a: a - a[:, :1]  # noqa: E731
    er = np.linalg.norm(rel(P) - rel(Y[idx]), axis=-1)[:, 1:]
    out = {}
    for name, f_j, f_s in (("ultraleap_metric", np.median, np.median), ("model_metric", np.mean, np.mean)):
        per = [f_s(f_j(e[D["sess"][idx] == s], 1)) for s in dict.fromkeys(D["sess"][idx])]
        per_r = [f_s(f_j(er[D["sess"][idx] == s], 1)) for s in dict.fromkeys(D["sess"][idx])]
        out[name] = round(float(np.median(per)), 2)
        out[name + "_wrist_rel"] = round(float(np.median(per_r)), 2)
    return out


def ridge(Xtr, Ttr, lam=1.0):
    Xb = np.c_[Xtr, np.ones(len(Xtr))]
    A = Xb.T @ Xb + lam * np.eye(Xb.shape[1])
    W = np.linalg.solve(A, Xb.T @ Ttr)
    return lambda X: np.c_[X, np.ones(len(X))] @ W


def mlp(Xtr, Ttr, Ltr, Xva, Tva, _Lva, epochs):
    corrs = [train_mlp(Xtr, Ttr, Xva, Tva, epochs, seed=k, Ltr=Ltr, **NET_CFG) for k in range(args.ensemble)]
    pred = lambda X: np.mean([c.local(X) for c, _ in corrs], 0).reshape(len(X), -1)  # noqa: E731
    pred.members = lambda X: np.stack([c.local(X) for c, _ in corrs])  # (members, n, 21, 3), hand frame
    return pred, np.mean([b for _, b in corrs])


# ---- 3. leave one person out
RES = {}
MEMBERS = {}
METHODS = ("ultraleap", "offset", "linear", "mlp")
PRED = {k: np.full_like(L, np.nan) for k in METHODS}  # each frame predicted by the fold that tests its person
for test in sorted(set(D["person"])):
    te = np.where(use & (D["person"] == test))[0]
    clean = ~((D["flip"] >= 0) & (D["flip"] <= args.train_max_flip)) if args.train_max_flip is not None else True
    if args.train_hand:
        clean = clean & (D["left"] == (args.train_hand == "left"))
    trn = np.where(use & clean & (D["person"] != test) & ~D["ht"])[0]
    val = np.where(use & clean & (D["person"] != test) & D["ht"])[0]
    Xte, Fte = features(te)
    Xtr, Ftr = features(trn)
    Xva, Fva = features(val)
    Ttr, Tva = to_local(trn, Ftr), to_local(val, Fva)
    off = np.concatenate([Ttr, Tva]).mean(0)
    lin = ridge(np.concatenate([Xtr, Xva]), np.concatenate([Ttr, Tva]).reshape(-1, 63), lam=10.0)
    net, vbest = mlp(*train_set(trn), *train_set(val), args.epochs)
    PRED["ultraleap"][te] = L[te]
    PRED["offset"][te] = to_cam(te, Fte, np.broadcast_to(off, (len(te), 21, 3)))
    PRED["linear"][te] = to_cam(te, Fte, lin(Xte).reshape(-1, 21, 3))
    PRED["mlp"][te] = to_cam(te, Fte, net(Xte).reshape(-1, 21, 3))
    if args.save_pred:  # each ensemble member's corrected joints, for disagreement-based weighting
        MEMBERS.setdefault("rows", []).append(te)
        MEMBERS.setdefault("joints", []).append(np.stack([to_cam(te, Fte, d) for d in net.members(Xte)], 1))
    if args.external:
        ext = np.load(os.path.join(args.external, f"pred_{test}.npz"))
        k_ = np.isin(ext["rows"], te)
        PRED["mlp"][ext["rows"][k_]] = ext["joints"][k_]
        print(f"  {test}: {k_.sum()} of {len(te)} test frames from {args.external}")
    if args.smooth:  # per session, along time (te is in frame order within each session)
        from scipy.ndimage import gaussian_filter1d
        for s_ in dict.fromkeys(D["sess"][te]):
            k = te[D["sess"][te] == s_]
            PRED["mlp"][k] = gaussian_filter1d(PRED["mlp"][k], args.smooth, axis=0, mode="nearest")
    RES[test] = {"frames": len(te), "sessions": len(set(D["sess"][te])),
                 "coverage": round(float(use[D["person"] == test].sum() / flip_ok[D["person"] == test].sum()), 3),
                 **{k: scores(te, PRED[k][te]) for k in METHODS}}
    print(f"\nTEST PERSON {test}: {len(te)} frames, {RES[test]['sessions']} sessions, Ultraleap tracks "
          f"{RES[test]['coverage']:.1%} of frames; trained on {len(trn)}, checkpoint choice {len(val)} "
          f"(mlp val {vbest:.1f} mm)")
    print(f"  {'':<10}{'ultraleap metric':>18}{'wrist-rel':>11}{'model metric':>15}{'wrist-rel':>11}")
    for k in ("ultraleap", "offset", "linear", "mlp"):
        s = RES[test][k]
        print(f"  {k:<10}{s['ultraleap_metric']:>18.1f}{s['ultraleap_metric_wrist_rel']:>11.1f}"
              f"{s['model_metric']:>15.1f}{s['model_metric_wrist_rel']:>11.1f}")

print("\nSUMMARY (median mm per test session; mean over the 3 test people):")
print(f"  {'':<10}{'ultraleap metric':>18}{'wrist-rel':>11}{'model metric':>15}{'wrist-rel':>11}")
for k in ("ultraleap", "offset", "linear", "mlp"):
    m = {c: np.mean([RES[p][k][c] for p in RES]) for c in RES[next(iter(RES))][k]}
    print(f"  {k:<10}{m['ultraleap_metric']:>18.1f}{m['ultraleap_metric_wrist_rel']:>11.1f}"
          f"{m['model_metric']:>15.1f}{m['model_metric_wrist_rel']:>11.1f}")

# ---- where the correction helps: per pose, hand, tracking camera and how wrong Ultraleap was (every person, each
# frame corrected by the fold that never trained on its person). Per frame mean joint error; median over the frames.
ui = np.where(use)[0]
e_u = np.linalg.norm(PRED["ultraleap"][ui] - Y[ui], axis=-1).mean(1)
e_m = np.linalg.norm(PRED["mlp"][ui] - Y[ui], axis=-1).mean(1)
pose_of = {r["session"]: r["pose"].removeprefix("N9 ") for r in man["list"]}  # P01's older notes carry "N9 "
groups = {
    "pose": np.array([pose_of[s] for s in D["sess"][ui]]),
    "hand": np.where(D["left"][ui], "left", "right"),
    "tracked by": np.where(D["src"][ui] == 0, "cam_A (own)", "cam_B (moved over)"),
    "hand / camera": np.char.add(np.where(D["left"][ui], "left / ", "right / "),
                                 np.where(D["src"][ui] == 0, "cam_A", "cam_B")),
    "Ultraleap error": np.select([e_u < 15, e_u < 25, e_u < 40], ["< 15 mm", "15-25 mm", "25-40 mm"], ">= 40 mm"),
}
BREAK = {}
print("\nWHERE IT HELPS (per-frame mean joint error, median over frames; model metric):")
for gname, g in groups.items():
    print(f"  by {gname}:{'frames':>{max(8, 44 - len(gname))}}{'Ultraleap':>11}{'+ MLP':>8}{'frames better':>15}")
    BREAK[gname] = {}
    for v in sorted(set(g), key=lambda v: -np.sum(g == v)):
        m = g == v
        BREAK[gname][v] = {"frames": int(m.sum()), "ultraleap_mm": round(float(np.median(e_u[m])), 2),
                           "mlp_mm": round(float(np.median(e_m[m])), 2),
                           "better_frac": round(float(np.mean(e_m[m] < e_u[m])), 3)}
        b = BREAK[gname][v]
        print(f"    {v[:38]:<40}{b['frames']:>8}{b['ultraleap_mm']:>11.1f}{b['mlp_mm']:>8.1f}{b['better_frac']:>14.0%}")

# ---- 4. an independent check: the hand-clicked joints (tools/click_joints.py), triangulated from moments clicked in
# both cameras (clicks3d.triangulate; rays meeting within 15 mm). The clicks never saw Ultraleap or the training.
sys.path.insert(0, os.path.join(ROOT, "tools"))
from clicks3d import clicked_pairs, triangulate  # noqa: E402

TYPES = {"wrist": [0], "knuckle": [1, 4, 7, 10, 13], "middle joint": [2, 5, 8, 11, 14],
         "end joint": [3, 6, 9, 12, 15], "tip": [16, 17, 18, 19, 20]}
idx_of = {(s, int(f)): i for i, (s, f) in enumerate(zip(D["sess"], D["frame"]))}
in_set = {r["session"] for r in man["list"]}
CL = []  # (index into D, triangulated clicks (21, 3))
for (sess, fa), cc in sorted(clicked_pairs(lambda s: s in in_set).items()):
    i = idx_of.get((sess, int(fa)))
    if len(cc) < 2 or i is None or not use[i]:
        continue
    d = session_dir(sess)
    meta = json.load(open(f"{d}/session.json"))
    X = triangulate(d, cc["cam_A"], cc["cam_B"], Unit(meta["cameras"]["cam_A"]), Unit(meta["cameras"]["cam_B"]))
    if np.isfinite(X).all(1).sum() >= 10:
        CL.append((i, X))
CLICKS = {}
if CL:
    ci = np.array([c[0] for c in CL])
    CX = np.stack([c[1] for c in CL])
    who = D["person"][ci]
    print(f"\nINDEPENDENT CHECK: {len(CL)} moments clicked in both cameras (P01 {np.sum(who == 'P01')}, P02 "
          f"{np.sum(who == 'P02')}, P03 {np.sum(who == 'P03')}), {np.isfinite(CX).all(-1).sum()} joints triangulated.")
    print("Each method's 3D error to the clicks, mm: median over clicked joints (mean per moment in brackets); "
          "corrections from the fold that never trained on that person")
    print(f"  {'':<12}" + "".join(f"{p:>16}" for p in ("P01", "P02", "P03", "all")))
    for k in ("label (MANO)",) + METHODS:
        P = Y[ci] if k == "label (MANO)" else PRED[k][ci]
        e = np.linalg.norm(P - CX, axis=-1)  # (m, 21), NaN where a joint was not triangulated
        row, CLICKS[k] = "", {}
        for p in ("P01", "P02", "P03", "all"):
            m = (who == p) if p != "all" else np.ones(len(ci), bool)
            v = e[m][np.isfinite(e[m])]
            pm = np.nanmean(e[m], 1)
            CLICKS[k][p] = {"median_mm": round(float(np.median(v)), 2), "mean_per_moment_mm": round(float(pm.mean()), 2),
                            "moments": int(m.sum())}
            row += f"{np.median(v):>8.1f} ({pm.mean():4.1f})"
        CLICKS[k]["by_joint_type"] = {t: round(float(np.nanmedian(e[:, j])), 2) for t, j in TYPES.items()}
        print(f"  {k:<12}{row}")
    print("  by joint type, all people (median mm):")
    print(f"  {'':<12}" + "".join(f"{t:>14}" for t in TYPES))
    for k in CLICKS:
        print(f"  {k:<12}" + "".join(f"{CLICKS[k]['by_joint_type'][t]:>14.1f}" for t in TYPES))

os.makedirs(os.path.dirname(args.out), exist_ok=True)
if args.save_pred:
    ok_ = np.isfinite(PRED["mlp"]).all((1, 2))
    np.savez_compressed(args.save_pred, rows=np.where(ok_)[0], ultraleap=PRED["ultraleap"][ok_].astype(np.float32),
                        mlp=PRED["mlp"][ok_].astype(np.float32), linear=PRED["linear"][ok_].astype(np.float32),
                        offset=PRED["offset"][ok_].astype(np.float32), label=Y[ok_].astype(np.float32),
                        sess=D["sess"][ok_], frame=D["frame"][ok_], person=D["person"][ok_], use=use[ok_],
                        member_rows=np.concatenate(MEMBERS["rows"]),
                        members=np.concatenate(MEMBERS["joints"]).astype(np.float32))  # (n, members, 21, 3)
    print(f"wrote {args.save_pred}")
json.dump({"manifest": man["name"], "max_flip": args.max_flip, "epochs": args.epochs, "results": RES,
           "clicks_3d": CLICKS, "where_it_helps": BREAK}, open(args.out, "w"), indent=1)
print(f"\nwrote {args.out}; {time.time() - T0:.0f} s")
