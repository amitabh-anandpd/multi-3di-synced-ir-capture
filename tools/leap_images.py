"""Ultraleap + IR images: does seeing the hand improve on correcting Ultraleap's joints alone (tools/leap_correct.py)?

Runs inside train_kaggle_v1.ipynb's namespace, after its data and model cells, so the images, labels, split and
augmentation are the notebook's own:

  python tools/run_notebook.py train_kaggle_v1.ipynb --upto 7 --then tools/leap_images.py
  sbatch tools/ada_train.sbatch --upto 7 --then tools/leap_images.py          # on Ada

Needs LEAP_NPZ (default training_results/leap_correct/leap_v1_1.npz, from tools/leap_correct.py --export): Ultraleap's
21 joints, its hand frame and input features for every frame it tracks. Frames it does not track (~7 %) are left out.

Two models per test person (leave one person out), both predicting a per-joint correction to Ultraleap in the hand's
own frame, starting from zero (= Ultraleap as is):
  ultraleap only      Ultraleap's features -> MLP             (the control: tools/leap_correct.py's MLP, on these frames)
  ultraleap + images  the same, plus ResNet-18 features of the 4 IR views (notebook augmentation)
The checkpoint is chosen on the training people's last 20 % in time; the test person is only used for the report.
Writes OUT/leap_images_results.json and OUT/best_leap_<model>_<person>.pt. RESUME = True keeps finished folds.
"""
LEAP_NPZ = globals().get("LEAP_NPZ", "training_results/leap_correct/leap_v1_1.npz")
LEAP_VARIANTS = globals().get("LEAP_VARIANTS", [("ultraleap only", False), ("ultraleap + images", True)])
AUGMENT = True  # prep(): the notebook's label-preserving augmentation for the image branch

_z = np.load(LEAP_NPZ)
_key = {(s, int(f)): k for k, (s, f) in enumerate(zip(_z["sess"], _z["frame"]))}
_row = np.array([_key.get((s, int(f)), -1) for s, f in zip(S_, FR)])
HAS = _row >= 0
_r = np.where(HAS, _row, 0)
Lg = torch.from_numpy(_z["L"][_r]).to(dev)        # Ultraleap's joints (n, 21, 3) mm, cam_A frame
Fg = torch.from_numpy(_z["F"][_r]).to(dev)        # its hand frame (n, 3, 3), rows = axes
FEAT = _z["feat"][_r].astype(np.float32)          # its input features (n, 76)
Dg = torch.einsum("nij,nkj->nki", Fg, Yg - Lg)    # label minus Ultraleap, in the hand frame (mm): the target
print(f"Ultraleap tracks {HAS.sum()} of {len(HAS)} frames ({HAS.mean():.1%}); only those are used here")


class LeapNet(nn.Module):
    def __init__(self, nf, images):
        super().__init__()
        self.images = images
        self.leap = nn.Sequential(nn.Linear(nf, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
        w = 256
        if images:
            r = torchvision.models.resnet18(weights="DEFAULT")
            wt = r.conv1.weight.data.mean(1, keepdim=True).repeat(1, C, 1, 1)
            r.conv1 = nn.Conv2d(C, 64, 7, 2, 3, bias=False)
            r.conv1.weight.data = wt
            r.fc = nn.Identity()
            self.img = r
            w += 512
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(w, 512), nn.GELU(), nn.Linear(512, 63))
        nn.init.zeros_(self.head[-1].weight)  # start from Ultraleap as is
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, f, x=None):
        h = self.leap(f)
        if self.images:
            h = torch.cat([h, self.img(x)], 1)
        return self.head(h).view(-1, 21, 3) * 10  # mm, hand frame


def leap_out(net, i, train=False):
    i = torch.as_tensor(i).to(dev)
    with torch.autocast("cuda", torch.float16, enabled=dev == "cuda"):
        d = net(FEATg[i], prep(gx(i), train) if net.images else None)
    return d.float()


@torch.no_grad()
def leap_predict(net, idx):  # corrected joints (n, 21, 3) mm, cam_A frame
    net.eval()
    out = []
    for b in range(0, len(idx), 256):
        i = torch.as_tensor(idx[b:b + 256]).to(dev)
        out.append(Lg[i] + torch.einsum("nji,nkj->nki", Fg[i], leap_out(net, i)))
    net.train()
    return torch.cat(out)


def leap_scores(idx, P):
    """Median over test sessions of (a) per-frame median over joints, per-session median (the manifest's
    Ultraleap metric) and (b) per-frame mean, per-session mean (the notebook's model metric); also wrist-relative."""
    T_ = Yg[torch.as_tensor(idx).to(dev)]
    e = (P - T_).norm(dim=-1).cpu().numpy()
    er = ((P - P[:, :1]) - (T_ - T_[:, :1])).norm(dim=-1)[:, 1:].cpu().numpy()
    ss = S_[idx]
    out = {}
    for name, fj in (("ultraleap_metric", np.median), ("model_metric", np.mean)):
        out[name] = round(float(np.median([fj(fj(e[ss == s], 1)) for s in dict.fromkeys(ss)])), 2)
        out[name + "_wrist_rel"] = round(float(np.median([fj(fj(er[ss == s], 1)) for s in dict.fromkeys(ss)])), 2)
    return out


def train_leap(images, trn, val, ckpt):
    net = LeapNet(FEAT.shape[1], images).to(dev)
    opt = torch.optim.AdamW(net.parameters(), LR if images else 1e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    spe = math.ceil(len(trn) / BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR if images else 1e-3, total_steps=EPOCHS * spe)
    best, t = 1e9, time.time()
    for ep in range(EPOCHS):
        perm = np.random.permutation(trn)
        losses = []
        for b in range(spe):
            i = torch.from_numpy(perm[b * BATCH:(b + 1) * BATCH]).to(dev)
            loss = (leap_out(net, i, True) - Dg[i]).norm(dim=-1).mean() / 10  # = mean joint error, cm
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            losses.append(loss.item() * 10)
        P = leap_predict(net, val)
        v = (P - Yg[torch.from_numpy(val).to(dev)]).norm(dim=-1).mean().item()
        star = v < best
        if star:
            best = v
            torch.save({"model": net.state_dict(), "images": images, "feat_mean": torch.from_numpy(fm),
                        "feat_std": torch.from_numpy(fs), "img": IMG,
                        "channels": C, "test_person": TEST_PERSON}, ckpt)
        left = (time.time() - t) / (ep + 1) * (EPOCHS - ep - 1)
        print(f"epoch {ep + 1:3d}/{EPOCHS}  train {np.mean(losses):6.1f} mm  val(training people) {v:6.1f} mm "
              f"{'*' if star else ' '}  ~{left / 60:.1f} min left", flush=True)
    net.load_state_dict(torch.load(ckpt)["model"])
    print(f"training {took(t)}, best val {best:.1f} mm, whole run {took(T_START)}")
    return net


RES_PATH = f"{OUT}/leap_images_results.json"
LRES = {}
if RESUME and os.path.exists(RES_PATH):
    LRES = json.load(open(RES_PATH))["results"]
    print("RESUME: kept from the earlier run:", {p: list(r) for p, r in LRES.items()})
for TEST_PERSON in FOLDS:
    set_split(TEST_PERSON)
    trn, val, tst = tr[HAS[tr]], va[HAS[va]], te[HAS[te]]
    fm, fs = FEAT[trn].mean(0), FEAT[trn].std(0) + 1e-6  # feature scaling from this fold's training frames
    FEATg = torch.from_numpy((FEAT - fm) / fs).to(dev)
    R = LRES.setdefault(TEST_PERSON, {})
    if "ultraleap" not in R:
        R["ultraleap"] = leap_scores(tst, Lg[torch.from_numpy(tst).to(dev)])
    for vname, images in LEAP_VARIANTS:
        if vname in R:
            print(f"\nMODEL {vname}  |  TEST PERSON {TEST_PERSON}: done in the earlier run, kept")
            continue
        print("\n" + "=" * 100 + f"\nMODEL {vname}  |  TEST PERSON {TEST_PERSON}  ({len(trn)} train, {len(val)} "
              f"checkpoint choice, {len(tst)} test frames; IMG {IMG}, {EPOCHS} epochs)\n" + "=" * 100)
        net = train_leap(images, trn, val, f"{OUT}/best_leap_{vname.replace(' + ', '_').replace(' ', '_')}_{TEST_PERSON}.pt")
        R[vname] = leap_scores(tst, leap_predict(net, tst))
        print(f"TEST {TEST_PERSON}: Ultraleap {R['ultraleap']['ultraleap_metric']:.1f} -> {vname} "
              f"{R[vname]['ultraleap_metric']:.1f} mm (model metric {R['ultraleap']['model_metric']:.1f} -> "
              f"{R[vname]['model_metric']:.1f})", flush=True)
        json.dump({"manifest": MANIFEST_URL.rsplit("/", 1)[-1], "leap_npz": os.path.basename(LEAP_NPZ),
                   "settings": {"MAX_FLIP": MAX_FLIP, "IMG": IMG, "EPOCHS": EPOCHS}, "results": LRES},
                  open(RES_PATH, "w"), indent=1)  # after every fold

names = ["ultraleap"] + [v for v, _ in LEAP_VARIANTS]
print("\nSUMMARY: Ultraleap + correction, leave one person out (median mm per test session; lower is better)")
for metric in ("ultraleap_metric", "model_metric"):
    print(f"\n{metric.replace('_', ' ')}:  " + "".join(f"{n:>22}" for n in names))
    for p in LRES:
        print(f"{p:<20}" + "".join(f"{LRES[p][n][metric]:>22.1f}" if n in LRES[p] else f"{'-':>22}" for n in names))
    done = [p for p in LRES if all(n in LRES[p] for n in names)]
    if done:
        print(f"{'mean':<20}" + "".join(f"{np.mean([LRES[p][n][metric] for p in done]):>22.1f}" for n in names))
print(f"\nsaved {RES_PATH} and best_leap_<model>_<person>.pt")
