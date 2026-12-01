# Related work, and what it means for this project

Read 2026-12-01. Each section: what the papers report, then how it bears on our data, labels or training. Figures are
quoted from the sources; where a source did not give a detail, that is said.

---

## 1. How accurate is Ultraleap / Leap Motion tracking?

**Reported:**
- Single-point accuracy with an industrial robot: about **1.2 mm** (2024 IEEE study, Ultraleap Stereo IR 170; also
  compared against OptiTrack). The original 2013 study used a robot with 0.2 mm accuracy and is where sub-millimetre
  claims come from. Both measure a single point under ideal conditions, not a hand.
- Hands in realistic use are much worse: mean finger-tracking error **13 mm** (sd 6) in a VR/AR headset study; mean
  pointing accuracy **17.3 mm** (sd 9.6) with human participants (2015 study cited there).
- Leap Motion Controller 2: palm-position error **5.2–5.3 mm** in the central volume (LMC1: 7.9–9.8 mm); **both get
  worse towards the edges of the tracking volume** (Sensors 2025).
- Finger joint angles vs Vicon: error is **largest at the PIP (middle) joint** (2025 study).

**For us:** our own measurement, Ultraleap's joints against hand-clicked joints, is **14.3 mm overall and 18.6 mm at the
fingertips**, which matches the 13–17 mm reported for real hand use. That makes the claim "our labels (11.0 mm overall,
9.0 mm at the tips) are more accurate than Ultraleap" consistent with independent studies, not just our own setup. The
edge-of-volume finding matches our edge-of-view sessions being the worst for both the tracker and the labels.

---

## 2. How hand-pose models are evaluated (MPJPE, root alignment)

**Reported (InterHand2.6M and follow-ups):** MPJPE is the mean Euclidean distance between predicted and true 3D joints,
**after aligning the root joint per hand**, in mm. Papers following the InterNet protocol use the **wrist as root**, and
some also **scale predictions by the true bone length**. Model-based and model-free protocols are not comparable.
Reported numbers range from about **40 mm** (the InterNet baseline, 'M' validation split) to about **9 mm** (recent
methods); they should not be compared without checking the protocol. Images are released at 512×334.

**For us:** our notebook already reports a **wrist-relative error**, which is the standard root-aligned MPJPE, as well as
the absolute error. Report both, and say which one is compared with which baseline. Our preliminary one-person run's
wrist-relative error (about 40–45 mm) sits at the level of a simple baseline, which is what a placeholder ResNet
trained on one person should be.

---

## 3. What to predict: root-relative, scale-normalised targets

**Reported (Iqbal et al., ECCV 2018, "latent 2.5D heatmap regression"; reused by FreiHAND):** represent each joint as
its 2D image position plus its **depth relative to the root (palm), normalised in scale** (one bone length fixed to a
constant). The authors argue this is **scale and translation invariant** and easier to estimate from images; the absolute
scale, when unknown, can come from mean training-set bone lengths. FreiHAND adopts the same root-relative,
scale-normalised formulation.

**For us:** this supports the top-ranked change in RECORD.md section 6: **predict joints relative to the wrist**, with
the wrist position separately. Our preliminary run failed mainly on hand position and orientation (P01's hands were
held 15 cm to one side), which is exactly what a translation-invariant target removes. The source did not report
cross-subject generalisation directly.

---

## 4. Hands holding objects (why our grasp takes fail)

**Reported (HOnnotate / HO-3D, CVPR 2020):** mutual occlusion between hand and object is the core difficulty; depth-only
fitting can mistake the grasping hand for the object surface. Instead of frame-by-frame tracking they **optimise the hand
and object poses jointly over the whole sequence** (a bundle-adjustment analogue), using MANO and the objects' 3D models,
with one or several RGB-D cameras. Their baseline predicts 2D keypoints with a CNN and fits MANO to them, which beat
regressing MANO parameters directly. Release: 77,558 frames, 68 sequences, 10 people, 10 objects.

**For us:** our finding that Ultraleap mostly loses a hand holding an object (left-hand grasp: cam_A 0–63 tracked frames
in 4 takes, cam_B naming the wrong hand) is the same occlusion problem. Our fit starts each frame from the tracker's
joints, so it inherits that failure. HO-3D's answer, a sequence-level fit that does not need a per-frame start, is the
principled fix, and is out of scope before submission. **Report grasping as a known limitation and cite this.**

---

## 5. Stereo and infrared hand datasets (where ours fits)

**Reported:**
- Li et al. (arXiv 2206.01384, 2022) estimate 3D hand pose **directly from stereo image pairs**, without explicit
  stereo matching, and report beating depth-based methods. They train on a **large synthetic stereo dataset** and note
  that **there is no extensive dataset** for training and evaluating such methods.
- ThermoHands (arXiv 2403.09871): about 96,000 synchronised multi-view frames from 28 participants, with thermal, **NIR**,
  depth and RGB, and 3D hand pose from an automatic annotation process (egocentric).
- EgoEV-HandPose (arXiv 2605.12297): stereo **event** cameras, 2,498 annotated sequence pairs, 10 participants, with
  RealSense RGB, infrared and depth.

**For us:** a real (not synthetic) **two-camera near-infrared stereo dataset with per-frame MANO labels, validated
against hand-clicked joints**, fills the gap Li et al. point out. ThermoHands is the closest comparison (it has NIR and
automatic annotation) but is egocentric, with a different sensor. Our input matches Li et al.'s direct-from-stereo idea:
the network sees both cameras' image pairs and never computes depth itself.

---

## 6. The MANO left-hand shape issue

**Reported:** a public project (ev2hands) applies `th_shapedirs[:, 0, :] *= -1` to the **left** MANO layer, with the
message "Fix th_shapedirs bug of MANO". That code loads MANO through **manopth**, not smplx. No source found explains the
cause or which MANO file versions are affected; the MANO v1.1 release (May 2018) rescaled shapedirs but does not mention
a sign flip.

**For us:** we measured directly that **smplx loads MANO_LEFT with shape directions identical to MANO_RIGHT's** (STATUS.md,
2026-12-01), and every left shape shows the index longer than the middle finger. The published fix matches our test, but
it is not confirmed for smplx by any source, so our own measurement is the evidence. The decision stands: documented, not
applied, because joint labels change by about 1 mm and applying it means refitting every left hand together.

---

## What to change because of this

1. **Training:** predict wrist-relative (root-relative) joints; this is now supported by the literature, not only by our
   preliminary run. Report wrist-relative MPJPE alongside the absolute error.
2. **Report:** state Ultraleap's error from the literature (13–17 mm for real hand use) next to our measured 14.3 mm, and
   our labels' 11.0 mm; cite the edge-of-volume finding for the edge-of-view sessions.
3. **Limitations:** cite HO-3D for grasping; cite the left-hand shapedirs issue with our own test.
4. **Contribution:** a real stereo NIR dataset with MANO labels validated against hand-clicked joints (gap noted by Li et al.).

## Sources

- [Analysis of the accuracy and robustness of the Leap Motion Controller (2013)](https://pubmed.ncbi.nlm.nih.gov/23673678/)
- [Precision and reliability of the Leap Motion sensor, static and dynamic tracking](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3958287/)
- [Analysis of precision and stability of hand tracking with Leap Motion (Sensors 2020)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7436110/)
- [Accuracy evaluation of touch tasks in VR/AR head-mounted displays (arXiv 2109.10607)](https://arxiv.org/pdf/2109.10607)
- [Sensors 2025: Leap Motion Controller 2 comparison](https://www.mdpi.com/1424-8220/25/18/5716)
- [Sensors 2025: hand tracking accuracy study](https://www.mdpi.com/1424-8220/25/24/7473)
- [Accuracy of video-based hand tracking for people with upper-body disabilities](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12103098/)
- [InterHand2.6M: dataset and baseline (arXiv 2008.09309)](https://arxiv.org/pdf/2008.09309)
- [3D interacting hand pose by de-occlusion and removal (arXiv 2207.11061)](https://arxiv.org/pdf/2207.11061)
- [Decoupled iterative refinement for interacting hands (arXiv 2302.02410)](https://arxiv.org/pdf/2302.02410)
- [Hand pose estimation via latent 2.5D heatmap regression (Iqbal et al., ECCV 2018)](https://arxiv.org/pdf/1804.09534)
- [FreiHAND (arXiv 1909.04349)](https://arxiv.org/pdf/1909.04349)
- [HOnnotate: 3D annotation of hand and object poses (CVPR 2020)](https://openaccess.thecvf.com/content_CVPR_2020/papers/Hampali_HOnnotate_A_Method_for_3D_Annotation_of_Hand_and_Object_CVPR_2020_paper.pdf)
- [End-to-end 3D hand pose from stereo images (arXiv 2206.01384)](https://arxiv.org/pdf/2206.01384.pdf)
- [ThermoHands (arXiv 2403.09871)](https://arxiv.org/html/2403.09871v4)
- [EgoEV-HandPose (arXiv 2605.12297)](https://arxiv.org/pdf/2605.12297)
- [ev2hands: MANO left-hand shapedirs fix](https://huggingface.co/spaces/Bobeabo/ev2hands/blob/main/model/utils.py)
- [MANO project page](https://mano.is.tue.mpg.de/)
