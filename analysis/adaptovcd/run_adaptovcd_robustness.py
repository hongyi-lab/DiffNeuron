"""AdaptOVCD under input corruptions, the comparison curve of Fig. 10 (Section 4.6).

AdaptOVCD [dou2026adaptovcd] is third-party code and is not part of this
release. Install it and its weights separately (the DINOv3 + SAM + DGTRS-CLIP
configuration of the AdaptOVCD authors), point ADAPTOVCD_REPO at the checkout
and SAM_CHECKPOINT at the SAM ViT-H checkpoint, and adapt load_model() and
predict_pair() below to the inference API of the installed version; they are
the only AdaptOVCD-specific code.

For every corruption setting the script
  1. corrupts both test images A and B of every pair at their original
     resolution: PIL Gaussian blur of radius r, then additive Gaussian noise
     of standard deviation sigma on the 0-255 scale, clipped to [0, 255],
  2. runs AdaptOVCD on the corrupted pair and stores the binary change mask,
  3. accumulates one pixel confusion matrix over all pairs against the clean
     ground truth at its stored resolution and reports F1, precision, recall
     and IoU.
The settings are those of analysis/robustness.py: clean, sigma in
{5, 10, 15, 20, 30} with r = 0, and r in {1, 2, 3} with sigma = 0. The noise
seed of each image is derived from --noise-seed and the CRC-32 of its file
stem, so every run draws the same noise.

Inputs:  $DIFFNEURON_ROOT/data/<LEVIR-CD|WHU-CD|S2Looking>/test/{A,B,label}
Outputs, under $DIFFNEURON_ROOT/results/adaptovcd/<dataset>/sigma<s>_r<r>:
  A/, B/           corrupted inputs
  pred_masks/      AdaptOVCD masks (0/255 PNG)
  eval.json        pixel confusion counts and metrics
and $DIFFNEURON_ROOT/results/adaptovcd/robustness_summary.csv, which
analysis/robustness.py reads with --adaptovcd.

Usage:
  ADAPTOVCD_REPO=/path/to/AdaptOVCD SAM_CHECKPOINT=/path/to/sam_vit_h_4b8939.pth \
  DIFFNEURON_ROOT=/path/to/root \
      python analysis/adaptovcd/run_adaptovcd_robustness.py [--datasets LEVIR WHU]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = os.environ.get("DIFFNEURON_ROOT", os.path.abspath("."))
DATA = Path(f"{ROOT}/data")
OUT = Path(f"{ROOT}/results/adaptovcd")
ADAPTOVCD_REPO = os.environ.get("ADAPTOVCD_REPO", f"{ROOT}/models/AdaptOVCD")
SAM_CHECKPOINT = os.environ.get("SAM_CHECKPOINT", f"{ROOT}/models/sam_vit_h_4b8939.pth")

# Dataset key -> (folder under data/, image extension).
DATASETS = {"LEVIR": ("LEVIR-CD", ".png"), "WHU": ("WHU-CD", ".tif"),
            "S2Looking": ("S2Looking", ".tif")}
NOISE_SIGMAS = (5, 10, 15, 20, 30)
BLUR_RADII = (1, 2, 3)
# (sigma, radius) cells; (0, 0) is the clean input.
SETTINGS = [(0, 0)] + [(s, 0) for s in NOISE_SIGMAS] + [(0, r) for r in BLUR_RADII]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------- AdaptOVCD glue
def load_model():
    """Return an AdaptOVCD inference object; adapt to the installed API."""
    if ADAPTOVCD_REPO not in sys.path:
        sys.path.insert(0, ADAPTOVCD_REPO)
    last_err = None
    for impl in ("adapt_ovcd.inference", "adapt_ovcd.run_inference",
                 "adaptovcd.inference", "inference"):
        try:
            mod = __import__(impl, fromlist=["Inferencer"])
            cls = getattr(mod, "Inferencer", None) or getattr(mod, "CDInferencer", None)
            if cls is not None:
                return cls(sam_ckpt=SAM_CHECKPOINT, device="cuda")
        except Exception as e:
            last_err = e
    raise RuntimeError(f"no AdaptOVCD inference entry point found in {ADAPTOVCD_REPO}; "
                       f"edit load_model() for the installed version ({last_err!r})")


def predict_pair(model, path_a, path_b):
    """uint8 H x W change mask with values 0/255."""
    arr = np.asarray(model.predict(str(path_a), str(path_b)))
    if arr.dtype != np.uint8:
        arr = (arr > 0).astype(np.uint8) * 255
    elif arr.max() <= 1:
        arr = arr * 255
    return arr


# ------------------------------------------------------------- corruption
def corrupt_file(in_path, out_path, sigma, radius, seed):
    """Blur of the given radius, then Gaussian noise of std sigma (0-255 scale)."""
    img = Image.open(in_path).convert("RGB")
    if radius > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=radius))
    if sigma > 0:
        arr = np.asarray(img)
        noise = np.random.RandomState(seed).normal(0.0, sigma, size=arr.shape)
        img = Image.fromarray(np.clip(arr.astype(np.float32) + noise, 0.0, 255.0)
                              .astype(np.uint8))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


# --------------------------------------------------------------- evaluation
def _binary(p):
    img = Image.open(p)
    if img.mode != "L":
        img = img.convert("L")
    return np.asarray(img) > 0


def evaluate(pred_dir, gt_dir):
    """Pixel F1, precision, recall and IoU from one confusion matrix over all pairs.

    Pairs whose mask shape differs from the ground truth are skipped, not resized.
    """
    exts = (".png", ".tif", ".jpg")

    def find(d, stem):
        return next((d / f"{stem}{e}" for e in exts if (d / f"{stem}{e}").exists()), None)
    stems = sorted({p.stem for e in exts for p in pred_dir.glob(f"*{e}")} &
                   {p.stem for e in exts for p in gt_dir.glob(f"*{e}")})
    tp = fp = fn = tn = 0
    n_pairs = n_shape_mismatch = 0
    for stem in stems:
        pred, gt = _binary(find(pred_dir, stem)), _binary(find(gt_dir, stem))
        if pred.shape != gt.shape:
            n_shape_mismatch += 1
            continue
        tp += int((pred & gt).sum()); fp += int((pred & ~gt).sum())
        fn += int((~pred & gt).sum()); tn += int((~pred & ~gt).sum())
        n_pairs += 1
    precision = tp / (tp + fp + 1e-8) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn + 1e-8) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall + 1e-8)
          if (precision + recall) > 0 else 0.0)
    iou = tp / (tp + fp + fn + 1e-8) if (tp + fp + fn) > 0 else 0.0
    return dict(n_pairs=n_pairs, n_shape_mismatch=n_shape_mismatch,
                tp=tp, fp=fp, fn=fn, tn=tn, f1=float(f1), precision=float(precision),
                recall=float(recall), iou=float(iou))


def run_setting(model, name, sigma, radius, noise_seed):
    folder, ext = DATASETS[name]
    a_dir, b_dir = DATA / folder / "test" / "A", DATA / folder / "test" / "B"
    gt_dir = DATA / folder / "test" / "label"
    cell = OUT / name / f"sigma{sigma}_r{radius}"
    pred_dir = cell / "pred_masks"
    pred_dir.mkdir(parents=True, exist_ok=True)
    stems = sorted(p.stem for p in a_dir.glob(f"*{ext}"))
    n_failed = 0
    for stem in stems:
        out_path = pred_dir / f"{stem}.png"
        if out_path.exists():
            continue
        try:
            pa, pb = cell / "A" / f"{stem}{ext}", cell / "B" / f"{stem}{ext}"
            # The CRC-32 of the stem is the same in every run, unlike hash().
            h = zlib.crc32(stem.encode())
            corrupt_file(a_dir / f"{stem}{ext}", pa, sigma, radius,
                         (noise_seed * 10_000_003 + h + 1) & 0x7FFFFFFF)
            corrupt_file(b_dir / f"{stem}{ext}", pb, sigma, radius,
                         (noise_seed * 10_000_019 + h + 2) & 0x7FFFFFFF)
            Image.fromarray(predict_pair(model, pa, pb)).save(out_path)
        except Exception as e:
            n_failed += 1
            log(f"  {name} {stem} failed: {e!r}")
            traceback.print_exc()
    res = evaluate(pred_dir, gt_dir)
    res.update(method="AdaptOVCD", dataset=name, sigma=sigma, radius=radius,
               n_failed=n_failed)
    json.dump(res, open(cell / "eval.json", "w"), indent=1)
    log(f"  {name} sigma={sigma} r={radius}: F1 {res['f1']:.3f} ({res['n_pairs']} pairs)")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["LEVIR", "WHU"], choices=list(DATASETS))
    ap.add_argument("--noise-seed", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    model = load_model()
    rows = []
    for name in args.datasets:
        for sigma, radius in SETTINGS:
            r = run_setting(model, name, sigma, radius, args.noise_seed)
            kind, sev = (("noise", sigma) if sigma else ("blur", radius) if radius
                         else ("clean", 0))
            rows.append(dict(method="AdaptOVCD", dataset=name, kind=kind, severity=sev,
                             n_pairs=r["n_pairs"], f1=r["f1"], precision=r["precision"],
                             recall=r["recall"], iou=r["iou"]))
    with open(OUT / "robustness_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    log(f"wrote {OUT / 'robustness_summary.csv'}")


if __name__ == "__main__":
    main()
