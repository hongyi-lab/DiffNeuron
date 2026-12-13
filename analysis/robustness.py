"""Robustness to input corruptions with DINOv3-L (Figs. 10 and 11, Section 4.6).

The neurons, K* and the global threshold tau* (Eq. (10)) are selected on clean
calibration data; only the test inputs are corrupted and nothing is
recalibrated. Corruptions act on the original-resolution image (or tile) before
the resize to the backbone input:
  noise        additive Gaussian noise, sigma on the 0-255 scale
  blur         PIL Gaussian blur of the given radius
  brightness   PIL brightness factor 1 + delta

Fig. 10 (curves): on LEVIR-CD and WHU-CD both reference A and observation B are
corrupted with noise sigma in {5, 10, 15, 20, 30} and blur radius in {1, 2, 3}.
Every calibration resample of run_visual.py gives its own neurons and tau*;
each is applied to the same corrupted test set, and pixel F1, precision,
recall, IoU and AUROC are computed after bilinear upsampling to 256 x 256
(Eqs. (9)-(11)).

Fig. 11 (maps): on S2Looking only observation B is corrupted (noise sigma 30,
blur radius 1 and 2, brightness -0.3 and +0.3). The neurons and tau* of
calibration resample --seed (default 0) are used. The six test items with the
largest changed fraction are stored with the clean A, the corrupted B, the
ground truth, the 32 x 32 response map and the thresholded mask.

The AdaptOVCD curve of Fig. 10 comes from a separate run of AdaptOVCD on the
same corruption grid (analysis/adaptovcd/run_adaptovcd_robustness.py); its
summary CSV is merged into curves.csv with --adaptovcd.

Inputs:  raw LEVIR-CD, WHU-CD and S2Looking images under $DIFFNEURON_ROOT/data,
         and the caches of main/run_visual.py for calibration.
Outputs, under $DIFFNEURON_ROOT/results/robustness; curves.csv feeds Fig. 10
and the map file feeds Fig. 11:
  <dataset>_curves.json   metrics of every resample and setting, mean and std
  curves.csv              mean and std over resamples per setting (+ AdaptOVCD)
  s2looking_maps_seed<s>.npz
    settings, item_ids, Kstar, tau
    A        uint8 [6, 256, 256, 3]       clean reference
    B        uint8 [6, 6, 256, 256, 3]    observation under each setting
    gt       uint8 [6, 256, 256]          ground truth
    response float32 [6, 6, 32, 32]       l2 response of the selected neurons
    pred     uint8 [6, 6, 256, 256]       upsampled response > tau*

Usage:
  DIFFNEURON_ROOT=/path/to/root python analysis/robustness.py [--seed 0] \
      [--part all|curves|maps] [--adaptovcd results/adaptovcd/robustness_summary.csv]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as Fnn
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "main"))
import run_visual as RV                                              # noqa: E402

OUT = f"{RV.ROOT}/results/robustness"
BB = "dinov3l"
GRID, NTOK, PIX = RV.GRID, RV.NTOK, RV.PIX

CURVE_DATASETS = ["LEVIR", "WHU"]
# (label, kind, severity); the same grid is used for AdaptOVCD.
SETTINGS = ([("clean", "none", 0)] +
            [(f"noise{s}", "noise", s) for s in (5, 10, 15, 20, 30)] +
            [(f"blur{r}", "blur", r) for r in (1, 2, 3)])

MAP_DATASET = "S2Looking"
MAP_ITEMS = 6
MAP_SETTINGS = [("clean", "none", 0), ("noise30", "noise", 30),
                ("blur1", "blur", 1), ("blur2", "blur", 2),
                ("bright_m30", "brightness", -0.3), ("bright_p30", "brightness", +0.3)]
log = RV.log


def corrupt(im, kind, sev, seed):
    """Corrupt a PIL image at its original resolution; seed drives the noise."""
    if kind == "none" or sev == 0:
        return im
    if kind == "noise":
        a = np.asarray(im, np.float32)
        a = a + np.random.default_rng(seed).normal(0.0, float(sev), a.shape)
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if kind == "blur":
        return im.filter(ImageFilter.GaussianBlur(radius=int(sev)))
    if kind == "brightness":
        return ImageEnhance.Brightness(im).enhance(1.0 + float(sev))
    raise ValueError(kind)


def up(v):
    """Bilinear upsampling of [n, 32, 32] token scores to [n, 256, 256]."""
    t = torch.from_numpy(np.ascontiguousarray(v.reshape(-1, 1, GRID, GRID),
                                              dtype=np.float32))
    return Fnn.interpolate(t, size=(PIX, PIX), mode="bilinear",
                           align_corners=False).numpy().reshape(-1, PIX, PIX)


def make_act(spec):
    """Native activations H [tokens, U] of one PIL image at the operating layer."""
    model, block, fwd, (mean, std) = RV.load_backbone(spec)
    store = {}
    RV.down_proj(block.mlp).register_forward_pre_hook(
        lambda m, i: store.__setitem__("h", i[0].detach()))
    mn = torch.tensor(mean).view(3, 1, 1); sd = torch.tensor(std).view(3, 1, 1)

    @torch.no_grad()
    def act(im):
        im = im.resize((spec["side"], spec["side"]), Image.BILINEAR)
        t = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255.0
        fwd(model, ((t - mn) / sd).unsqueeze(0).to(RV.DEV))
        h = store["h"]
        if h.dim() == 3:
            h = h.squeeze(0) if h.shape[0] == 1 else (h.squeeze(1) if h.shape[1] == 1 else h)
        return h[-NTOK:].float().cpu().numpy()
    return act


def resample_split(ds, seed):
    """Clean calibration tokens of one resample of run_visual.eval_cell.

    Returns (dc, yc, ypc, YT, YPT, ti): calibration differences [tokens, U],
    their token and pixel labels, the test token and pixel labels and the
    indices of the evaluation items.
    """
    name = ds["name"]
    mT = np.load(f"{RV.OUT}/cache/{name}_{BB}_test_meta.npz")
    nT = int(mT["n"])
    DT = np.load(f"{RV.OUT}/cache/{name}_{BB}_test_dz.npy", mmap_mode="r")[:nT]
    YT, YPT, HAT, GT_ = mT["y"][:nT], mT["ypix"][:nT], mT["has_anom"][:nT], mT["gid"][:nT]
    rng = np.random.default_rng(seed)
    if ds["protocol"] == "fixedtest":
        mC = np.load(f"{RV.OUT}/cache/{name}_{BB}_cal_meta.npz")
        nC = int(mC["n"])
        DC = np.load(f"{RV.OUT}/cache/{name}_{BB}_cal_dz.npy", mmap_mode="r")[:nC]
        YC, GC, YPC = mC["y"][:nC], mC["gid"][:nC], mC["ypix"][:nC]
        gs = np.unique(GC)
        pick = rng.choice(gs, max(2, len(gs) // 2), replace=False)
        ci = np.where(np.isin(GC, pick))[0]
        dc = np.asarray(DC[ci]).reshape(-1, DC.shape[2]).astype(np.float32)
        yc, ypc = YC[ci].reshape(-1), YPC[ci]
        ti = np.arange(nT)
    else:
        gs = np.unique(GT_)
        gha = np.array([HAT[GT_ == g].max() for g in gs])
        pos = rng.permutation(gs[gha == 1]); neg = rng.permutation(gs[gha == 0])
        gcal = set(np.concatenate([pos[:max(1, int(len(pos) * ds["pool_frac"]))],
                                   neg[:max(1, int(len(neg) * ds["pool_frac"]))]]).tolist())
        ci = np.array([i for i in range(nT) if GT_[i] in gcal])
        ti = np.array([i for i in range(nT) if GT_[i] not in gcal])
        dc = np.asarray(DT[ci]).reshape(-1, DT.shape[2]).astype(np.float32)
        yc, ypc = YT[ci].reshape(-1), YPT[ci]
    return dc, yc, ypc, YT, YPT, ti


def frozen_setup(ds, seed):
    """DS ranking (Eq. (6)), K* (Eq. (7)) and pixel tau* (Eq. (10)) on clean calibration data."""
    dc, yc, ypc, YT, YPT, ti = resample_split(ds, seed)
    fg, bg = dc[yc == 1].mean(0), dc[yc == 0].mean(0)
    order = np.argsort(np.maximum(RV.ds_score(fg, bg), 0))[::-1].copy()
    K = int(RV.kstar_select(dc, yc, order))
    sel = order[:K]
    cs = up(np.linalg.norm(dc[:, sel], axis=1)).reshape(-1)
    yp = (ypc.reshape(-1) > 0).astype(np.int8)
    q = np.quantile(cs, np.linspace(0.5, 0.999, 80))
    tau = float(q[int(np.argmax([f1_score(yp, cs > t, zero_division=0) for t in q]))])
    return dict(seed=seed, kstar=K, sel=sel, tau=tau), YT, YPT, ti


def prf(y, p):
    tp = int((p & (y == 1)).sum()); fp = int((p & (y == 0)).sum())
    fn = int((~p & (y == 1)).sum())
    pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
    return dict(f1=float(2 * pr * rc / max(pr + rc, 1e-9)), precision=float(pr),
                recall=float(rc), iou=float(tp / max(tp + fp + fn, 1)))


# ------------------------------------------------------------- Fig. 10 curves
def run_curves(act, spec):
    rows = []
    for name in CURVE_DATASETS:
        ds = next(d for d in RV.DATASETS if d["name"] == name)
        setups = []
        for seed in range(RV.SEEDS):
            # Both datasets use the full official test split, so ti is shared.
            cfg, YT, YPT, ti = frozen_setup(ds, seed)
            setups.append(cfg)
        items = list(ds["test_items"]())
        ypix = np.concatenate([(YPT[i] > 0).reshape(-1) for i in ti])
        maps = np.empty((len(setups), len(SETTINGS), len(ti), GRID, GRID), np.float32)
        for n_i, i in enumerate(ti):
            it = items[i]
            imA = RV.load_img(it["a"], it["crop"])
            imB = RV.load_img(it["b"], it["crop"])
            aA, aB = act(imA), act(imB)
            for si, (lab, kind, sev) in enumerate(SETTINGS):
                if kind == "none":
                    pA, pB = aA, aB
                else:
                    pA = act(corrupt(imA, kind, sev, 1000 * n_i + 1))
                    pB = act(corrupt(imB, kind, sev, 1000 * n_i + 2))
                d = pB - pA
                for r, cfg in enumerate(setups):
                    maps[r, si, n_i] = np.linalg.norm(d[:, cfg["sel"]], axis=1).reshape(GRID, GRID)
            if (n_i + 1) % 100 == 0:
                log(f"  {name}: {n_i + 1}/{len(ti)}")

        res = dict(dataset=name, backbone=BB, layer=int(spec["layer"]),
                   n_test=int(len(ti)), settings=[s[0] for s in SETTINGS],
                   resamples=[], mean={})
        for r, cfg in enumerate(setups):
            curves = {}
            for si, (lab, _, _) in enumerate(SETTINGS):
                sp = up(maps[r, si]).reshape(-1)
                m = prf(ypix.astype(int), sp > cfg["tau"])
                m["pix_auroc"] = float(roc_auc_score(ypix, sp))
                curves[lab] = m
            res["resamples"].append(dict(seed=cfg["seed"], kstar=cfg["kstar"],
                                         tau=cfg["tau"], curves=curves))
        for lab, kind, sev in SETTINGS:
            row = dict(method="DiffNeuron", dataset=name, kind="clean" if kind == "none" else kind,
                       severity=sev, n_items=len(ti), n_resamples=len(setups))
            for met in ("f1", "precision", "recall", "iou", "pix_auroc"):
                v = [s["curves"][lab][met] for s in res["resamples"]]
                res["mean"].setdefault(lab, {})[f"{met}_mean"] = float(np.mean(v))
                res["mean"][lab][f"{met}_std"] = float(np.std(v))
                row[f"{met}_mean"] = f"{np.mean(v):.4f}"
                row[f"{met}_std"] = f"{np.std(v):.4f}"
            rows.append(row)
        json.dump(res, open(f"{OUT}/{name}_curves.json", "w"), indent=1)
        mc = res["mean"]
        log(f"  {name}: clean F1 {mc['clean']['f1_mean']:.3f}, noise30 "
            f"{mc['noise30']['f1_mean']:.3f}, blur3 {mc['blur3']['f1_mean']:.3f}")
    return rows


def add_adaptovcd(rows, path):
    """Append the AdaptOVCD summary rows (both inputs corrupted, one run)."""
    for r in csv.DictReader(open(path)):
        rows.append(dict(method="AdaptOVCD", dataset=r["dataset"], kind=r["kind"],
                         severity=int(r["severity"]), n_items=int(r["n_pairs"]),
                         n_resamples="",
                         **{f"{m}_mean": f"{float(r[m]):.4f}"
                            for m in ("f1", "precision", "recall", "iou")}))
    return rows


# --------------------------------------------------------------- Fig. 11 maps
def run_maps(act, spec, seed):
    ds = next(d for d in RV.DATASETS if d["name"] == MAP_DATASET)
    cfg, YT, YPT, ti = frozen_setup(ds, seed)
    sel, tau = cfg["sel"], cfg["tau"]
    items = list(ds["test_items"]())
    frac = YT[ti].reshape(len(ti), -1).mean(1)
    picks = ti[np.argsort(frac)[::-1][:MAP_ITEMS]]
    A, Bs, gts, resp, pred = [], [], [], [], []
    for n_i, i in enumerate(picks):
        it = items[i]
        imA = RV.load_img(it["a"], it["crop"]); imB = RV.load_img(it["b"], it["crop"])
        aA = act(imA)
        rowB, rowR, rowP = [], [], []
        for _, kind, sev in MAP_SETTINGS:
            cB = corrupt(imB, kind, sev, 1000 * n_i + 2)
            s = np.linalg.norm((act(cB) - aA)[:, sel], axis=1).reshape(GRID, GRID)
            rowB.append(np.asarray(cB.resize((PIX, PIX), Image.BILINEAR), np.uint8))
            rowR.append(s.astype(np.float32))
            rowP.append((up(s)[0] > tau).astype(np.uint8))
        A.append(np.asarray(imA.resize((PIX, PIX), Image.BILINEAR), np.uint8))
        Bs.append(np.stack(rowB)); resp.append(np.stack(rowR)); pred.append(np.stack(rowP))
        gts.append((YPT[i] > 0).astype(np.uint8))
    path = f"{OUT}/s2looking_maps_seed{seed}.npz"
    np.savez_compressed(
        path, dataset=MAP_DATASET, backbone=BB, layer=int(spec["layer"]), seed=seed,
        Kstar=cfg["kstar"], tau=np.float32(tau),
        settings=np.array([s[0] for s in MAP_SETTINGS]), item_ids=picks.astype(np.int32),
        A=np.stack(A), B=np.stack(Bs), gt=np.stack(gts),
        response=np.stack(resp), pred=np.stack(pred))
    log(f"  {MAP_DATASET}: {len(picks)} items x {len(MAP_SETTINGS)} settings -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0,
                    help="calibration resample whose neurons and tau* give the Fig. 11 maps")
    ap.add_argument("--part", choices=["all", "curves", "maps"], default="all")
    ap.add_argument("--adaptovcd", default=None,
                    help="AdaptOVCD summary CSV to merge into curves.csv")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    spec = next(s for s in RV.BACKBONES if s["key"] == BB)
    act = make_act(spec)
    if args.part in ("all", "curves"):
        rows = run_curves(act, spec)
        if args.adaptovcd:
            rows = add_adaptovcd(rows, args.adaptovcd)
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(f"{OUT}/curves.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader(); w.writerows(rows)
        log(f"wrote {OUT}/curves.csv ({len(rows)} rows)")
    if args.part in ("all", "maps"):
        run_maps(act, spec, args.seed)


if __name__ == "__main__":
    main()
