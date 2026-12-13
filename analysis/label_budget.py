"""Calibration label budget on DINOv3-L (Fig. 8, Section 4.6).

The backbone is frozen, so labels enter only through calibration: the DS
ranking (Eq. (6)) and the neuron budget K* (Eq. (7)). For each label budget,
measured in calibration groups (image pairs for CD, images or frames for AD),
the script
  1. draws that many groups from the whole calibration pool, ten times with
     independent draws,
  2. recomputes the DS ranking and K* on the drawn examples, and
  3. scores the whole test data with the l2 readout (Eq. (8)) and reports test
     pixel AUROC after bilinear upsampling to 256 x 256 (Eq. (9)).
The budget "Full" uses the whole pool once. Budgets larger than the pool are
skipped; they appear as dashes in Fig. 8.

Pools and test data:
  CD with a calibration split   the pool is that split; the test data are the
                                full official test split.
  TSUNAMI and AD                a fixed stratified pool_frac of the groups
                                (rng 12345) forms the pool; the test data are
                                all items of the remaining groups.
  The test data are the same for every budget and draw.
K* comes from run_visual.kstar_select, as in the main experiments.

Inputs:  the DINOv3-L activation caches written by main/run_visual.py.
Outputs, under $DIFFNEURON_ROOT/results/label_budget; the JSON and CSV files
feed Fig. 8:
  <dataset>_dinov3l.json   K* and test pixel AUROC of every (budget, draw);
                           budget 0 is the full pool
  summary.csv              mean and std over draws for every budget

Usage:
  DIFFNEURON_ROOT=/path/to/root python analysis/label_budget.py [dataset ...]
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as Fnn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "main"))
import run_visual as RV                                              # noqa: E402

OUT = f"{RV.ROOT}/results/label_budget"
BB = "dinov3l"
GRID, NTOK, PIX = RV.GRID, RV.NTOK, RV.PIX
# Calibration groups per budget; 0 is the whole calibration pool ("Full").
BUDGETS = [1, 2, 4, 8, 10, 16, 32, 64, 128, 0]
SEEDS = 10                     # independent draws per budget
BATCH = 24                     # test items per scoring chunk
POOL_SEED = 12345              # fixed calibration pool for TSUNAMI and AD
# S2Looking comes last: its 800-item calibration matrix is the largest.
DATASETS = ["LEVIR", "WHU", "SECOND", "TSUNAMI", "VL-CMU",
            "MVTec", "VisA", "Brain", "Liver", "Retina", "SHTech", "S2Looking"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def up(v):
    """Bilinear upsampling of [n, 32, 32] token scores to [n, 256, 256]."""
    t = torch.from_numpy(np.ascontiguousarray(v.reshape(-1, 1, GRID, GRID),
                                              dtype=np.float32))
    return Fnn.interpolate(t, size=(PIX, PIX), mode="bilinear",
                           align_corners=False).numpy().reshape(-1, PIX, PIX)


def run_dataset(ds):
    name = ds["name"]
    mT = np.load(f"{RV.OUT}/cache/{name}_{BB}_test_meta.npz")
    nT = int(mT["n"])
    DT = np.load(f"{RV.OUT}/cache/{name}_{BB}_test_dz.npy", mmap_mode="r")[:nT]
    YT, YPT, HAT, GT_ = mT["y"][:nT], mT["ypix"][:nT], mT["has_anom"][:nT], mT["gid"][:nT]
    if ds["protocol"] == "fixedtest":
        mC = np.load(f"{RV.OUT}/cache/{name}_{BB}_cal_meta.npz")
        nC = int(mC["n"])
        DC = np.load(f"{RV.OUT}/cache/{name}_{BB}_cal_dz.npy", mmap_mode="r")[:nC]
        YC, GC = mC["y"][:nC], mC["gid"][:nC]
        cal_items = np.arange(nC)
        test_items = np.arange(nT)
    else:
        # A fixed stratified fraction of the groups is the calibration pool;
        # test items come from the other groups, so no group is shared.
        gs = np.unique(GT_)
        rng0 = np.random.default_rng(POOL_SEED)
        gha = np.array([HAT[GT_ == g].max() for g in gs])
        pos = rng0.permutation(gs[gha == 1]); neg = rng0.permutation(gs[gha == 0])
        gcal = set(np.concatenate([pos[:max(1, int(len(pos) * ds["pool_frac"]))],
                                   neg[:max(1, int(len(neg) * ds["pool_frac"]))]]).tolist())
        cal_items = np.array([i for i in range(nT) if GT_[i] in gcal])
        test_items = np.array([i for i in range(nT) if GT_[i] not in gcal])
        DC, YC, GC = DT, YT, GT_

    # The whole test data, the same for every budget and draw.
    ti = test_items
    ypix = (YPT[ti] > 0).reshape(-1)

    cal_groups = np.unique(GC[cal_items])
    H = DC.shape[2]
    full_budget = len(cal_groups)

    def select(b, seed):
        """DS ranking and K* from b calibration groups; None without both classes."""
        rng = np.random.default_rng(10_000 * b + seed)
        pick = (cal_groups if b >= full_budget
                else rng.choice(cal_groups, b, replace=False))
        ci = np.where(np.isin(GC, pick) & np.isin(np.arange(len(GC)), cal_items))[0]
        dc = np.asarray(DC[ci]).reshape(-1, H).astype(np.float32)
        yc = YC[ci].reshape(-1)
        if yc.sum() < 5 or (yc == 0).sum() < 5:
            return None
        fg, bg = dc[yc == 1].mean(0), dc[yc == 0].mean(0)
        order = np.argsort(np.maximum(RV.ds_score(fg, bg), 0))[::-1].copy()
        K = int(RV.kstar_select(dc, yc, order))
        return dict(budget=b, seed=seed, kstar=K, sel=order[:K])

    # Calibration of every (budget, draw); the full pool comes first.
    cfull = select(full_budget, 0)
    if cfull is None:
        log(f"  {name}: the full calibration pool lacks target or background tokens")
        return None
    cfull["budget"] = 0
    runs, skipped = [cfull], []
    for b in BUDGETS:
        if b == 0 or b > full_budget:
            continue
        for seed in range(SEEDS):
            c = select(b, seed)
            if c is None:
                skipped.append(dict(budget=b, seed=seed))
            else:
                runs.append(c)

    # One chunked pass over the test data scores every selection.
    sc = np.empty((len(runs), len(ti) * NTOK), np.float32)
    for j0 in range(0, len(ti), BATCH):
        X = np.asarray(DT[ti[j0:j0 + BATCH]]).reshape(-1, H).astype(np.float32)
        sl = slice(j0 * NTOK, j0 * NTOK + len(X))
        for m, c in enumerate(runs):
            sc[m, sl] = np.linalg.norm(X[:, c["sel"]], axis=1)          # Eq. (8)
        del X

    res = dict(dataset=name, backbone=BB, full_budget=int(full_budget),
               n_test=int(len(ti)), H=int(H), budgets=BUDGETS, runs=[], skipped=skipped)
    for m, c in enumerate(runs):
        sp = up(sc[m].reshape(-1, GRID, GRID)).reshape(-1)
        res["runs"].append(dict(budget=int(c["budget"]), seed=int(c["seed"]),
                                kstar=int(c["kstar"]),
                                pix_auroc=float(roc_auc_score(ypix, sp))))
    json.dump(res, open(f"{OUT}/{name}_{BB}.json", "w"), indent=1)
    full = res["runs"][0]["pix_auroc"]
    log(f"  {name}: pool {full_budget} groups, K*={cfull['kstar']}, full pixel AUROC {full:.3f}")
    return res


def summary_rows(res):
    """Mean and std over draws for every budget; budget 0 is written as 'full'."""
    by_budget = {}
    for r in res["runs"]:
        by_budget.setdefault(r["budget"], []).append(r)
    rows = []
    for b in [b for b in BUDGETS if b in by_budget]:
        g = by_budget[b]
        v = [x["pix_auroc"] for x in g]
        rows.append(dict(dataset=res["dataset"], budget=b or "full", n_draws=len(g),
                         kstar_median=int(np.median([x["kstar"] for x in g])),
                         pix_auroc_mean=f"{np.mean(v):.4f}",
                         pix_auroc_std=f"{np.std(v):.4f}"))
    return rows


def main(names):
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for name in names:
        ds = next((d for d in RV.DATASETS if d["name"] == name), None)
        if ds is None:
            log(f"unknown dataset {name}")
            continue
        try:
            res = run_dataset(ds)
        except Exception as e:
            log(f"  {name} failed: {e}")
            traceback.print_exc()
            continue
        if res is not None:
            rows += summary_rows(res)
    if rows:
        with open(f"{OUT}/summary.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        log(f"wrote {OUT}/summary.csv ({len(rows)} rows)")


if __name__ == "__main__":
    main(sys.argv[1:] or DATASETS)
