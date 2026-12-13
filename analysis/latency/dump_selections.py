"""Neuron sets and thresholds of every calibration resample for the latency runs (Table 10).

The eval files of main/run_visual.py store K* but not the selected neuron
indices, which the timed readout has to gather. This script repeats the
calibration half of run_visual.eval_cell on the cached activation differences
with the same random streams: the calibration split of each resample, the DS
ranking (Eq. (6)), K* (Eq. (7)) and the pixel threshold tau* (Eq. (10)), fitted
on the calibration score map after bilinear upsampling to 256 x 256. K* is
checked against the eval file.

Inputs:  $DIFFNEURON_ROOT/results/main/cache and .../eval (main/run_visual.py)
Outputs: $DIFFNEURON_ROOT/results/latency/selections_<dataset>_<backbone>.npz
  sel_<seed>   int32 indices of the selected neurons of each resample
  seeds, kstar, tau, H, grid, pix, side, layer

Usage:
  DIFFNEURON_ROOT=/path/to/root python analysis/latency/dump_selections.py \
      [--backbones dinov3l] [--datasets LEVIR MVTec]
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as Fnn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "main"))
import run_visual as RV                                              # noqa: E402

OUT = f"{RV.ROOT}/results/latency"
GRID, NTOK, PIX = RV.GRID, RV.NTOK, RV.PIX


def tau_star(cal_tok_scores, ypc):
    """tau* of Eq. (10) on the upsampled calibration map, over 80 quantiles in [0.5, 0.999].

    F1 = 2TP / (2TP + FP + FN) of every candidate comes from sorted positive
    and negative scores, which gives the same threshold as scanning each
    candidate with sklearn's f1_score.
    """
    t = torch.from_numpy(np.ascontiguousarray(cal_tok_scores.reshape(-1, 1, GRID, GRID)))
    csp = Fnn.interpolate(t, size=(PIX, PIX), mode="bilinear",
                          align_corners=False).numpy().reshape(-1)
    yc = ypc.reshape(-1) > 0
    if yc.sum() < 10:
        return float(np.quantile(csp, 0.99))
    ths = np.quantile(csp, np.linspace(0.5, 0.999, 80))
    pos = np.sort(csp[yc]); neg = np.sort(csp[~yc])
    tp = len(pos) - np.searchsorted(pos, ths, side="right")
    fp = len(neg) - np.searchsorted(neg, ths, side="right")
    fn = len(pos) - tp
    f1s = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    return float(ths[int(np.argmax(f1s))])


def select_one(dc, yc, ypc, name):
    """DS ranking, K* and tau* of one resample's calibration tokens."""
    fg, bg = dc[yc == 1].mean(0), dc[yc == 0].mean(0)
    order = np.argsort(np.maximum(RV.ds_score(fg, bg), 0))[::-1].copy()
    K = RV.kstar_select(dc, yc, order)
    sel = order[:K]
    tau = tau_star(np.linalg.norm(dc[:, sel], axis=1), ypc)
    return sel.astype(np.int32), int(K), tau


def select_all(ds, bb):
    """Selections of every calibration resample of one (dataset, backbone) cell."""
    name = ds["name"]
    split = "cal" if ds["protocol"] == "fixedtest" else "test"
    tag = f"{name}_{bb}_{split}"
    m = np.load(f"{RV.OUT}/cache/{tag}_meta.npz")
    n, H = int(m["n"]), int(m["H"])
    D = np.array(np.load(f"{RV.OUT}/cache/{tag}_dz.npy", mmap_mode="r")[:n])
    Y, G, HA, YP = m["y"][:n], m["gid"][:n], m["has_anom"][:n], m["ypix"][:n]
    out = {}
    for seed in range(RV.SEEDS):
        rng = np.random.default_rng(seed)
        gs = np.unique(G)
        if ds["protocol"] == "fixedtest":
            pick = rng.choice(gs, max(2, len(gs) // 2), replace=False)
            ci = np.where(np.isin(G, pick))[0]
        else:
            gha = np.array([HA[G == g].max() for g in gs])
            pos = rng.permutation(gs[gha == 1]); neg = rng.permutation(gs[gha == 0])
            gcal = set(np.concatenate([pos[:max(1, int(len(pos) * ds["pool_frac"]))],
                                       neg[:max(1, int(len(neg) * ds["pool_frac"]))]]).tolist())
            ci = np.array([i for i in range(n) if G[i] in gcal])
        dc = D[ci].reshape(-1, H).astype(np.float32)
        yc = Y[ci].reshape(-1)
        if yc.sum() < 10:
            continue
        out[seed] = select_one(dc, yc, YP[ci], name)
        RV.log(f"  {name}/{bb} resample {seed}: K*={out[seed][1]} tau*={out[seed][2]:.4f}")
        dc = None
        gc.collect()
    return out, H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=["dinov3l"])
    ap.add_argument("--datasets", nargs="+", default=["LEVIR", "MVTec"])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for name in args.datasets:
        ds = next(d for d in RV.DATASETS if d["name"] == name)
        for bb in args.backbones:
            spec = next(s for s in RV.BACKBONES if s["key"] == bb)
            sels, H = select_all(ds, bb)
            seeds = sorted(sels)
            payload = {f"sel_{s}": sels[s][0] for s in seeds}
            payload.update(seeds=np.array(seeds, np.int32),
                           kstar=np.array([sels[s][1] for s in seeds], np.int64),
                           tau=np.array([sels[s][2] for s in seeds], np.float32),
                           H=np.int64(H), grid=np.int64(GRID), pix=np.int64(PIX),
                           side=np.int64(spec["side"]), layer=np.int64(spec["layer"]))
            p = f"{OUT}/selections_{name}_{bb}.npz"
            np.savez(p, **payload)
            ref = json.load(open(f"{RV.OUT}/eval/{name}_{bb}.json"))
            match = list(payload["kstar"]) == list(ref.get("kstar_list", []))
            RV.log(f"  -> {p}  K*={list(payload['kstar'])} "
                   f"({'matches' if match else 'differs from'} the eval file)")


if __name__ == "__main__":
    main()
