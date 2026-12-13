"""Selection frequency of every native neuron across calibration resamples (Section 4.4).

For every backbone and visual dataset the script repeats the calibration side
of main/run_visual.py for the ten calibration resamples: the same calibration
split, the DS ranking (Eq. (6)) and the neuron budget K* (Eq. (7)). It counts how many resamples select each of the U = 4096
native neurons. Only calibration items are read.

A neuron selected in at least 8 of the 10 resamples has a stable link to the
dataset. The counts feed Fig. 7 and the shared-neuron analysis: the shared set
(shared_neurons.py), Table 6 (table6_shared5.py) and Table 7 (table7_iml.py).

Inputs: the activation caches of main/run_visual.py under
$DIFFNEURON_ROOT/results/main/cache.

Outputs, under $DIFFNEURON_ROOT/results/sharing:
  membership_<backbone>.npz
    domains    str    [datasets]
    freq       int    [datasets, U]   resamples that select the neuron (0-10)
    members    bool   [datasets, U]   selected in at least one resample
    ranks      int16  [datasets, U]   rank in the DS order of resample --seed
                                      (0 = top); -1 if not selected there
    kstar      int    [datasets]      K* of resample --seed
    kstar_all  int    [datasets, 10]  K* of every resample; -1 if skipped

The within-dataset ranks and the displayed K* come from one calibration
resample, chosen by --seed (default 0). Existing files are skipped.

Usage:
  DIFFNEURON_ROOT=/path/to/root python sharing/dump_membership.py [--seed 0]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "main"))
import run_visual as R                                                # noqa: E402

CACHE = f"{R.OUT}/cache"
OUT = f"{R.ROOT}/results/sharing"
SEEDS = R.SEEDS
STABLE = 8                     # stable link: selected in >= 8 of 10 resamples
BACKBONE_KEYS = ["dinov3l", "dinov2l", "clipL"]
DOMS = ["LEVIR", "WHU", "S2Looking", "SECOND", "TSUNAMI", "VL-CMU",
        "MVTec", "VisA", "Brain", "Liver", "Retina", "SHTech"]


def calib_matrix(ds, bb, seed):
    """Calibration differences dc [tokens, U] (float32) and token labels yc of one resample.

    Reproduces the split of run_visual.eval_cell: half of the calibration
    groups for "fixedtest" datasets, a stratified pool_frac share of the
    groups for "pool" datasets.
    """
    name = ds["name"]
    rng = np.random.default_rng(seed)
    if ds["protocol"] == "fixedtest":
        m = np.load(f"{CACHE}/{name}_{bb}_cal_meta.npz")
        n = int(m["n"])
        D = np.load(f"{CACHE}/{name}_{bb}_cal_dz.npy", mmap_mode="r")[:n]
        Y, G = m["y"][:n], m["gid"][:n]
        gs = np.unique(G)
        pick = rng.choice(gs, max(2, len(gs) // 2), replace=False)
        ci = np.where(np.isin(G, pick))[0]
    else:
        m = np.load(f"{CACHE}/{name}_{bb}_test_meta.npz")
        n = int(m["n"])
        D = np.load(f"{CACHE}/{name}_{bb}_test_dz.npy", mmap_mode="r")[:n]
        Y, HA, G = m["y"][:n], m["has_anom"][:n], m["gid"][:n]
        gs = np.unique(G)
        gha = np.array([HA[G == g].max() for g in gs])
        pos = rng.permutation(gs[gha == 1]); neg = rng.permutation(gs[gha == 0])
        gcal = set(np.concatenate([pos[:max(1, int(len(pos) * ds["pool_frac"]))],
                                   neg[:max(1, int(len(neg) * ds["pool_frac"]))]]).tolist())
        ci = np.array([i for i in range(n) if G[i] in gcal])
    dc = np.asarray(D[ci]).reshape(-1, D.shape[2]).astype(np.float32)
    yc = Y[ci].reshape(-1)
    return dc, yc


def dump_backbone(bb, show_seed):
    out = f"{OUT}/membership_{bb}.npz"
    if os.path.exists(out):
        print("exists, skipped:", out)
        return
    members, ranks, freqs, kstars, kstar_all, names = [], [], [], [], [], []
    for dname in DOMS:
        ds = next((d for d in R.DATASETS if d["name"] == dname), None)
        if ds is None or not os.path.exists(f"{CACHE}/{dname}_{bb}_test_meta.npz"):
            continue
        freq = rank_show = k_show = None
        ks = np.full(SEEDS, -1, int)
        for seed in range(SEEDS):
            try:
                dc, yc = calib_matrix(ds, bb, seed)
            except Exception as e:
                print(f"  {dname}/{bb} resample {seed} skipped: {e}")
                continue
            if yc.sum() < 10:
                continue
            H = dc.shape[1]
            if freq is None:
                freq = np.zeros(H, int)
            fg = dc[yc == 1].mean(0); bg = dc[yc == 0].mean(0)
            order = np.argsort(np.maximum(R.ds_score(fg, bg), 0))[::-1]
            K = R.kstar_select(dc, yc, order)
            freq[order[:K]] += 1
            ks[seed] = K
            if seed == show_seed:
                k_show = K
                rank_show = np.full(H, -1, np.int16)
                rank_show[order[:K]] = np.arange(K, dtype=np.int16)
            dc = None
        if freq is None:
            continue
        members.append(freq > 0); ranks.append(rank_show); freqs.append(freq)
        kstars.append(k_show); kstar_all.append(ks); names.append(dname)
        print(f"  {dname}/{bb}: K*={k_show} union={int((freq > 0).sum())} "
              f"stable={int((freq >= STABLE).sum())}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(out, members=np.array(members), ranks=np.array(ranks),
                        freq=np.array(freqs), kstar=np.array(kstars),
                        kstar_all=np.array(kstar_all), domains=np.array(names))
    print("wrote", out, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=0,
                    help="calibration resample whose ranks and K* are stored")
    args = ap.parse_args()
    for bb in BACKBONE_KEYS:
        dump_backbone(bb, args.seed)


if __name__ == "__main__":
    main()
