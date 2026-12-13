"""Five shared neurons fixed across all 12 visual datasets vs. random sets of five (Table 6).

The fixed set is the first five neurons of the shared-neuron ranking of
DINOv3-L (shared_neurons.py). The control is 30 uniform random 5-subsets of
the U = 4096 native neurons. Every set is scored with the l2 readout over its
neurons (Eq. (8)) on the activation differences cached by main/run_visual.py.
No neuron is selected again and no threshold is fitted.

Metric: pixel AUROC after bilinear upsampling to 256 x 256 (Eq. (9)) on the
11 dense datasets; frame AUROC (maximum token) on ShanghaiTech.

Evaluation splits follow run_visual.eval_cell. Datasets with an official test
split are scored once on it, since a fixed neuron set does not depend on the
calibration resample. Pool datasets (TSUNAMI and the AD datasets) are scored
on the evaluation part of each of the ten calibration resamples, and every
random set is scored on the same ten splits. "Shared" is the mean over these
splits and "Rand." the mean over the 30 random sets of their split means.

Inputs:
  $DIFFNEURON_ROOT/results/main/cache/<dataset>_dinov3l_{cal,test}_*   activation caches
  $DIFFNEURON_ROOT/results/sharing/membership_dinov3l.npz               dump_membership.py

Outputs, under $DIFFNEURON_ROOT/results/sharing/table6:
  shared5_<dataset>.json   per-split AUROC of the shared set and of every random set
  table6.csv               Shared and Rand. per dataset

Finished datasets are skipped, so an interrupted run resumes.

Usage:
  DIFFNEURON_ROOT=/path/to/root python sharing/table6_shared5.py [dataset ...]
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as Fnn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shared_neurons as SN                                           # noqa: E402

ROOT = os.environ.get("DIFFNEURON_ROOT", os.path.abspath("."))
CACHE = f"{ROOT}/results/main/cache"
OUT = f"{ROOT}/results/sharing/table6"
BB = "dinov3l"
H = 4096                       # native neurons U
GRID, NTOK, PIX = 32, 32 * 32, 256
SEEDS = 10                     # calibration resamples
K = 5                          # size of the fixed and random sets
NRAND = 30                     # random sets, seeds 30000..30029
NBIN = 1 << 16                 # histogram bins of the pixel AUROC
CHUNK = 24
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# (name, family, protocol, pool_frac), as in run_visual.DATASETS
DOMS = [("LEVIR", "CD", "fixedtest", None), ("WHU", "CD", "fixedtest", None),
        ("S2Looking", "CD", "fixedtest", None), ("SECOND", "CD", "fixedtest", None),
        ("TSUNAMI", "CD", "pool", 0.5), ("VL-CMU", "CD", "fixedtest", None),
        ("MVTec", "AD", "pool", 0.4), ("VisA", "AD", "pool", 0.4),
        ("Brain", "AD", "pool", 0.4), ("Liver", "AD", "pool", 0.4),
        ("Retina", "AD", "pool", 0.4), ("SHTech", "AD", "pool", 0.4)]
METRIC = {**{d[0]: "pix_auroc" for d in DOMS}, "SHTech": "frame_auroc"}
NICE = {"LEVIR": "LEVIR-CD", "WHU": "WHU-CD", "S2Looking": "S2Looking", "SECOND": "SECOND",
        "TSUNAMI": "TSUNAMI", "VL-CMU": "VL-CMU-CD", "MVTec": "MVTec-AD", "VisA": "VisA",
        "Brain": "Brain MRI", "Liver": "Liver CT", "Retina": "Retina OCT",
        "SHTech": "ShanghaiTech"}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def random_sets():
    return [np.random.default_rng(30_000 + r).permutation(H)[:K] for r in range(NRAND)]


def eval_splits(proto, pool_frac, nT, GT_, HAT):
    """Test-item indices of every split, as in run_visual.eval_cell.

    "fixedtest": the official test split, identical for every resample, so it
    is scored once. "pool": the evaluation groups of each of the ten
    resamples (stratified by label).
    """
    if proto == "fixedtest":
        return [np.arange(nT)]
    out = []
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        gs = np.unique(GT_)
        gha = np.array([HAT[GT_ == g].max() for g in gs])
        pos = rng.permutation(gs[gha == 1]); neg = rng.permutation(gs[gha == 0])
        npos = max(1, int(len(pos) * pool_frac)); nneg = max(1, int(len(neg) * pool_frac))
        gcal = set(np.concatenate([pos[:npos], neg[:nneg]]).tolist())
        out.append(np.array([i for i in range(nT) if GT_[i] not in gcal]))
    return out


# -------------------------------------------------------------------- metrics
def auroc_from_hist(hp, hn):
    P, N = hp.sum(), hn.sum()
    if P == 0 or N == 0:
        return float("nan")
    below = np.concatenate([[0.0], np.cumsum(hn)[:-1]])
    return float(((below + 0.5 * hn) * hp).sum() / (P * N))


@torch.no_grad()
def pixel_auroc(tok, ypix):
    """Pixel AUROC of token scores upsampled to 256 x 256, Eq. (9), exact up to NBIN bins.

    tok [n, 1024] float32, ypix [n, 256, 256] uint8. Bilinear values are
    convex combinations of token values, so [tok.min(), tok.max()] bounds
    every pixel score.
    """
    lo, hi = float(tok.min()), float(tok.max())
    rngv = max(hi - lo, 1e-12)
    hp = torch.zeros(NBIN, dtype=torch.float64, device=DEV)
    hn = torch.zeros(NBIN, dtype=torch.float64, device=DEV)
    for i in range(0, len(tok), 64):
        t = torch.from_numpy(tok[i:i + 64]).to(DEV).reshape(-1, 1, GRID, GRID)
        s = Fnn.interpolate(t, size=(PIX, PIX), mode="bilinear",
                            align_corners=False).reshape(-1)
        yp = torch.from_numpy(ypix[i:i + 64]).to(DEV).reshape(-1) > 0
        idx = ((s - lo) / rngv * (NBIN - 1)).clamp(0, NBIN - 1).long()
        hp += torch.bincount(idx[yp], minlength=NBIN).double()
        hn += torch.bincount(idx[~yp], minlength=NBIN).double()
    return auroc_from_hist(hp.cpu().numpy(), hn.cpu().numpy())


def frame_auroc(tok, ha):
    """Frame AUROC from the maximum token score."""
    lab = np.asarray(ha)
    if len(np.unique(lab)) < 2:
        return float("nan")
    return float(roc_auc_score(lab, tok.max(1)))


# ----------------------------------------------------------------------- cell
def run_cell(name, fam, proto, pool_frac, shared):
    jp = f"{OUT}/shared5_{name}.json"
    if os.path.exists(jp):
        log(f"{name}: exists, skipped"); return
    t0 = time.time()
    metric = METRIC[name]
    mT = np.load(f"{CACHE}/{name}_{BB}_test_meta.npz")
    nT, Hc = int(mT["n"]), int(mT["H"])
    DT = np.load(f"{CACHE}/{name}_{BB}_test_dz.npy", mmap_mode="r")[:nT]
    YPT, HAT, GT_ = mT["ypix"][:nT], mT["has_anom"][:nT], mT["gid"][:nT]
    rnd = random_sets()
    splits = eval_splits(proto, pool_frac, nT, GT_, HAT)

    # Squared differences of every neuron used by any set, [tokens, columns].
    cols = sorted({int(c) for v in [shared] + rnd for c in v})
    cpos = {c: i for i, c in enumerate(cols)}
    U = np.empty((nT * NTOK, len(cols)), np.float32)
    for i0 in range(0, nT, CHUNK):
        i1 = min(i0 + CHUNK, nT)
        Xc = np.asarray(DT[i0:i1]).reshape(-1, Hc)[:, cols].astype(np.float32)
        U[i0 * NTOK:i1 * NTOK] = Xc * Xc
        Xc = None

    def per_split(units):
        """l2 readout over `units` (Eq. (8)), scored on every split."""
        tok = np.sqrt(U[:, [cpos[int(c)] for c in units]].sum(1)).reshape(nT, NTOK)
        out = []
        for ti in splits:
            t = np.ascontiguousarray(tok[ti])
            out.append(pixel_auroc(t, YPT[ti]) if metric == "pix_auroc"
                       else frame_auroc(t, HAT[ti]))
        return out

    v = per_split(shared)
    res = dict(dataset=name, fam=fam, protocol=proto, metric=metric, K=K,
               n_splits=len(splits), shared_units=[int(x) for x in shared],
               shared=dict(mean=float(np.mean(v)), std=float(np.std(v)),
                           per_split=[float(x) for x in v]),
               random_units=[[int(x) for x in s] for s in rnd],
               random_per_set=[], random_per_set_per_split=[])
    for s in rnd:
        v = per_split(s)
        res["random_per_set"].append(float(np.mean(v)))
        res["random_per_set_per_split"].append([float(x) for x in v])
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(jp, "w"), indent=1)
    log(f"{name}: shared {res['shared']['mean']:.4f}  random "
        f"{np.mean(res['random_per_set']):.4f}  ({time.time() - t0:.0f}s)")


def make_table():
    rows = []
    for name, _, _, _ in DOMS:
        p = f"{OUT}/shared5_{name}.json"
        if not os.path.exists(p):
            continue
        r = json.load(open(p))
        nul = np.asarray(r["random_per_set"], float)
        rows.append(dict(dataset=NICE[name], metric=r["metric"], n_splits=r["n_splits"],
                         shared=r["shared"]["mean"], shared_std=r["shared"]["std"],
                         random_mean=float(nul.mean()), random_std=float(nul.std(ddof=1)),
                         shared_units=" ".join(map(str, r["shared_units"]))))
    if not rows:
        return
    with open(f"{OUT}/table6.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    for r in rows:
        print(f"  {r['dataset']:13s} Shared {r['shared']:.3f}  Rand. {r['random_mean']:.3f}")
    n_up = sum(r["shared"] > r["random_mean"] for r in rows)
    print(f"  mean over {len(rows)} datasets: Shared {np.mean([r['shared'] for r in rows]):.3f}"
          f"  Rand. {np.mean([r['random_mean'] for r in rows]):.3f}"
          f"  (Shared above Rand. on {n_up})")
    print("wrote", f"{OUT}/table6.csv")


def main():
    want = sys.argv[1:]
    shared = SN.shared_order(BB)[0][:K]
    log(f"shared set: {shared.tolist()}")
    for d in DOMS:
        if not want or d[0] in want:
            try:
                run_cell(*d, shared)
            except Exception:
                import traceback
                traceback.print_exc()
    make_table()


if __name__ == "__main__":
    main()
