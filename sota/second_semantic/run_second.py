"""DiffNeuron on SECOND semantic change (Section 4.2, Table 1, "Semantic change").

The script uses the method and the data protocol of the SECOND cell of
run_visual.py, with one readout per semantic class:
  - Activations: the native-neuron differences |H_B - H_A| (Eq. (5)) of the
    U = 4096 MLP hidden units at the operating block of run_visual.BACKBONES
    (0-based block 23 for DINOv3-L and DINOv2-L, block 18 for CLIP-L; layers
    24, 24 and 19 in the paper), on the 32 x 32 token grid. The caches of
    run_visual.py are reused; a missing cache is built with
    run_visual.extract_cell. The calibration pool is 150 training pairs
    (items_second_cal) and the test split is the full official test set of
    1694 pairs (items_second_test).
  - Labels: the target mask of class c is (GT_T1 == c) | (GT_T2 == c) for the
    six semantic classes, converted to 32 x 32 token labels and 256 x 256
    pixel labels with the transform of run_visual.load_mask (second_data.py).
  - Resamples: the ten calibration resamples of run_visual.py ("fixedtest"):
    resample s draws half of the calibration pool with default_rng(s); the
    test split is fixed.
For each resample and class the script
  1. ranks the neurons by differential selectivity (DS, Eq. (6)) on the
     calibration tokens with that class's token labels;
  2. sets the neuron budget K* (Eq. (7));
  3. computes the l2 readout over the K* neurons (Eq. (8)) on the calibration
     and test tokens;
  4. upsamples the scores bilinearly to 256 x 256 (Eq. (9)), fits the global
     threshold tau* on calibration pixels (Eq. (10)) and scores the test mask
     (Eq. (11)): pixel F1, IoU, precision, recall and AUROC.
Each class thus has its own neuron set, K* and tau*. Macro F1 and macro IoU
of a resample are the unweighted means over the six classes, so every class
contributes equally. A class with fewer than 10 target tokens in the
calibration half of a resample, or with no pixel metrics from
run_visual.pixel_pack, stops the run with an error. The output holds the
metrics of every class and resample and the mean and std over resamples.

The binary union row of Table 1 is the SECOND cell of run_visual.py.

Outputs, under $DIFFNEURON_ROOT/results/sota/second_semantic:
  cache/SECOND_<split>_labels.npz   class token labels y [6, items, 1024] and pixel
                                    labels ypix [6, items, 256, 256]; split in {cal, test}
  eval/<backbone>.json              K*, selected neurons and pixel metrics of every class
                                    and resample; macro F1/IoU of every resample; mean
                                    and std over resamples
  summary.csv                       class means over resamples; macro mean and std

Finished backbones are skipped, so an interrupted run resumes.

Usage:
  DIFFNEURON_ROOT=/path/to/root python sota/second_semantic/run_second.py
  DIFFNEURON_ROOT=/path/to/root python sota/second_semantic/run_second.py --backbones dinov3l dinov2l
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "main"))
import run_visual as R  # noqa: E402
import second_data as sd  # noqa: E402

OUT = f"{R.ROOT}/results/sota/second_semantic"
SECOND = next(d for d in R.DATASETS if d["name"] == "SECOND")
PIX_KEYS = ["pix_f1", "pix_iou", "pix_precision", "pix_recall", "pix_auroc"]
MIN_TARGET = 10                # fewest calibration target tokens of a class


def load_cache(spec, split):
    """(meta, number of items) of one run_visual SECOND cache."""
    tag = f"{R.OUT}/cache/SECOND_{spec['key']}_{split}"
    meta = np.load(f"{tag}_meta.npz")
    return tag, meta, int(meta["n"])


def load_labels(split, items_fn, meta):
    """Class labels of one split, aligned with the rows of the activation cache.

    The labels follow items_fn() in order, which is the order of extraction.
    An item that failed during extraction would shift the rows, so the item
    count must equal meta["n"].
    """
    its = list(items_fn())
    n = int(meta["n"])
    if len(its) != n:
        raise RuntimeError(
            f"SECOND {split}: {len(its)} items but {n} cached activation rows; an item "
            f"failed during extraction or the data changed, so class labels cannot be "
            f"aligned. Delete the SECOND {split} cache in {R.OUT}/cache and re-extract.")
    gids = [it["gid"] for it in its]
    _, ginv = np.unique(gids, return_inverse=True)
    if not np.array_equal(ginv, meta["gid"][:n]):
        raise RuntimeError(f"SECOND {split}: item groups differ from the cached groups")
    path = f"{OUT}/cache/SECOND_{split}_labels.npz"
    if not os.path.exists(path):
        os.makedirs(f"{OUT}/cache", exist_ok=True)
        y, ypix = sd.class_labels(its)
        np.savez_compressed(path, y=y, ypix=ypix, gid=np.array(gids),
                            classes=np.array(sd.CLASS_ORDER))
        R.log(f"    cached {path} ({n} items)")
    lab = np.load(path)
    if lab["gid"].tolist() != gids or lab["classes"].tolist() != sd.CLASS_ORDER:
        raise RuntimeError(f"{path} does not match the SECOND {split} items; delete it")
    return lab["y"], lab["ypix"]


def run_backbone(bb):
    """Run the calibration resamples of every class for one backbone and save their metrics."""
    os.makedirs(f"{OUT}/eval", exist_ok=True)
    jpath = f"{OUT}/eval/{bb}.json"
    if os.path.exists(jpath):
        R.log(f"  SECOND semantic/{bb}: {jpath} exists, skipped")
        return
    spec = next(s for s in R.BACKBONES if s["key"] == bb)
    if not all(os.path.exists(f"{R.OUT}/cache/SECOND_{bb}_{sp}_meta.npz")
               for sp in ("cal", "test")):
        R.extract_cell(SECOND, spec)
    tagC, mC, nC = load_cache(spec, "cal")
    tagT, mT, nT = load_cache(spec, "test")
    H = int(mT["H"])
    DC_all = np.array(np.load(f"{tagC}_dz.npy", mmap_mode="r")[:nC])
    DT = np.load(f"{tagT}_dz.npy", mmap_mode="r")[:nT]
    GC = mC["gid"][:nC]
    YC, YPC = load_labels("cal", R.items_second_cal, mC)
    YT, YPT = load_labels("test", R.items_second_test, mT)
    R.log(f"SECOND semantic/{bb}: calibration pool {nC} pairs, test {nT} pairs, U = {H}")

    # ---- calibration of every resample and class: DS ranking, K*, calibration scores
    seeds, cfgs = [], []
    for seed in range(R.SEEDS):
        rng = np.random.default_rng(seed)
        # Half of the calibration groups; the test split is fixed.
        gs = np.unique(GC)
        pick = rng.choice(gs, max(2, len(gs) // 2), replace=False)
        ci = np.where(np.isin(GC, pick))[0]
        dc = DC_all[ci].reshape(-1, H).astype(np.float32)
        S = {"seed": seed, "n_cal": int(len(ci)), "classes": {}}
        for c, cls in enumerate(sd.CLASS_ORDER):
            yc = YC[c][ci].reshape(-1)
            if yc.sum() < MIN_TARGET:
                raise RuntimeError(f"seed {seed}, class {cls}: {int(yc.sum())} calibration "
                                   f"target tokens; the macro mean needs all six classes")
            fg = dc[yc == 1].mean(0); bg = dc[yc == 0].mean(0)
            # Rank by [S_u]_+ in decreasing order (Eq. (6)).
            order = np.argsort(np.maximum(R.ds_score(fg, bg), 0))[::-1].copy()
            K = R.kstar_select(dc, yc, order)
            sel = order[:K]
            S["classes"][cls] = {"n_target_tokens": int(yc.sum()),
                                 "kstar": int(K), "sel": sel.tolist()}
            cfgs.append(dict(seed=seed, c=c, cls=cls, sel=sel, ci=ci,
                             cs=np.linalg.norm(dc[:, sel], axis=1)))
        seeds.append(S)
        del dc
    R.log(f"    {len(cfgs)} class selections over {R.SEEDS} resamples")

    # ---- one chunked pass over the test store scores every selection, Eq. (8)
    acc = np.empty((len(cfgs), nT * R.NTOK), np.float32)
    for i0 in range(0, nT, R.CHUNK):
        i1 = min(i0 + R.CHUNK, nT)
        X = np.asarray(DT[i0:i1]).reshape(-1, H).astype(np.float32)
        X2 = X * X
        s_, e_ = i0 * R.NTOK, i1 * R.NTOK
        for j, cfg in enumerate(cfgs):
            acc[j, s_:e_] = np.sqrt(X2[:, cfg["sel"]].sum(1))
        del X, X2
    R.log(f"    SECOND semantic/{bb}: scoring pass done")

    # ---- pixel metrics of every selection, Eqs. (9)-(11)
    for j, cfg in enumerate(cfgs):
        rec = seeds[cfg["seed"]]["classes"][cfg["cls"]]
        m = R.pixel_pack(cfg["cs"], acc[j], YPC[cfg["c"]][cfg["ci"]], YPT[cfg["c"]])
        if not m:
            raise RuntimeError(f"seed {cfg['seed']}, class {cfg['cls']}: no pixel metrics")
        rec.update({k: m[k] for k in PIX_KEYS})
        R.log(f"    seed {cfg['seed']} {cfg['cls']:10s} K*={rec['kstar']:>4d} "
              f"F1 {m['pix_f1']:.4f} IoU {m['pix_iou']:.4f}")

    # ---- macro means over the six classes of every resample; mean and std over resamples
    for S in seeds:
        for key in ("f1", "iou"):
            S[f"macro_{key}"] = float(np.mean([S["classes"][cls][f"pix_{key}"]
                                               for cls in sd.CLASS_ORDER]))
    res = {"backbone": bb, "n_cal_pool": nC, "n_test": nT, "H": H,
           "classes": sd.CLASS_ORDER, "class_id": sd.CLASS_ID, "seeds": seeds}
    for key in ("f1", "iou"):
        v = [S[f"macro_{key}"] for S in seeds]
        res[f"macro_{key}_mean"] = float(np.mean(v)); res[f"macro_{key}_std"] = float(np.std(v))
    res["per_class"] = {}
    for cls in sd.CLASS_ORDER:
        rs = [S["classes"][cls] for S in seeds]
        pc = {"kstar_list": [r["kstar"] for r in rs]}
        for key in PIX_KEYS:
            pc[f"{key}_mean"] = float(np.mean([r[key] for r in rs]))
            pc[f"{key}_std"] = float(np.std([r[key] for r in rs]))
        res["per_class"][cls] = pc
    json.dump(res, open(jpath, "w"), indent=1)
    R.log(f"  macro F1 {res.get('macro_f1_mean', float('nan')):.4f} "
          f"+- {res.get('macro_f1_std', float('nan')):.4f}, macro IoU "
          f"{res.get('macro_iou_mean', float('nan')):.4f} -> {jpath}")


def summarize():
    """Write class means over resamples and the macro mean and std to summary.csv."""
    rows = ["backbone,metric," + ",".join(sd.CLASS_ORDER) + ",macro_mean,macro_std"]
    for spec in R.BACKBONES:
        p = f"{OUT}/eval/{spec['key']}.json"
        if not os.path.exists(p):
            continue
        r = json.load(open(p))
        for key in ("f1", "iou"):
            if f"macro_{key}_mean" not in r:
                continue
            vals = [r["per_class"][cls].get(f"pix_{key}_mean") for cls in sd.CLASS_ORDER]
            rows.append(f"{spec['key']},{key}," + ",".join("" if v is None else f"{v:.4f}"
                                                           for v in vals)
                        + f",{r[f'macro_{key}_mean']:.4f},{r[f'macro_{key}_std']:.4f}")
    open(f"{OUT}/summary.csv", "w").write("\n".join(rows) + "\n")
    for r in rows:
        print("  " + r, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backbones", nargs="+", default=["dinov3l"],
                   choices=[s["key"] for s in R.BACKBONES])
    args = p.parse_args()
    t0 = time.time()
    for bb in args.backbones:
        run_backbone(bb)
    summarize()
    R.log(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
