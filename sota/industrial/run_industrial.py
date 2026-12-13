"""DiffNeuron on MVTec-AD and VisA with four labeled anomalous images per category
(Section 4.2, Table 2).

The method is that of run_visual.py on the U = 4096 native neurons at the
input of the MLP down projection of the operating block. Backbones, operating
blocks and input sides come from run_visual.BACKBONES: 0-based blocks 23, 23
and 18 (layers 24, 24 and 19 in the paper) at input 512 for DINOv3-L and 448
for DINOv2-L and CLIP-L, which gives a 32 x 32 token grid. Table 2 uses
DINOv3-L; the other backbones are available with --backbones.

For every (dataset, category, backbone) the script
  1. forms the reference A as the per-token mean of the native activations H
     (Eq. (5)) over all normal training images of the category, and stores
     |H_B - A| for every test image B. Images are resized to the input side as
     in run_visual.py; token labels (32 x 32) and pixel labels (256 x 256) come
     from the anomaly masks (run_visual.load_mask). A test image is anomalous
     when its mask contains a target token.
  2. runs ten calibration resamples (seeds 0-9). Resample s, with
     rng = np.random.default_rng(s),
     - splits the test images of the category into a random 40% calibration
       split and a 60% evaluation split;
     - draws four anomalous images of the calibration split. All their tokens
       are the calibration tokens: target tokens (M = 1) from their masks,
       background tokens (M = 0) from the rest;
     - ranks the neurons by differential selectivity (DS, Eq. (6)), sets the
       neuron budget K* (Eq. (7)) and fits the global threshold tau* (Eq. (10))
       on the pixel scores of the four images;
     - scores the evaluation split with the l2 readout over the K* neurons
       (Eq. (8)), bilinearly upsampled to 256 x 256 (Eq. (9)), and computes
       pixel AUROC, and pixel F1 and IoU of the mask of Eq. (11).
The dataset score of a resample is the mean pixel AUROC over its categories
(Table 2); pixel F1 and IoU are averaged the same way.

Outputs, under $DIFFNEURON_ROOT/results/sota/industrial:
  cache/<dataset>_<category>_<backbone>_dz.npy    fp16 differences |H_B - A| [images, tokens, U]
  cache/<dataset>_<category>_<backbone>_meta.npz  token labels, pixel labels, has-anomaly
                                                  flags, image paths
  eval/<dataset>_<backbone>.json                  K*, selected neurons and pixel metrics of
                                                  every (category, resample); category means
                                                  of every resample; mean and std over resamples
  summary.csv                                     mean and std over resamples, and the
                                                  category-mean pixel AUROC of every resample

Extraction skips finished caches and evaluation skips finished JSON files, so
an interrupted run resumes.

Usage:
  DIFFNEURON_ROOT=/path/to/root python sota/industrial/run_industrial.py
  DIFFNEURON_ROOT=/path/to/root python sota/industrial/run_industrial.py --datasets visa
  DIFFNEURON_ROOT=/path/to/root python sota/industrial/run_industrial.py \\
      --backbones dinov3l dinov2l clipL
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "main"))
import ad_data as ad  # noqa: E402
import run_visual as R  # noqa: E402

OUT = f"{R.ROOT}/results/sota/industrial"
SPECS = {b["key"]: b for b in R.BACKBONES}
POOL_FRAC = 0.4                # calibration fraction of each category's test images
SHOTS = 4                      # labeled anomalous images per resample
METRICS = ("pix_auroc", "pix_f1", "pix_iou")


def cache_tag(ds, cat, spec):
    return f"{OUT}/cache/{ds}_{cat}_{spec['key']}"


# ------------------------------------------------------------------ extraction
def make_extractor(spec):
    """Return neur(path) -> native activations H [tokens, U] and a release function.

    Preprocessing and token handling are those of run_visual.extract_split.
    """
    model, block, fwd, (mean, std) = R.load_backbone(spec)
    store = {}
    R.down_proj(block.mlp).register_forward_pre_hook(
        lambda m, i: store.__setitem__("h", i[0].detach()))
    mn = torch.tensor(mean).view(3, 1, 1); sd_ = torch.tensor(std).view(3, 1, 1)

    @torch.no_grad()
    def neur(p):
        im = R.load_img(p, None).resize((spec["side"], spec["side"]), Image.BILINEAR)
        t = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255.0
        fwd(model, ((t - mn) / sd_).unsqueeze(0).to(R.DEV))
        h = store["h"]
        if h.dim() == 3:
            h = h.squeeze(0) if h.shape[0] == 1 else (h.squeeze(1) if h.shape[1] == 1 else h)
        return h[-R.NTOK:].float()          # drop class and register tokens

    def close():
        nonlocal model
        model = None                        # release the backbone before the next cell
        torch.cuda.empty_cache()
    return neur, close


def extract_category(ds, cat, spec, neur):
    """Store |H_B - A| of every test image of one category as an fp16 memmap plus a label file."""
    tag = cache_tag(ds, cat, spec)
    name = os.path.basename(tag)
    # Reference A: per-token mean of H over all normal training images,
    # accumulated in float32.
    refs = ad.normal_refs(ds, cat)
    A = None
    for p in refs:
        h = neur(p)
        A = h.clone() if A is None else A.add_(h)
    A /= len(refs)
    U = A.shape[1]
    its = ad.test_items(ds, cat)
    mm_arr = np.lib.format.open_memmap(f"{tag}_dz.npy", mode="w+", dtype=np.float16,
                                       shape=(len(its), R.NTOK, U))
    ys, pys, ha, imgs = [], [], [], []
    n = n_mismatch = 0
    for it in its:
        try:
            dz = (neur(it["img"]) - A).abs().half().cpu().numpy()
            tok, pix = R.load_mask(None if it["mask"] is None else str(it["mask"]), None)
            mm_arr[n] = dz
            ys.append(tok); pys.append(pix); ha.append(1 if tok.any() else 0)
            imgs.append(os.path.relpath(it["img"], ad.DATA).replace(os.sep, "/"))
            n_mismatch += int(ha[-1] != it["label"])
            n += 1
        except Exception as e:
            R.log(f"    item failed ({name}): {e}")
    mm_arr.flush()
    del mm_arr
    if n == 0:
        raise RuntimeError(f"{name}: no test images")
    # Rows after n are unused when an item failed; readers slice with meta["n"].
    np.savez_compressed(f"{tag}_meta.npz", n=n, H=U, n_ref=len(refs), y=np.stack(ys),
                        ypix=np.stack(pys), has_anom=np.array(ha, np.int8),
                        img=np.array(imgs))
    R.log(f"    cached {name}: {len(refs)} normal references, {n} test images "
          f"({sum(ha)} anomalous)")
    if n_mismatch:
        R.log(f"    {name}: {n_mismatch} images whose mask disagrees with the listed label")


def extract_dataset(ds, cats, spec):
    """Build the missing category caches of one (dataset, backbone)."""
    os.makedirs(f"{OUT}/cache", exist_ok=True)
    todo = [c for c in cats if not os.path.exists(f"{cache_tag(ds, c, spec)}_meta.npz")]
    if not todo:
        return
    neur, close = make_extractor(spec)
    try:
        for cat in todo:
            extract_category(ds, cat, spec, neur)
    finally:
        close()


# ---------------------------------------------------- resamples and metrics
def resample_split(ha, seed):
    """Calibration split, evaluation split and labeled images of one resample.

    ha: has-anomaly flag of every test image. Returns sorted index arrays.
    """
    rng = np.random.default_rng(seed)
    # Random 40% calibration split of the category's test images.
    perm = rng.permutation(len(ha))
    cal = np.sort(perm[:int(len(ha) * POOL_FRAC)])
    ev = np.setdiff1d(np.arange(len(ha)), cal)
    # SHOTS anomalous images of the calibration split.
    pos = cal[ha[cal] == 1]
    if len(pos) < SHOTS:
        raise RuntimeError(f"seed {seed}: {len(pos)} anomalous images in the calibration "
                           f"split, {SHOTS} needed")
    shots = np.sort(rng.choice(pos, SHOTS, replace=False))
    return cal, ev, shots


def l2_readout(X, sel):
    """Token scores: l2 norm of |H_B - A| over the selected neurons, Eq. (8)."""
    return np.linalg.norm(X[:, sel], axis=1)


def calibrate(DT, Y, shots):
    """DS ranking, K* and calibration token scores from all tokens of the labeled images."""
    U = DT.shape[2]
    dc = np.asarray(DT[shots]).reshape(-1, U).astype(np.float32)
    yc = Y[shots].reshape(-1)
    if len(yc) == 0 or yc.min() == yc.max():
        return None
    fg = dc[yc == 1].mean(0); bg = dc[yc == 0].mean(0)
    # Rank by [S_u]_+ in decreasing order (Eq. (6)).
    order = np.argsort(np.maximum(R.ds_score(fg, bg), 0))[::-1].copy()
    K = R.kstar_select(dc, yc, order)
    sel = order[:K]
    return dict(K=K, sel=sel, cs=l2_readout(dc, sel))


def eval_category(ds, cat, spec):
    """K*, selected neurons and pixel metrics of every resample for one category."""
    tag = cache_tag(ds, cat, spec)
    m = np.load(f"{tag}_meta.npz")
    n, U = int(m["n"]), int(m["H"])
    DT = np.load(f"{tag}_dz.npy", mmap_mode="r")[:n]
    Y, YP, HA, IMG = m["y"][:n], m["ypix"][:n], m["has_anom"][:n], m["img"][:n]

    plans = []
    for seed in range(R.SEEDS):
        cal, ev, shots = resample_split(HA, seed)
        c = calibrate(DT, Y, shots)
        if c is None:
            R.log(f"    {os.path.basename(tag)} seed {seed}: no target and background "
                  f"calibration tokens, skipped")
            continue
        plans.append(dict(seed=seed, cal=cal, ev=ev, shots=shots, **c))

    # One chunked pass over the test store scores every resample.
    scores = np.empty((len(plans), n * R.NTOK), np.float32)
    for i0 in range(0, n if plans else 0, R.CHUNK):
        i1 = min(i0 + R.CHUNK, n)
        X = np.asarray(DT[i0:i1]).reshape(-1, U).astype(np.float32)
        for si, p in enumerate(plans):
            scores[si, i0 * R.NTOK:i1 * R.NTOK] = l2_readout(X, p["sel"])
        del X

    out = dict(n_test=n, n_anom=int(HA.sum()), n_ref=int(m["n_ref"]), resamples=[])
    for si, p in enumerate(plans):
        cal, ev, shots = p["cal"], p["ev"], p["shots"]
        ts = scores[si].reshape(n, R.NTOK)[ev].reshape(-1)
        S = dict(seed=p["seed"], kstar=int(p["K"]),
                 n_cal=int(len(cal)), n_cal_anom=int(HA[cal].sum()),
                 n_eval=int(len(ev)), n_eval_anom=int(HA[ev].sum()),
                 shots=[str(IMG[i]) for i in shots])
        # Pixel AUROC, F1 and IoU on the evaluation split; tau* from the labeled images.
        S.update(R.pixel_pack(p["cs"], ts, YP[shots], YP[ev]))
        S["neurons"] = [int(u) for u in p["sel"]]
        out["resamples"].append(S)
    for k in METRICS:
        v = [S[k] for S in out["resamples"] if k in S]
        if v:
            out[f"{k}_mean"] = float(np.mean(v)); out[f"{k}_std"] = float(np.std(v))
    return out


def aggregate(per_cat):
    """Category means of every resample, then mean and std over resamples."""
    res = {"resamples": []}
    for seed in range(R.SEEDS):
        rows = [S for c in per_cat.values() for S in c["resamples"] if S["seed"] == seed]
        S = {"seed": seed, "n_categories": sum("pix_auroc" in r for r in rows)}
        for k in METRICS:
            v = [r[k] for r in rows if k in r]
            if v:
                S[k] = float(np.mean(v))
        if S["n_categories"]:
            res["resamples"].append(S)
    for k in METRICS:
        v = [S[k] for S in res["resamples"] if k in S]
        if v:
            res[f"{k}_mean"] = float(np.mean(v)); res[f"{k}_std"] = float(np.std(v))
    res["kstar_list"] = [S["kstar"] for c in per_cat.values() for S in c["resamples"]]
    return res


def eval_dataset(ds, cats, spec):
    """Evaluate every category of one (dataset, backbone) and save the JSON file."""
    os.makedirs(f"{OUT}/eval", exist_ok=True)
    jpath = f"{OUT}/eval/{ds}_{spec['key']}.json"
    if os.path.exists(jpath):
        return
    name = ad.DATASETS[ds]["name"]
    per_cat = {}
    for cat in cats:
        per_cat[cat] = eval_category(ds, cat, spec)
        R.log(f"    {name}/{cat}/{spec['key']}: pixel AUROC per resample "
              + " ".join(f"{S.get('pix_auroc', float('nan')):.4f}"
                         for S in per_cat[cat]["resamples"]))
    agg = aggregate(per_cat)
    for S in agg["resamples"]:
        if S["n_categories"] < len(cats):
            R.log(f"    {name}/{spec['key']} seed {S['seed']}: mean over "
                  f"{S['n_categories']} of {len(cats)} categories")
    res = dict(dataset=ds, backbone=spec["key"], layer=spec["layer"], side=spec["side"],
               pool_frac=POOL_FRAC, shots=SHOTS, categories=list(cats), **agg,
               per_category=per_cat)
    json.dump(res, open(jpath, "w"), indent=1)
    R.log(f"  {name}/{spec['key']}: category-mean pixel AUROC per resample "
          + " ".join(f"{S['pix_auroc']:.4f}" for S in agg["resamples"] if "pix_auroc" in S)
          + f"  mean {agg.get('pix_auroc_mean', float('nan')):.4f} "
          f"std {agg.get('pix_auroc_std', float('nan')):.4f} -> {jpath}")


def summarize():
    """Write mean and std over resamples of every (dataset, backbone) to summary.csv."""
    rows = ["dataset,backbone,n_categories,pix_auroc_mean,pix_auroc_std,pix_f1_mean,"
            "pix_f1_std,pix_iou_mean,pix_iou_std,kstar_median,"
            + ",".join(f"pix_auroc_seed{s}" for s in range(R.SEEDS))]
    for ds in ad.DATASETS:
        for spec in R.BACKBONES:
            p = f"{OUT}/eval/{ds}_{spec['key']}.json"
            if not os.path.exists(p):
                continue
            r = json.load(open(p))
            if not r["resamples"]:
                continue

            def g(k):
                return f"{r[k]:.4f}" if k in r else ""
            per_seed = {S["seed"]: S for S in r["resamples"]}
            rows.append(f"{ds},{spec['key']},{len(r['categories'])},"
                        + ",".join(g(f"{k}_{s}") for k in METRICS for s in ("mean", "std"))
                        + f",{int(np.median(r['kstar_list']))},"
                        + ",".join(f"{per_seed[s]['pix_auroc']:.4f}"
                                   if "pix_auroc" in per_seed.get(s, {}) else ""
                                   for s in range(R.SEEDS)))
    os.makedirs(OUT, exist_ok=True)
    open(f"{OUT}/summary.csv", "w").write("\n".join(rows) + "\n")
    for r in rows:
        print("  " + r, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(ad.DATASETS), choices=list(ad.DATASETS))
    ap.add_argument("--backbones", nargs="+", default=["dinov3l"], choices=list(SPECS))
    args = ap.parse_args()
    t0 = time.time()
    R.log(f"start: {args.datasets} x {args.backbones} x {R.SEEDS} resamples")
    for key in args.backbones:
        spec = SPECS[key]
        for ds in args.datasets:
            tag = f"{ad.DATASETS[ds]['name']}/{key}"
            try:
                cats = ad.list_categories(ds)
                for stage, fn in (("extract", extract_dataset), ("eval", eval_dataset)):
                    t = time.time()
                    fn(ds, cats, spec)
                    R.log(f"  [{tag}] {stage} ok ({time.time()-t:.0f}s)")
            except Exception as e:
                R.log(f"  [{tag}] failed: {e}")
                traceback.print_exc()
    summarize()
    R.log(f"done in {(time.time()-t0)/3600:.1f} h")


if __name__ == "__main__":
    main()
