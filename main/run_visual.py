"""DiffNeuron on the 12 visual datasets with three frozen backbones (Section 4).

For every (dataset, backbone) cell the script
  1. extracts the native-neuron activation differences |H_B - H_A| at the
     operating layer for the calibration and test splits (Eq. (5)), and
  2. runs ten calibration resamples. Each resample ranks the neurons by
     differential selectivity (DS, Eq. (6)), sets the neuron budget K*
     (Eq. (7)), fits the global threshold tau* (Eq. (10)) and evaluates the
     l2 readout (Eqs. (8)-(11)) on the test split.

Results of every resample are saved. They are used for Table 1 (binary CD),
Table 2 (Brain MRI, Liver CT, Retina OCT, ShanghaiTech), Table 3 (pretrained
rows), Table 4 (selection controls), Table 5 (spatial specificity) and Fig. 9
(neuron budget). The caches are reused by the scripts for Figs. 4-7.

Outputs, under $DIFFNEURON_ROOT/results/main:
  cache/<dataset>_<backbone>_<split>_dz.npy    fp16 differences [items, tokens, U]
  cache/<dataset>_<backbone>_<split>_meta.npz  token labels, pixel labels, groups
  eval/<dataset>_<backbone>.json               metrics of every resample
  summary.csv                                  mean and std over resamples

Extraction and evaluation skip finished cells, so an interrupted run resumes.

Usage:
  DIFFNEURON_ROOT=/path/to/root python main/run_visual.py
"""
from __future__ import annotations

import csv as csvmod
import glob
import json
import os
import time
import traceback

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.utils.extmath import randomized_svd

ROOT = os.environ.get("DIFFNEURON_ROOT", os.path.abspath("."))
DATA = f"{ROOT}/data"
OUT = f"{ROOT}/results/main"
os.environ.setdefault("TORCH_HOME", f"{ROOT}/cache/torch_hub")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

D = 1024                       # block output width
GRID = 32                      # 32 x 32 token grid
NTOK = GRID * GRID
PIX = 256                      # evaluation grid for pixel scores
SEEDS = 10                     # calibration resamples
EPS = 1e-6                     # epsilon in Eqs. (1)-(3)
DELTA_K = 0.005                # budget tolerance delta_K in Eq. (7)
# Candidate neuron budgets K (Section 4.1).
KGRID = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512, 1024, 2048, 4096]
CHUNK = 48                     # test items per scoring chunk
IN_MEAN = (0.485, 0.456, 0.406); IN_STD = (0.229, 0.224, 0.225)
CL_MEAN = (0.48145466, 0.4578275, 0.40821073); CL_STD = (0.26862954, 0.26130258, 0.27577711)

# Operating layers are 0-based block indices: 23, 23 and 18 are layers 24, 24
# and 19 in the paper, which numbers layers from 1.
BACKBONES = [
    dict(key="dinov3l", kind="dino", entry="dinov3_vitl16", side=512, layer=23,
         repo=os.environ.get("DINOV3_REPO", f"{ROOT}/models/dinov3")),
    dict(key="dinov2l", kind="dino", entry="dinov2_vitl14", side=448, layer=23,
         repo=os.environ.get("DINOV2_REPO", f"{ROOT}/models/dinov2")),
    dict(key="clipL", kind="clip", side=448, layer=18),
]

MVTEC_CATS = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut",
              "leather", "metal_nut", "pill", "screw", "tile", "toothbrush",
              "transistor", "wood", "zipper"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def item(a, b, m, pair, gid, crop=None):
    """One input pair: reference a, observation b, mask m, group id gid.

    pair=True means a and b are a CD image pair; pair=False means a is a
    normal reference shared by many observations (AD). crop=(x0, y0, size)
    selects one tile.
    """
    return dict(a=a, b=b, m=m, pair=pair, gid=gid, crop=crop)


# ----------------------------------------------------------------- CD loaders
def _cd_pairs(r, ext, stems, tile):
    """Yield image pairs; tile=True splits each 1024 px image into four 512 px tiles."""
    for s in stems:
        base = os.path.splitext(s)[0]
        mm = glob.glob(f"{r}/label/{base}.*")
        m = mm[0] if mm else None
        if tile:
            for cx in (0, 512):
                for cy in (0, 512):
                    yield item(f"{r}/A/{s}", f"{r}/B/{s}", m, True, base, (cx, cy, 512))
        else:
            yield item(f"{r}/A/{s}", f"{r}/B/{s}", m, True, base)


def _stems(rootA, ext, cap=None):
    """Sorted file names, optionally capped by a fixed random subset."""
    st = sorted(os.path.basename(p) for p in glob.glob(f"{rootA}/*.{ext}"))
    if cap and len(st) > cap:
        st = list(np.random.default_rng(0).choice(st, cap, replace=False))
    return st


def cd_official(name, root, ext, tile, cal_cap):
    """CD dataset with an official split: calibrate on val (or train), test on test."""
    calr, tstr = f"{root}/val", f"{root}/test"
    if not os.path.isdir(f"{calr}/A"):
        calr = f"{root}/train"
    return dict(
        name=name, fam="CD", protocol="fixedtest",
        cal_items=lambda: _cd_pairs(calr, ext, _stems(f"{calr}/A", ext, cal_cap), tile),
        test_items=lambda: _cd_pairs(tstr, ext, _stems(f"{tstr}/A", ext), tile))


def items_tsunami():
    r = f"{DATA}/PCD_TSUNAMI/TSUNAMI"
    for s in _stems(f"{r}/t0", "jpg"):
        base = os.path.splitext(s)[0]
        mm = glob.glob(f"{r}/mask/{base}.*")
        yield item(f"{r}/t0/{s}", f"{r}/t1/{s}", mm[0] if mm else None, True, base)


def items_vlcmu_cal():
    r = f"{DATA}/VL-CMU-CD/VL-CMU-CD-binary255/train"
    for s in _stems(f"{r}/t0", "png", 150):
        yield item(f"{r}/t0/{s}", f"{r}/t1/{s}", f"{r}/mask/{s}", True, os.path.splitext(s)[0])


def items_vlcmu_test():
    r = f"{DATA}/VL-CMU-CD/VL-CMU-CD-binary255/test"
    for s in _stems(f"{r}/t0", "png"):
        yield item(f"{r}/t0/{s}", f"{r}/t1/{s}", f"{r}/mask/{s}", True, os.path.splitext(s)[0])


def items_second_cal():
    r = f"{DATA}/SECOND/train"
    for s in _stems(f"{r}/T1", "png", 150):
        yield item(f"{r}/T1/{s}", f"{r}/T2/{s}", f"{r}/GT_CD/{s}", True,
                   os.path.splitext(s)[0])


def items_second_test():
    r = f"{DATA}/SECOND/test"
    for s in _stems(f"{r}/T1", "png"):
        yield item(f"{r}/T1/{s}", f"{r}/T2/{s}", f"{r}/GT_CD/{s}", True,
                   os.path.splitext(s)[0])


# ----------------------------------------------------------------- AD loaders
def items_mvtec():
    """MVTec-AD test images; the reference is a normal training image of the category."""
    for c in MVTEC_CATS:
        r = f"{DATA}/MVTec-AD/{c}"
        refs = sorted(glob.glob(f"{r}/train/good/*.png"))
        if not refs:
            continue
        for dd in sorted(os.listdir(f"{r}/test")):
            for t in sorted(glob.glob(f"{r}/test/{dd}/*.png")):
                m = (None if dd == "good" else
                     f"{r}/ground_truth/{dd}/{os.path.basename(t)[:-4]}_mask.png")
                yield item(refs[0], t, m, False, f"{c}_{dd}_{os.path.basename(t)}")


def items_visa():
    """VisA test rows of split_csv/1cls.csv; the reference is a normal training image."""
    base = f"{DATA}/VisA"
    refs = {}
    rows = list(csvmod.DictReader(open(f"{base}/split_csv/1cls.csv")))
    for row in rows:
        if row["split"] == "train" and row["label"] == "normal":
            refs.setdefault(row["object"], f"{base}/{row['image']}")
    for row in rows:
        if row["split"] != "test":
            continue
        obj = row["object"]
        if obj not in refs:
            continue
        m = f"{base}/{row['mask']}" if row.get("mask") else None
        yield item(refs[obj], f"{base}/{row['image']}", m, False,
                   f"{obj}_{os.path.basename(row['image'])}")


def _bmad(root, cap):
    """BMAD subset (Brain MRI, Liver CT, Retina OCT); reference is a normal training image."""
    rng = np.random.default_rng(0)

    def ig(d):
        return sorted(glob.glob(f"{d}/img/*.png") or glob.glob(f"{d}/*.png"))
    refs = ig(f"{root}/train/good")
    if not refs:
        return
    ug = f"{root}/test/Ungood" if os.path.isdir(f"{root}/test/Ungood") else f"{root}/test/ungood"
    anom = [(t, t.replace("/img/", "/label/")) for t in ig(ug)]
    good = [(t, None) for t in ig(f"{root}/test/good")]
    allit = anom + good
    if cap and len(allit) > cap:
        allit = [allit[i] for i in rng.choice(len(allit), cap, replace=False)]
    for t, m in allit:
        yield item(refs[0], t, m, False, os.path.basename(t))


def items_shtech():
    """ShanghaiTech frames; the reference is a normal frame from the same clip."""
    rng = np.random.default_rng(0)
    fr = f"{DATA}/shanghaitech/testing/frames"
    pm = f"{DATA}/shanghaitech/testing/test_pixel_mask"
    for c in sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{pm}/*.npy"))[:12]:
        frames = sorted(glob.glob(f"{fr}/{c}/*.jpg"))
        if not frames:
            continue
        M = np.load(f"{pm}/{c}.npy")
        T = min(len(frames), M.shape[0])
        anom_t = [t for t in range(T) if M[t].sum() > 0]
        norm_t = [t for t in range(T) if M[t].sum() == 0]
        if not norm_t:
            continue
        ref = frames[norm_t[0]]
        sel = ([anom_t[i] for i in rng.choice(len(anom_t), min(6, len(anom_t)), replace=False)]
               if anom_t else [])
        sel += [norm_t[i] for i in rng.choice(len(norm_t), min(2, max(0, len(norm_t) - 1)),
                                              replace=False)]
        for t in sel:
            yield item(ref, frames[t], ("NPY", f"{pm}/{c}.npy", t), False, f"{c}_{t}")


# protocol "fixedtest": released calibration split, full official test split;
#   each resample draws half of the calibration pool.
# protocol "pool": no calibration split; each resample divides the groups into
#   a calibration fraction pool_frac (stratified for AD) and evaluates on the rest.
DATASETS = [
    cd_official("LEVIR", f"{DATA}/LEVIR-CD", "png", True, None),
    cd_official("WHU", f"{DATA}/WHU-CD", "tif", False, None),
    cd_official("S2Looking", f"{DATA}/S2Looking", "tif", True, 200),
    dict(name="SECOND", fam="CD", protocol="fixedtest",
         cal_items=items_second_cal, test_items=items_second_test),
    dict(name="TSUNAMI", fam="CD", protocol="pool", pool_frac=0.5,
         test_items=items_tsunami),
    dict(name="VL-CMU", fam="CD", protocol="fixedtest",
         cal_items=items_vlcmu_cal, test_items=items_vlcmu_test),
    dict(name="MVTec", fam="AD", protocol="pool", pool_frac=0.4, test_items=items_mvtec),
    dict(name="VisA", fam="AD", protocol="pool", pool_frac=0.4, test_items=items_visa),
    dict(name="Brain", fam="AD", protocol="pool", pool_frac=0.4,
         test_items=lambda: _bmad(f"{DATA}/Brain", 1500)),
    dict(name="Liver", fam="AD", protocol="pool", pool_frac=0.4,
         test_items=lambda: _bmad(f"{DATA}/Liver", 1500)),
    dict(name="Retina", fam="AD", protocol="pool", pool_frac=0.4,
         test_items=lambda: _bmad(f"{DATA}/Retina_RESC", 1500)),
    dict(name="SHTech", fam="AD", protocol="pool", pool_frac=0.4, test_items=items_shtech),
]


# ------------------------------------------------------------------ extraction
def down_proj(mlp):
    """The MLP down projection; its input holds the U native neurons."""
    return [m for _, m in mlp.named_modules()
            if isinstance(m, nn.Linear) and m.out_features == D][-1]


def load_backbone(spec):
    """Return (model, operating block, forward function, normalization)."""
    if spec["kind"] == "clip":
        import open_clip
        m, _, _ = open_clip.create_model_and_transforms(
            "ViT-L-14-quickgelu", pretrained="openai", force_image_size=spec["side"],
            cache_dir=f"{ROOT}/cache/clip")
        m = m.to(DEV).eval()
        return m, m.visual.transformer.resblocks[spec["layer"]], \
            (lambda mm, x: mm.encode_image(x)), (CL_MEAN, CL_STD)
    if spec["kind"] == "timm":
        # Randomly initialized timm ViT-L/16 (Table 3).
        import timm
        torch.manual_seed(spec.get("init_seed", 0))
        torch.cuda.manual_seed_all(spec.get("init_seed", 0))
        m = timm.create_model(spec["entry"], pretrained=False,
                              img_size=spec["side"], num_classes=0).to(DEV).eval()
        return m, m.blocks[spec["layer"]], \
            (lambda mm, x: mm.forward_features(x)), (IN_MEAN, IN_STD)
    if not spec.get("pretrained", True):
        # Randomly initialized DINOv3-L (Table 3).
        torch.manual_seed(spec.get("init_seed", 0))
        torch.cuda.manual_seed_all(spec.get("init_seed", 0))
        m = torch.hub.load(spec["repo"], spec["entry"], source="local",
                           pretrained=False).to(DEV).eval()
    else:
        m = torch.hub.load(spec["repo"], spec["entry"], source="local").to(DEV).eval()
    return m, m.blocks[spec["layer"]], \
        (lambda mm, x: mm.get_intermediate_layers(x, n=[spec["layer"]])), (IN_MEAN, IN_STD)


def load_img(p, crop):
    im = Image.open(p).convert("RGB")
    if crop is not None:
        x0, y0, sz = crop
        im = im.crop((x0, y0, x0 + sz, y0 + sz))
    return im


def load_mask(m, crop):
    """Token labels on the 32 x 32 grid and pixel labels on the 256 x 256 grid.

    Both grids take the maximum of the mask within each block.
    """
    if m is None:
        return np.zeros(NTOK, np.int8), np.zeros((PIX, PIX), np.uint8)
    if isinstance(m, tuple) and m[0] == "NPY":
        arr = (np.load(m[1])[m[2]] > 0).astype(np.uint8) * 255
        im = Image.fromarray(arr)
    else:
        if not os.path.exists(m):
            return np.zeros(NTOK, np.int8), np.zeros((PIX, PIX), np.uint8)
        im = Image.open(m).convert("L")
    if crop is not None:
        x0, y0, sz = crop
        im = im.crop((x0, y0, x0 + sz, y0 + sz))
    a = np.asarray(im.resize((PIX * 2, PIX * 2), Image.NEAREST)) > 0
    pix = a.reshape(PIX, 2, PIX, 2).max(axis=(1, 3)).astype(np.uint8)
    b = np.asarray(im.resize((GRID * 8, GRID * 8), Image.NEAREST)) > 0
    tok = b.reshape(GRID, 8, GRID, 8).max(axis=(1, 3)).reshape(-1).astype(np.int8)
    return tok, pix


def extract_split(ds, spec, split, items_fn):
    """Store |H_B - H_A| of one split as an fp16 memmap plus a label file."""
    os.makedirs(f"{OUT}/cache", exist_ok=True)
    tag = f"{ds['name']}_{spec['key']}_{split}"
    npy = f"{OUT}/cache/{tag}_dz.npy"
    meta = f"{OUT}/cache/{tag}_meta.npz"
    if os.path.exists(meta):
        return
    model, block, fwd, (mean, std) = load_backbone(spec)
    store = {}
    down_proj(block.mlp).register_forward_pre_hook(
        lambda m, i: store.__setitem__("h", i[0].detach()))

    @torch.no_grad()
    def neur(p, crop):
        """Native activations H [tokens, U] of one image at the operating layer."""
        im = load_img(p, crop).resize((spec["side"], spec["side"]), Image.BILINEAR)
        t = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255.0
        mn = torch.tensor(mean).view(3, 1, 1); sd_ = torch.tensor(std).view(3, 1, 1)
        fwd(model, ((t - mn) / sd_).unsqueeze(0).to(DEV))
        h = store["h"]
        if h.dim() == 3:
            h = h.squeeze(0) if h.shape[0] == 1 else (h.squeeze(1) if h.shape[1] == 1 else h)
        return h[-NTOK:].float()          # drop class and register tokens

    its = list(items_fn())
    H = None
    mm_arr = None
    ys, pys, ha, gids = [], [], [], []
    ref_cache = {}
    n = 0
    for it in its:
        try:
            key = (it["a"], it["crop"])
            if it["pair"]:
                za = neur(it["a"], it["crop"])
            else:
                # AD references are shared, so their activations are cached.
                if key not in ref_cache:
                    if len(ref_cache) > 40:
                        ref_cache.clear()
                    ref_cache[key] = neur(it["a"], it["crop"])
                za = ref_cache[key]
            zb = neur(it["b"], it["crop"])
            dz = (zb - za).abs().half().cpu().numpy()
            if mm_arr is None:
                H = dz.shape[1]
                mm_arr = np.lib.format.open_memmap(
                    npy, mode="w+", dtype=np.float16, shape=(len(its), NTOK, H))
            mm_arr[n] = dz
            tok, pix = load_mask(it["m"], it["crop"])
            ys.append(tok); pys.append(pix); ha.append(1 if tok.any() else 0)
            gids.append(it["gid"]); n += 1
            if n % 200 == 0:
                log(f"    {tag}: {n}/{len(its)}")
        except Exception as e:
            log(f"    item failed ({tag}): {e}")
    model = None                          # release the backbone before the next cell
    torch.cuda.empty_cache()
    if n < 8:
        raise RuntimeError(f"{tag}: only {n} items")
    mm_arr.flush()
    # Rows after n are unused when an item failed; readers slice with meta["n"].
    _, ginv = np.unique(gids, return_inverse=True)
    np.savez_compressed(meta, n=n, H=H, y=np.stack(ys), ypix=np.stack(pys),
                        has_anom=np.array(ha, np.int8), gid=ginv.astype(np.int32))
    log(f"    cached {tag} ({n} items)")


def extract_cell(ds, spec):
    if ds["protocol"] == "fixedtest":
        extract_split(ds, spec, "cal", ds["cal_items"])
    extract_split(ds, spec, "test", ds["test_items"])


# ------------------------------------------------------- selection and metrics
def ds_score(fg, bg):
    """Differential selectivity of every neuron, Eq. (3)/(6).

    fg and bg are the mean activation differences over target (M = 1) and
    background (M = 0) calibration tokens, Eqs. (1)-(2).
    """
    return (fg - bg) / (fg + bg + EPS)


def kstar_select(dcal32, yc, order):
    """Neuron budget K*, Eq. (7): the smallest K whose calibration token AUROC
    is within DELTA_K of the best over KGRID. Uses at most 300k tokens."""
    n = len(yc)
    if n > 300_000:
        ii = np.random.default_rng(7).choice(n, 300_000, replace=False)
        dcal32, yc = dcal32[ii], yc[ii]
    csq = np.cumsum(np.square(dcal32[:, order]), axis=1)
    scores = {}
    for k in [k for k in KGRID if k <= dcal32.shape[1]]:
        scores[k] = roc_auc_score(yc, np.sqrt(csq[:, k - 1]))
    del csq
    mx = max(scores.values())
    return min(k for k, v in scores.items() if v >= (1 - DELTA_K) * mx)


def f1_pack(cs, yc, ts, yt):
    """Fit tau* on calibration scores, Eq. (10), then score the test mask, Eq. (11).

    Candidate thresholds are 80 quantiles of the calibration scores in [0.5, 0.999].
    """
    ths = np.quantile(cs, np.linspace(0.5, 0.999, 80))
    tau = ths[int(np.argmax([f1_score(yc, cs > t, zero_division=0) for t in ths]))]
    pred = ts > tau
    tp = (pred & (yt == 1)).sum(); fp = (pred & (yt == 0)).sum(); fn = (~pred & (yt == 1)).sum()
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return dict(f1=float(2 * prec * rec / max(prec + rec, 1e-9)),
                iou=float(tp / max(tp + fp + fn, 1)),
                precision=float(prec), recall=float(rec))


def token_pack(cs, yc, ts, yt, img_ids=None, ha=None):
    """Token AUROC, AP and F1; image/frame AUROC from the maximum token score."""
    out = dict(auroc=float(roc_auc_score(yt, ts)),
               ap=float(average_precision_score(yt, ts)))
    out.update(f1_pack(cs, yc, ts, yt))
    if img_ids is not None and ha is not None:
        uu = np.unique(img_ids)
        lab = np.array([ha[img_ids == i][0] for i in uu])
        if len(np.unique(lab)) == 2:
            simg = np.array([ts[img_ids == i].max() for i in uu])
            out["img_auroc"] = float(roc_auc_score(lab, simg))
    return out


def pixel_pack(cs_tok, ts_tok, ypc, ypt):
    """Pixel AUROC, F1 and IoU after bilinear upsampling to 256 x 256, Eq. (9)."""
    def up(v):
        t = torch.from_numpy(v.reshape(-1, 1, GRID, GRID))
        return Fnn.interpolate(t, size=(PIX, PIX), mode="bilinear",
                               align_corners=False).numpy().reshape(-1)
    csp, tsp = up(cs_tok), up(ts_tok)
    yc = (ypc.reshape(-1) > 0).astype(np.int8); yt = (ypt.reshape(-1) > 0).astype(np.int8)
    if yt.sum() < 10 or yc.sum() < 10:
        return {}
    out = dict(pix_auroc=float(roc_auc_score(yt, tsp)))
    out.update({f"pix_{k}": v for k, v in f1_pack(csp, yc, tsp, yt).items()})
    return out


# Selection controls of Table 4. Each keeps K* units.
#   target_mean       rank by the target mean
#   gap               rank by the target-background gap
#   unsigned_ds       rank by |DS|
#   energy            rank by the mean response over all calibration tokens
#   variance          rank by the variance of the response
#   random            random subset
#   variance_matched  for each selected unit, the unselected unit of closest variance
#   pca               project centered responses onto the top-K* principal axes
#   full              all U neurons
def eval_cell(ds, spec):
    """Run the calibration resamples of one cell and save their metrics."""
    os.makedirs(f"{OUT}/eval", exist_ok=True)
    jpath = f"{OUT}/eval/{ds['name']}_{spec['key']}.json"
    if os.path.exists(jpath):
        return
    tagT = f"{ds['name']}_{spec['key']}_test"
    mT = np.load(f"{OUT}/cache/{tagT}_meta.npz")
    nT, H = int(mT["n"]), int(mT["H"])
    DT = np.load(f"{OUT}/cache/{tagT}_dz.npy", mmap_mode="r")[:nT]
    YT, YPT, HAT, GT_ = mT["y"][:nT], mT["ypix"][:nT], mT["has_anom"][:nT], mT["gid"][:nT]

    if ds["protocol"] == "fixedtest":
        tagC = f"{ds['name']}_{spec['key']}_cal"
        mC = np.load(f"{OUT}/cache/{tagC}_meta.npz")
        nC = int(mC["n"])
        DC_all = np.array(np.load(f"{OUT}/cache/{tagC}_dz.npy", mmap_mode="r")[:nC])
        YC_all, GC = mC["y"][:nC], mC["gid"][:nC]
    res = {"n_test": nT, "H": H, "fam": ds["fam"], "protocol": ds["protocol"], "seeds": []}

    # ---- calibration of every resample: ranking, K*, controls
    seeds_cfg = []
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        if ds["protocol"] == "fixedtest":
            # Half of the calibration groups; the test split is fixed.
            gs = np.unique(GC)
            pick = rng.choice(gs, max(2, len(gs) // 2), replace=False)
            ci = np.where(np.isin(GC, pick))[0]
            cal_dz, cal_y = DC_all[ci], YC_all[ci]
            tst_idx = np.arange(nT)
        else:
            # Disjoint calibration and evaluation groups, stratified by label.
            gs = np.unique(GT_)
            gha = np.array([HAT[GT_ == g].max() for g in gs])
            pos = rng.permutation(gs[gha == 1]); neg = rng.permutation(gs[gha == 0])
            npos = max(1, int(len(pos) * ds["pool_frac"]))
            nneg = max(1, int(len(neg) * ds["pool_frac"]))
            gcal = set(np.concatenate([pos[:npos], neg[:nneg]]).tolist())
            ci = np.array([i for i in range(nT) if GT_[i] in gcal])
            tst_idx = np.array([i for i in range(nT) if GT_[i] not in gcal])
            cal_dz = np.array(DT[ci]); cal_y = YT[ci]
        dc = cal_dz.reshape(-1, H).astype(np.float32)
        yc = cal_y.reshape(-1)
        if yc.sum() < 10:
            continue
        fg = dc[yc == 1].mean(0); bg = dc[yc == 0].mean(0)
        ds_u = ds_score(fg, bg)
        # Rank by [S_u]_+ in decreasing order (Eq. (6)).
        order = np.argsort(np.maximum(ds_u, 0))[::-1].copy()
        K = kstar_select(dc, yc, order)
        sel = order[:K]
        var = dc.var(0)
        ranks = {"target_mean": np.argsort(fg)[::-1][:K],
                 "gap": np.argsort(fg - bg)[::-1][:K],
                 "unsigned_ds": np.argsort(np.abs(ds_u))[::-1][:K],
                 "energy": np.argsort(dc.mean(0))[::-1][:K],
                 "variance": np.argsort(var)[::-1][:K],
                 "random": np.random.default_rng(1000 + seed).choice(H, K, replace=False)}
        pool = np.setdiff1d(np.arange(H), sel)
        used = np.zeros(len(pool), bool); vm = []
        for c in sel:
            j = np.argmin(np.abs(var[pool] - var[c]) + used * 1e18)
            vm.append(int(pool[j])); used[j] = True
        ranks["variance_matched"] = np.array(vm)
        sub = dc[np.random.default_rng(2000 + seed).choice(len(dc), min(6000, len(dc)), replace=False)]
        ncomp = int(min(K, 512, H - 1))
        _, _, Vt = randomized_svd(sub - sub.mean(0), n_components=ncomp, random_state=seed)
        # Calibration scores of every readout, used to fit tau*.
        cfg = dict(seed=seed, K=K, order=order, sel=sel, ranks=ranks, Vt=Vt,
                   tst_idx=tst_idx, yc=yc,
                   cs=dict(main=np.linalg.norm(dc[:, sel], axis=1),
                           full=np.linalg.norm(dc, axis=1),
                           pca=np.linalg.norm(dc @ Vt.T, axis=1),
                           l1=np.abs(dc[:, sel]).sum(1),
                           linf=np.abs(dc[:, sel]).max(1),
                           **{nm: np.linalg.norm(dc[:, cc], axis=1)
                              for nm, cc in ranks.items()}),
                   ypc=(mC["ypix"][:nC][ci] if ds["protocol"] == "fixedtest"
                        else mT["ypix"][:nT][ci]))
        seeds_cfg.append(cfg)
        del dc
    if not seeds_cfg:
        json.dump(res, open(jpath, "w")); return

    # ---- one chunked pass over the test store scores every resample and readout
    nseeds = len(seeds_cfg)
    acc = [dict(main=np.empty(nT * NTOK, np.float32),
                pca=np.empty(nT * NTOK, np.float32),
                l1=np.empty(nT * NTOK, np.float32),
                linf=np.empty(nT * NTOK, np.float32),
                unselected=np.empty(nT * NTOK, np.float32),
                ksweep=np.empty((len(KGRID), nT * NTOK), np.float32),
                **{nm: np.empty(nT * NTOK, np.float32) for nm in seeds_cfg[0]["ranks"]})
           for _ in range(nseeds)]
    full_acc = np.empty(nT * NTOK, np.float32)          # shared by all resamples
    kpos = [k for k in KGRID if k <= H]
    for i0 in range(0, nT, CHUNK):
        i1 = min(i0 + CHUNK, nT)
        X = np.asarray(DT[i0:i1]).reshape(-1, H).astype(np.float32)
        s_, e_ = i0 * NTOK, i1 * NTOK
        full_acc[s_:e_] = np.linalg.norm(X, axis=1)
        X2 = X * X
        for si, cfg in enumerate(seeds_cfg):
            a = acc[si]
            sel = cfg["sel"]
            a["main"][s_:e_] = np.sqrt(X2[:, sel].sum(1))           # Eq. (8)
            a["l1"][s_:e_] = np.abs(X[:, sel]).sum(1)
            a["linf"][s_:e_] = np.abs(X[:, sel]).max(1)
            a["pca"][s_:e_] = np.linalg.norm(X @ cfg["Vt"].T, axis=1)
            comp_sum = X2.sum(1) - X2[:, sel].sum(1)
            a["unselected"][s_:e_] = np.sqrt(np.maximum(comp_sum, 0))
            for nm, cc in cfg["ranks"].items():
                a[nm][s_:e_] = np.sqrt(X2[:, cc].sum(1))
            csq = np.cumsum(X2[:, cfg["order"]], axis=1)
            for ki, k in enumerate(kpos):
                a["ksweep"][ki, s_:e_] = np.sqrt(csq[:, k - 1])
        del X, X2, csq
    log(f"    {ds['name']}/{spec['key']}: scoring pass done")

    # ---- metrics of every resample
    for si, cfg in enumerate(seeds_cfg):
        a = acc[si]
        ti = cfg["tst_idx"]
        tsel = (np.arange(nT * NTOK).reshape(nT, NTOK)[ti]).reshape(-1)
        yt = YT[ti].reshape(-1)
        if yt.sum() < 10:
            continue
        img_ids = np.repeat(np.arange(len(ti)), NTOK)
        ha = np.repeat(HAT[ti], NTOK)
        yc = cfg["yc"]
        S = {"seed": int(cfg["seed"]), "kstar": int(cfg["K"])}
        S["main"] = token_pack(cfg["cs"]["main"], yc, a["main"][tsel], yt, img_ids, ha)
        S["main"].update(pixel_pack(cfg["cs"]["main"], a["main"][tsel],
                                    cfg["ypc"], YPT[ti]))
        # Fig. 9: token AUROC of the top-K DS-ranked neurons for every K.
        S["ksweep"] = {str(k): float(roc_auc_score(yt, a["ksweep"][ki, tsel]))
                       for ki, k in enumerate(kpos)}
        # Table 4: selection controls.
        abl = {nm: token_pack(cfg["cs"][nm], yc, a[nm][tsel], yt, img_ids, ha)
               for nm in cfg["ranks"]}
        abl["full"] = token_pack(cfg["cs"]["full"], yc, full_acc[tsel], yt, img_ids, ha)
        abl["pca"] = token_pack(cfg["cs"]["pca"], yc, a["pca"][tsel], yt, img_ids, ha)
        S["select_abl"] = abl
        # l1 and l_inf distances over the same selected neurons.
        S["score_abl"] = {nm: token_pack(cfg["cs"][nm], yc, a[nm][tsel], yt, img_ids, ha)
                          for nm in ("l1", "linf")}
        # Table 5: Ratio = sel_ratio / full_ratio; Gain = main AUROC - unselected_auroc.
        chg = yt == 1
        ts_m = a["main"][tsel]; ts_f = full_acc[tsel]
        S["specificity"] = dict(
            sel_ratio=float(ts_m[chg].mean() / max(ts_m[~chg].mean(), 1e-9)),
            full_ratio=float(ts_f[chg].mean() / max(ts_f[~chg].mean(), 1e-9)),
            unselected_auroc=float(roc_auc_score(yt, a["unselected"][tsel])))
        res["seeds"].append(S)
        log(f"    {ds['name']}/{spec['key']} seed {cfg['seed']}: K*={cfg['K']} "
            f"AUROC {S['main']['auroc']:.3f} F1 {S['main']['f1']:.3f} "
            f"pixF1 {S['main'].get('pix_f1', float('nan')):.3f}")
    if res["seeds"]:
        keys = ["auroc", "ap", "f1", "iou", "precision", "recall"]
        keys += [k for k in ("pix_auroc", "pix_f1", "pix_iou", "img_auroc")
                 if k in res["seeds"][0]["main"]]
        for key in keys:
            v = [s["main"][key] for s in res["seeds"] if key in s["main"]]
            if v:
                res[f"{key}_mean"] = float(np.mean(v)); res[f"{key}_std"] = float(np.std(v))
        res["kstar_list"] = [s["kstar"] for s in res["seeds"]]
    json.dump(res, open(jpath, "w"), indent=1)
    log(f"  eval done -> {jpath}")


def summarize():
    """Write mean and std over resamples of every cell to summary.csv."""
    hdr = ("dataset,backbone,fam,n_test,auroc_mean,auroc_std,f1_mean,f1_std,"
           "pix_auroc_mean,pix_f1_mean,img_auroc_mean,iou_mean,kstar_median")
    rows = [hdr]
    for ds in DATASETS:
        for spec in BACKBONES:
            p = f"{OUT}/eval/{ds['name']}_{spec['key']}.json"
            if not os.path.exists(p):
                continue
            r = json.load(open(p))
            if not r.get("seeds"):
                continue

            def g(k):
                return f"{r[k]:.4f}" if k in r else ""
            rows.append(f"{ds['name']},{spec['key']},{r['fam']},{r['n_test']},"
                        f"{g('auroc_mean')},{g('auroc_std')},{g('f1_mean')},{g('f1_std')},"
                        f"{g('pix_auroc_mean')},{g('pix_f1_mean')},{g('img_auroc_mean')},"
                        f"{g('iou_mean')},{int(np.median(r['kstar_list']))}")
    open(f"{OUT}/summary.csv", "w").write("\n".join(rows) + "\n")
    for r in rows:
        print("  " + r, flush=True)


def main():
    t0 = time.time()
    log(f"start: {len(DATASETS)} datasets x {len(BACKBONES)} backbones x {SEEDS} resamples")
    for spec in BACKBONES:
        for ds in DATASETS:
            tag = f"{ds['name']}/{spec['key']}"
            try:
                t = time.time()
                extract_cell(ds, spec)
                log(f"  [{tag}] extract ok ({time.time()-t:.0f}s)")
            except Exception as e:
                log(f"  [{tag}] extraction failed: {e}")
                traceback.print_exc()
    for spec in BACKBONES:
        for ds in DATASETS:
            tag = f"{ds['name']}/{spec['key']}"
            try:
                t = time.time()
                eval_cell(ds, spec)
                log(f"  [{tag}] eval ok ({time.time()-t:.0f}s)")
            except Exception as e:
                log(f"  [{tag}] evaluation failed: {e}")
                traceback.print_exc()
    summarize()
    log(f"done in {(time.time()-t0)/3600:.1f} h")


if __name__ == "__main__":
    main()
