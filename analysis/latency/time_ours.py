"""Online latency of DiffNeuron on one GPU (Table 10, Section 4.6).

Timing protocol, shared with analysis/latency/time_baselines.py:
  * batch size 1, FP32, eval(), torch.inference_mode();
  * the clock starts on a real test tensor that is already preprocessed and on
    the GPU, so reading, decoding, resizing, normalization and the host-to-
    device copy are excluded; calibration and neuron selection are offline;
  * CD: the first LEVIR-CD test pair, tile (0, 0, 512). The online time spans
    both backbone passes, the activation difference, the readout, the
    upsampling and the thresholded map;
  * AD: the first MVTec-AD test image (bottle). The activations of the normal
    reference are computed and cached before the clock starts (their time is
    stored as reference_build_ms); the online time spans the query pass, the
    image score and the thresholded map;
  * torch.cuda.synchronize() before and after every timed region; 50 warm-up
    and 500 timed calls; the online time wraps the whole pipeline and is not a
    sum of component times.
The readout gathers the selected native neurons of |H_B - H_A|, takes their
l2 norm per token (Eq. (8)), upsamples to 256 x 256 (Eq. (9)) and thresholds
at tau* (Eq. (11)). The timed calls cycle through the neuron sets and tau* of
all calibration resamples (analysis/latency/dump_selections.py), 50 calls each.

Inputs:  $DIFFNEURON_ROOT/results/latency/selections_<dataset>_<backbone>.npz
         $DIFFNEURON_ROOT/data/LEVIR-CD, $DIFFNEURON_ROOT/data/MVTec-AD
Outputs: $DIFFNEURON_ROOT/results/latency/timing/ours_<task>_<backbone>_r<repeat>.json
         median, P90 and mean of the encoder, readout and online times

Usage (one process at a time, nothing else on the GPU; repeats 0-4):
  DIFFNEURON_ROOT=/path/to/root python analysis/latency/time_ours.py \
      --task cd --backbone dinov3l --repeat 0
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as Fnn
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "main"))
import run_visual as RV                                              # noqa: E402

SEL_DIR = f"{RV.ROOT}/results/latency"
OUT = f"{RV.ROOT}/results/latency/timing"
GRID, NTOK, PIX = RV.GRID, RV.NTOK, RV.PIX
WARMUP, ITERS = 50, 500
TASKS = {"cd": dict(dataset="LEVIR-CD", sel="LEVIR"),
         "ad": dict(dataset="MVTec-AD", sel="MVTec")}


def sync():
    if RV.DEV.type == "cuda":
        torch.cuda.synchronize()


def timeit(fn, iters=ITERS, warmup=WARMUP):
    """Milliseconds of `iters` synchronized calls after `warmup` untimed calls."""
    for i in range(warmup):
        fn(i)
    sync()
    ts = np.empty(iters, np.float64)
    for i in range(iters):
        sync()
        t0 = time.perf_counter()
        fn(i)
        sync()
        ts[i] = (time.perf_counter() - t0) * 1e3
    return ts


def stats(ts):
    return dict(median=float(np.median(ts)), p90=float(np.percentile(ts, 90)),
                mean=float(ts.mean()), n=int(len(ts)))


def preprocess(path, crop, side, mean, std):
    """Read, crop, resize, normalize and move to the GPU; not timed."""
    im = RV.load_img(path, crop).resize((side, side), Image.BILINEAR)
    t = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255.0
    mn = torch.tensor(mean).view(3, 1, 1)
    sd = torch.tensor(std).view(3, 1, 1)
    return ((t - mn) / sd).unsqueeze(0).to(RV.DEV).contiguous()


def real_inputs(task, side, mean, std):
    """(reference A, observation B, description) of the timed test item."""
    if task == "cd":
        r = f"{RV.DATA}/LEVIR-CD/test"
        stem = sorted(os.path.basename(p) for p in glob.glob(f"{r}/A/*.png"))[0]
        crop = (0, 0, 512)                     # first 512 px tile of the 1024 px image
        return (preprocess(f"{r}/A/{stem}", crop, side, mean, std),
                preprocess(f"{r}/B/{stem}", crop, side, mean, std),
                dict(item=stem, crop="(0,0,512)"))
    c = RV.MVTEC_CATS[0]                       # bottle, the first category of items_mvtec
    r = f"{RV.DATA}/MVTec-AD/{c}"
    ref = sorted(glob.glob(f"{r}/train/good/*.png"))[0]
    dd = sorted(os.listdir(f"{r}/test"))[0]
    qry = sorted(glob.glob(f"{r}/test/{dd}/*.png"))[0]
    return (preprocess(ref, None, side, mean, std), preprocess(qry, None, side, mean, std),
            dict(item=f"{c}/{dd}/{os.path.basename(qry)}",
                 reference=f"{c}/train/good/{os.path.basename(ref)}"))


class Ours:
    """The online pipeline, split into backbone pass and readout."""

    def __init__(self, bb):
        self.spec = next(s for s in RV.BACKBONES if s["key"] == bb)
        self.model, block, self.fwd, self.norm = RV.load_backbone(self.spec)
        self.store = {}
        RV.down_proj(block.mlp).register_forward_pre_hook(
            lambda m, i: self.store.__setitem__("h", i[0]))

    def encode(self, x):
        """One backbone pass; native neurons of the patch tokens [tokens, U]."""
        self.fwd(self.model, x)
        h = self.store["h"]
        if h.dim() == 3:
            h = h.squeeze(0) if h.shape[0] == 1 else (h.squeeze(1) if h.shape[1] == 1 else h)
        return h[-NTOK:]

    def readout(self, ha, hb, sel, tau, image_score):
        """Difference, neuron gather, l2 per token, upsampling and threshold."""
        dz = (hb - ha).abs()
        v = dz.index_select(1, sel).float()
        s = v.pow(2).sum(1).sqrt().view(1, 1, GRID, GRID)
        m = Fnn.interpolate(s, size=(PIX, PIX), mode="bilinear", align_corners=False)
        pred = m > tau
        return (s.amax(), pred) if image_score else (None, pred)


def run(bb, task, repeat):
    cfg = TASKS[task]
    o = Ours(bb)
    side = o.spec["side"]
    xa, xb, meta = real_inputs(task, side, o.norm[0], o.norm[1])
    z = np.load(f"{SEL_DIR}/selections_{cfg['sel']}_{bb}.npz")
    seeds = list(z["seeds"])
    sels = [torch.from_numpy(z[f"sel_{s}"].astype(np.int64)).to(RV.DEV) for s in seeds]
    taus = [float(t) for t in z["tau"]]
    kstars = [int(k) for k in z["kstar"]]
    is_ad = task == "ad"

    with torch.inference_mode():
        # Offline for AD: the reference activations are computed and cached first.
        ref_build_ms = None
        h_ref = None
        if is_ad:
            h_ref = o.encode(xa).clone()
            ref_build_ms = float(np.median(timeit(lambda i: o.encode(xa), iters=100, warmup=20)))

        # Backbone passes alone.
        if is_ad:
            def enc(i):
                return o.encode(xb)
        else:
            def enc(i):
                o.encode(xa)
                return o.encode(xb)
        t_enc = timeit(enc)

        # Readout alone, for every resample's neuron set.
        ha = h_ref if is_ad else o.encode(xa).clone()
        hb = o.encode(xb).clone()
        t_rd = {int(s): timeit(lambda i, j=j: o.readout(ha, hb, sels[j], taus[j], is_ad))
                for j, s in enumerate(seeds)}

        # Online time: the whole pipeline in one timed region, cycling through
        # the resamples' neuron sets.
        per = ITERS // len(seeds)

        def total(i):
            j = (i // per) % len(seeds)
            if is_ad:
                return o.readout(h_ref, o.encode(xb), sels[j], taus[j], True)
            a = o.encode(xa)
            b = o.encode(xb)
            return o.readout(a, b, sels[j], taus[j], False)
        t_tot = timeit(total)

    rd_all = np.concatenate([t_rd[k] for k in sorted(t_rd)])
    res = dict(task=task, dataset=cfg["dataset"], method="Ours", backbone=bb,
               input=f"{side}x{side}", layer=int(o.spec["layer"]),
               kstar_list=kstars, kstar_median=int(np.median(kstars)),
               n_selections=len(seeds), repeat=repeat, warmup=WARMUP, iters=ITERS,
               item=meta, encoder_n_forwards=1 if is_ad else 2,
               encoder_ms=stats(t_enc),
               readout_ms=dict(stats(rd_all),
                               per_seed={str(k): float(np.median(v)) for k, v in t_rd.items()}),
               online_total_ms=stats(t_tot), reference_build_ms=ref_build_ms,
               out_shape=[1, 1, PIX, PIX],
               gpu=torch.cuda.get_device_name(0) if RV.DEV.type == "cuda" else "cpu",
               cuda=torch.version.cuda, torch_version=torch.__version__)
    os.makedirs(OUT, exist_ok=True)
    p = f"{OUT}/ours_{task}_{bb}_r{repeat}.json"
    json.dump(res, open(p, "w"), indent=1)
    RV.log(f"{task}/{bb} repeat {repeat}: encoder {res['encoder_ms']['median']:.3f} ms, "
           f"readout {res['readout_ms']['median']:.3f} ms, "
           f"online {res['online_total_ms']['median']:.3f} ms")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(TASKS), required=True)
    ap.add_argument("--backbone", default="dinov3l")
    ap.add_argument("--repeat", type=int, default=0, help="index of this timing process")
    a = ap.parse_args()
    run(a.backbone, a.task, a.repeat)
