"""Latency of the reference methods in Table 10 (Section 4.6).

Both methods are third-party code that this release does not include:
  AnomalyDINO   https://github.com/dammsi/AnomalyDINO, checked out at
                $ANOMALYDINO_REPO; its DINOv2 ViT-L/14 weights
                (dinov2_vitl14_pretrain.pth) are resolved through torch.hub,
                so set TORCH_HOME to the hub cache that holds them.
  SAM-H AMG     https://github.com/facebookresearch/segment-anything
                (pip install segment-anything) with the ViT-H checkpoint
                sam_vit_h_4b8939.pth at $SAM_CHECKPOINT.

anomalydino follows the protocol of time_ours.py on the same MVTec-AD query
(bottle): the official configuration (DINOv2 ViT-L/14 at 448, agnostic
preprocessing, L2-normalized 1-NN distance, 4 shots, seed 0, rotation
augmentation of the shots) with the memory bank built before the clock starts
(reference_build_ms); the kNN search runs in faiss on the CPU. The online time
wraps query encoding, kNN scoring, the image score and the anomaly map;
50 warm-up and 500 timed calls with torch.cuda.synchronize() around each.

sam_amg times SamAutomaticMaskGenerator.generate (points_per_side 32,
stability_score_thresh 0.95) on one 1024 x 1024 LEVIR-CD test image
(A/test_100.png), the proposal stage of SAM-based CD pipelines; one warm-up
and three timed calls.

Outputs: $DIFFNEURON_ROOT/results/latency/timing/<method>_r<repeat>.json

Usage:
  ANOMALYDINO_REPO=/path/to/AnomalyDINO TORCH_HOME=/path/to/hub \
  DIFFNEURON_ROOT=/path/to/root python analysis/latency/time_baselines.py \
      --method anomalydino --repeat 0
  SAM_CHECKPOINT=/path/to/sam_vit_h_4b8939.pth \
  DIFFNEURON_ROOT=/path/to/root python analysis/latency/time_baselines.py --method sam_amg
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.environ.get("DIFFNEURON_ROOT", os.path.abspath("."))
OUT = f"{ROOT}/results/latency/timing"
MVTEC = f"{ROOT}/data/MVTec-AD"
LEVIR_IMAGE = f"{ROOT}/data/LEVIR-CD/test/A/test_100.png"
ANOMALYDINO_REPO = os.environ.get("ANOMALYDINO_REPO", f"{ROOT}/models/AnomalyDINO")
SAM_CHECKPOINT = os.environ.get("SAM_CHECKPOINT", f"{ROOT}/models/sam_vit_h_4b8939.pth")
CAT = "bottle"                 # first MVTec-AD category, as in time_ours.py
WARMUP, ITERS = 50, 500
DEV = "cuda"


def sync():
    torch.cuda.synchronize()


def timeit(fn, iters=ITERS, warmup=WARMUP):
    for _ in range(warmup):
        fn()
    sync()
    ts = np.empty(iters, np.float64)
    for i in range(iters):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        ts[i] = (time.perf_counter() - t0) * 1e3
    return ts


def stats(ts):
    return dict(median=float(np.median(ts)), p90=float(np.percentile(ts, 90)),
                mean=float(ts.mean()), n=int(len(ts)))


def query_path():
    dd = sorted(os.listdir(f"{MVTEC}/{CAT}/test"))[0]
    q = sorted(os.listdir(f"{MVTEC}/{CAT}/test/{dd}"))[0]
    return f"{MVTEC}/{CAT}/test/{dd}/{q}", f"{CAT}/{dd}/{q}"


def run_anomalydino():
    sys.path.insert(0, ANOMALYDINO_REPO)
    os.chdir(ANOMALYDINO_REPO)
    import cv2
    import faiss
    from src.backbones import get_model
    from src.post_eval import mean_top1p
    from src.utils import augment_image, dists2map

    res, shot, seed = 448, 4, 0
    model = get_model("dinov2_vitl14", DEV, smaller_edge_size=res)
    model.model.eval()

    # Offline: the 4-shot memory bank, as src/detection.py builds it.
    ref_dir = f"{MVTEC}/{CAT}/train/good/"
    refs = sorted(os.listdir(ref_dir))[seed * shot:(seed + 1) * shot]
    with torch.inference_mode():
        sync()
        t0 = time.perf_counter()
        feats = []
        for r in refs:
            img = cv2.cvtColor(cv2.imread(ref_dir + r, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            for aug in augment_image(img):                 # rotations of the shot
                t, g1 = model.prepare_image(aug)
                f = model.extract_features(t)
                m = model.compute_background_mask(f, g1, threshold=10, masking_type=False)
                feats.append(f[m])
        feats = np.concatenate(feats, 0).astype("float32")
        knn = faiss.IndexFlatL2(feats.shape[1])            # kNN on the CPU
        faiss.normalize_L2(feats)
        knn.add(feats)
        sync()
        ref_build_ms = (time.perf_counter() - t0) * 1e3

    # Offline: read and preprocess the query, then move it to the GPU.
    qp, qname = query_path()
    img_test = cv2.cvtColor(cv2.imread(qp, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    t_cpu, grid = model.prepare_image(img_test)
    x = t_cpu.unsqueeze(0).to(DEV).contiguous()
    shape = img_test.shape

    def encoder():
        return model.model.get_intermediate_layers(x)[0].squeeze().cpu().numpy()

    def head(f2):
        mask2 = np.ones(f2.shape[0], dtype=bool)
        f2 = f2[mask2]
        faiss.normalize_L2(f2)
        d, _ = knn.search(f2, k=1)
        d = d / 2                                          # L2-normalized distance
        od = np.zeros_like(mask2, dtype=float)
        od[mask2] = d.squeeze()
        return mean_top1p(od.flatten()), dists2map(od.reshape(grid), shape)

    with torch.inference_mode():
        f0 = encoder()
        _, amap = head(f0.copy())
        t_enc = timeit(encoder)
        t_head = timeit(lambda: head(f0.copy()))
        t_tot = timeit(lambda: head(encoder()))
    return dict(method="AnomalyDINO", task="ad", dataset="MVTec-AD", backbone="dinov2l",
                input=f"{res}x{res}", shots=shot, seed=seed, out_shape=list(amap.shape),
                knn_device="cpu", item=qname, warmup=WARMUP, iters=ITERS,
                encoder_ms=stats(t_enc), readout_ms=stats(t_head),
                online_total_ms=stats(t_tot), reference_build_ms=ref_build_ms)


def run_sam_amg():
    from PIL import Image
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

    sam = sam_model_registry["vit_h"](checkpoint=SAM_CHECKPOINT).to(DEV).eval()
    amg = SamAutomaticMaskGenerator(sam, points_per_side=32, stability_score_thresh=0.95)
    img = np.asarray(Image.open(LEVIR_IMAGE).convert("RGB"))       # 1024 x 1024 uint8
    amg.generate(img)                                              # warm-up
    sync()
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        amg.generate(img)
        sync()
        ts.append((time.perf_counter() - t0) * 1e3)
    ts = np.array(ts)
    return dict(method="SAM-H AMG", task="cd", dataset="LEVIR-CD", backbone="sam_vit_h",
                input="1024x1024", item="A/test_100.png", warmup=1, iters=3,
                online_total_ms=stats(ts))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["anomalydino", "sam_amg"])
    ap.add_argument("--repeat", type=int, default=0, help="index of this timing process")
    a = ap.parse_args()
    res = run_anomalydino() if a.method == "anomalydino" else run_sam_amg()
    res.update(repeat=a.repeat, gpu=torch.cuda.get_device_name(0),
               cuda=torch.version.cuda, torch_version=torch.__version__)
    os.makedirs(OUT, exist_ok=True)
    p = f"{OUT}/{a.method}_r{a.repeat}.json"
    json.dump(res, open(p, "w"), indent=1)
    print(f"{res['method']} repeat {a.repeat}: online "
          f"{res['online_total_ms']['median']:.3f} ms -> {p}", flush=True)
