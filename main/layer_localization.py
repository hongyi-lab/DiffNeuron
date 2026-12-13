"""Operating-layer localization, Eq. (4) (Sections 3.2 and 4.1).

For each backbone the script scores the candidate blocks in the latter half of
the network (0-based blocks 12-23) on the layer-localization pool D_layer and
fixes one operating layer:
  1. For every pair, the absolute difference of the block outputs |Z_B - Z_A|
     (D = 1024 channels per token) is summed separately over target (M = 1)
     and background (M = 0) tokens of the pool.
  2. The channel score d_{l,c} is the DS of channel c of block l
     (Eqs. (1)-(3), epsilon = 1e-6).
  3. The layer score S_l is the mean of the m = 9 largest [d_{l,c}]_+.
  4. l* is the deepest block with S_l >= (1 - delta_l) max_l' S_l',
     delta_l = 0.02 (Eq. (4)).

D_layer holds eight LEVIR-CD validation scenes drawn with a fixed seed, each
split into four 512 px tiles (32 pairs). Block outputs of DINOv3-L and
DINOv2-L pass through the backbone's final LayerNorm, as returned by
get_intermediate_layers; CLIP-L block outputs are used as they are. Inputs and
preprocessing follow run_visual.py.

The selected blocks are 23, 23 and 18 (0-based; layers 24, 24 and 19 in the
paper) for DINOv3-L, DINOv2-L and CLIP-L. run_visual.py and run_audio_ecg.py
use these blocks for every dataset.

Outputs, under $DIFFNEURON_ROOT/results/main/layer_localization:
  <backbone>.json   S_l of every candidate block and the selected block

Usage:
  DIFFNEURON_ROOT=/path/to/root python main/layer_localization.py
  python main/layer_localization.py --backbones clipL
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_visual as R  # noqa: E402

OUT = f"{R.OUT}/layer_localization"
LAYERS = list(range(12, 24))   # candidate blocks: latter half of 24 blocks, 0-based
M_TOP = 9                      # m, channels averaged per layer
DELTA_L = 0.02                 # delta_l in Eq. (4)
POOL_SCENES = 8                # LEVIR-CD validation scenes in D_layer
POOL_SEED = 20261008

torch.backends.cuda.matmul.allow_tf32 = False


def layer_pool():
    """D_layer: POOL_SCENES LEVIR-CD validation pairs, each as four 512 px tiles."""
    base = f"{R.DATA}/LEVIR-CD/val"
    names = sorted(os.path.basename(p) for p in glob.glob(f"{base}/A/*.png"))
    chosen = sorted(np.random.default_rng(POOL_SEED).choice(names, POOL_SCENES,
                                                            replace=False).tolist())
    return list(R._cd_pairs(base, "png", chosen, True)), chosen


def make_block_reader(spec):
    """Return f(path, crop) -> block outputs [len(LAYERS), tokens, D] and a release function."""
    model, _, fwd, (mean, std) = R.load_backbone(spec)
    blocks = model.visual.transformer.resblocks if spec["kind"] == "clip" else model.blocks
    store = {}
    handles = [blocks[l].register_forward_hook(
        lambda m, args, out, l=l: store.__setitem__(l, out.detach())) for l in LAYERS]
    mn = torch.tensor(mean).view(1, 3, 1, 1)
    sd = torch.tensor(std).view(1, 3, 1, 1)

    def patches(h):
        h = h.squeeze(0) if h.shape[0] == 1 else h.squeeze(1)
        return h[-R.NTOK:].float()             # drop class and register tokens

    @torch.no_grad()
    def outputs(path, crop):
        im = R.load_img(path, crop).resize((spec["side"], spec["side"]), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float()[None] / 255.
        fwd(model, ((x - mn) / sd).to(R.DEV))
        vals = []
        for l in LAYERS:
            v = patches(store[l])
            if spec["kind"] != "clip":
                v = model.norm(v)
            vals.append(v)
        return torch.stack(vals)

    def close():
        nonlocal model
        for h in handles:
            h.remove()
        store.clear()
        model = None
        torch.cuda.empty_cache()
    return outputs, close


def localize(spec):
    """Compute S_l for every candidate block and l* (Eq. (4)) for one backbone."""
    path = f"{OUT}/{spec['key']}.json"
    if os.path.exists(path):
        return json.load(open(path))
    items, scenes = layer_pool()
    outputs, close = make_block_reader(spec)
    # Per pair: summed |Z_B - Z_A| over background (0) and target (1) tokens.
    sums = np.zeros((len(items), 2, len(LAYERS), R.D), np.float64)
    counts = np.zeros((len(items), 2), np.int64)
    for i, it in enumerate(items):
        za = outputs(it["a"], it["crop"])
        zb = outputs(it["b"], it["crop"])
        delta = (zb - za).abs()                # [layers, tokens, D]
        y = torch.from_numpy(R.load_mask(it["m"], it["crop"])[0].astype(bool)).to(R.DEV)
        for cls in (0, 1):
            mask = y == bool(cls)
            sums[i, cls] = delta[:, mask].sum(1, dtype=torch.float64).cpu().numpy()
            counts[i, cls] = int(mask.sum())
    close()
    mu = sums.sum(0) / np.maximum(counts.sum(0)[:, None, None], 1)   # [2, layers, D]
    ds = (mu[1] - mu[0]) / (mu[1] + mu[0] + R.EPS)                   # d_{l,c}
    score = np.sort(np.maximum(ds, 0), axis=1)[:, -M_TOP:].mean(1)   # S_l
    selected = max(l for l, v in zip(LAYERS, score) if v >= (1 - DELTA_L) * max(score))
    res = {"backbone": spec["key"], "zero_based_block": int(selected),
           "one_based_block": int(selected) + 1,
           "scores": {str(l): float(v) for l, v in zip(LAYERS, score)},
           "m": M_TOP, "delta_l": DELTA_L, "pool_scenes": scenes, "n_pairs": len(items)}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(path, "w"), indent=1)
    return res


def main():
    keys = [b["key"] for b in R.BACKBONES]
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="*", default=keys, choices=keys)
    args = ap.parse_args()
    for spec in R.BACKBONES:
        if spec["key"] not in args.backbones:
            continue
        res = localize(spec)
        R.log(f"{spec['key']}: operating block {res['zero_based_block']} (0-based), "
              f"layer {res['one_based_block']} in the paper")


if __name__ == "__main__":
    main()
