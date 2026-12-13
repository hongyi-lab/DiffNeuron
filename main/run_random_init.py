"""DiffNeuron with randomly initialized ViT-L backbones (Table 3).

The script runs the pipeline of run_visual.py on the 12 visual datasets with
two backbones whose weights are random:
  randvitl   DINOv3-L architecture (dinov3_vitl16), pretrained=False
  randtimml  timm ViT-L/16 (vit_large_patch16_224), pretrained=False

Everything except the weights follows the pretrained DINOv3-L cells of
run_visual.py: input 512, operating block 23 (0-based; layer 24 in the paper),
native neurons at the input of the MLP down projection, DS ranking (Eq. (6)),
neuron budget K* (Eq. (7)), global threshold tau* (Eq. (10)), l2 readout
(Eqs. (8)-(11)) and the same ten calibration resamples. Both backbones are
initialized with torch.manual_seed(0), so their weights are reproducible.

Table 3 compares the pixel F1 of these cells with the pretrained DINOv3-L
cells written by run_visual.py.

Outputs, under $DIFFNEURON_ROOT/results/main (same layout as run_visual.py):
  cache/<dataset>_<backbone>_<split>_dz.npy    fp16 differences [items, tokens, U]
  cache/<dataset>_<backbone>_<split>_meta.npz  token labels, pixel labels, groups
  eval/<dataset>_<backbone>.json               metrics of every resample
with <backbone> in {randvitl, randtimml}.

Extraction and evaluation skip finished cells, so an interrupted run resumes.

Usage:
  DIFFNEURON_ROOT=/path/to/root python main/run_random_init.py
  python main/run_random_init.py --backbones randvitl --datasets LEVIR WHU
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_visual as R  # noqa: E402

# Block 23 is 0-based: layer 24 in the paper.
SPECS = {
    "randvitl": dict(key="randvitl", kind="dino", entry="dinov3_vitl16", side=512,
                     layer=23, repo=os.environ.get("DINOV3_REPO", f"{R.ROOT}/models/dinov3"),
                     pretrained=False, init_seed=0),
    "randtimml": dict(key="randtimml", kind="timm", entry="vit_large_patch16_224",
                      side=512, layer=23, init_seed=0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="*", default=list(SPECS), choices=list(SPECS))
    ap.add_argument("--datasets", nargs="*", default=None,
                    help="dataset keys of run_visual.DATASETS; default all 12")
    args = ap.parse_args()

    dss = [d for d in R.DATASETS if not args.datasets or d["name"] in args.datasets]
    t0 = time.time()
    R.log(f"random init: {args.backbones} x {len(dss)} datasets x {R.SEEDS} resamples")
    for key in args.backbones:
        spec = SPECS[key]
        for ds in dss:
            tag = f"{ds['name']}/{key}"
            for stage, fn in (("extract", R.extract_cell), ("eval", R.eval_cell)):
                try:
                    t = time.time()
                    fn(ds, spec)
                    R.log(f"  [{tag}] {stage} ok ({time.time()-t:.0f}s)")
                except Exception as e:
                    R.log(f"  [{tag}] {stage} failed: {e}")
                    traceback.print_exc()
                    break
    R.log(f"done in {(time.time()-t0)/3600:.1f} h")


if __name__ == "__main__":
    main()
