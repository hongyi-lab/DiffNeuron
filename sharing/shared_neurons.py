"""Shared native neurons and their ranking (Section 4.4, Tables 6 and 7).

A neuron has a stable link to a dataset when it is selected in at least 8 of
the 10 calibration resamples (dump_membership.py). A shared neuron has a
stable link to at least one CD dataset and at least one AD dataset. In block
23 of DINOv3-L (layer 24 in the paper, which numbers layers from 1) 13 of the
4096 neurons meet this criterion.

Shared neurons are ranked by
  1. min(sup_CD, sup_AD), descending, where sup_F sums the selection
     frequencies over the datasets of family F;
  2. sup_CD + sup_AD (total frequency), descending;
  3. the mean within-dataset rank, ascending. Ranks come from the resample
     stored in the membership file; datasets that do not select the neuron
     there are ignored.
The first five neurons form the fixed set of Table 6; all 13 DINOv3-L shared
neurons form the set of Table 7.

Input:  $DIFFNEURON_ROOT/results/sharing/membership_<backbone>.npz
Output: the ranked shared neurons and their stable links, printed.

Usage:
  DIFFNEURON_ROOT=/path/to/root python sharing/shared_neurons.py [--backbone dinov3l]
"""
from __future__ import annotations

import argparse
import os
import warnings

import numpy as np

ROOT = os.environ.get("DIFFNEURON_ROOT", os.path.abspath("."))
MEMB = f"{ROOT}/results/sharing"
CD = ["LEVIR", "WHU", "S2Looking", "SECOND", "TSUNAMI", "VL-CMU"]
AD = ["MVTec", "VisA", "Brain", "Liver", "Retina", "SHTech"]
STABLE, SEEDS = 8, 10


def load_membership(bb="dinov3l"):
    z = np.load(f"{MEMB}/membership_{bb}.npz", allow_pickle=True)
    return [str(d) for d in z["domains"]], z["freq"], z["ranks"]


def shared_order(bb="dinov3l"):
    """Ranked shared neurons of one backbone and the ranking statistics."""
    doms, freq, ranks = load_membership(bb)
    i = {d: k for k, d in enumerate(doms)}
    st = freq >= STABLE
    m_cd = np.any(st[[i[d] for d in CD]], axis=0)
    m_ad = np.any(st[[i[d] for d in AD]], axis=0)
    sup_cd = freq[[i[d] for d in CD]].sum(0) / SEEDS
    sup_ad = freq[[i[d] for d in AD]].sum(0) / SEEDS
    cross, total = np.minimum(sup_cd, sup_ad), sup_cd + sup_ad
    rk = ranks.astype(np.float64)[[i[d] for d in CD + AD]].copy()
    rk[rk < 0] = np.nan
    # Neurons never selected in the stored resample get no mean rank.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mrank = np.nanmean(rk, axis=0)
    mrank = np.where(np.isnan(mrank), 1e9, mrank)
    cand = np.where(m_cd & m_ad)[0]
    # np.lexsort sorts by the last key first.
    order = cand[np.lexsort((mrank[cand], -total[cand], -cross[cand]))].astype(int)
    return order, dict(cross=cross, total=total, mrank=mrank, doms=doms, freq=freq, st=st)


def stable_links(u, doms, freq, st):
    return ";".join(f"{d}({int(freq[k][u])})" for k, d in enumerate(doms) if st[k][u])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backbone", default="dinov3l", choices=["dinov3l", "dinov2l", "clipL"])
    args = ap.parse_args()
    order, aux = shared_order(args.backbone)
    print(f"{args.backbone}: {len(order)} shared neurons: {order.tolist()}")
    for r, u in enumerate(order):
        print(f"  #{r + 1:2d} neuron {u:4d}  min-family sum={aux['cross'][u]:.1f} "
              f"total={aux['total'][u]:.1f}  "
              f"{stable_links(u, aux['doms'], aux['freq'], aux['st'])}")


if __name__ == "__main__":
    main()
