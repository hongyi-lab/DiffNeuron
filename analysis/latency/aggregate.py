"""Collect the timing files into the rows of Table 10 (Section 4.6).

For every method the reported time is the median, over the timing processes
(repeats), of each process's median online time. The readout and encoder
medians of DiffNeuron are aggregated the same way.

Inputs:  $DIFFNEURON_ROOT/results/latency/timing/*.json
         (time_ours.py and time_baselines.py)
Outputs: $DIFFNEURON_ROOT/results/latency/latency_summary.csv

Usage:
  DIFFNEURON_ROOT=/path/to/root python analysis/latency/aggregate.py
"""
from __future__ import annotations

import csv
import glob
import json
import os

import numpy as np

ROOT = os.environ.get("DIFFNEURON_ROOT", os.path.abspath("."))
TIMING = f"{ROOT}/results/latency/timing"
OUT = f"{ROOT}/results/latency"
# (task, method, backbone) in the order of Table 10.
ROWS = [("cd", "Ours", "dinov3l"), ("cd", "SAM-H AMG", "sam_vit_h"),
        ("ad", "Ours", "dinov3l"), ("ad", "AnomalyDINO", "dinov2l")]


def main():
    recs = [json.load(open(p)) for p in sorted(glob.glob(f"{TIMING}/*.json"))]
    rows = []
    for task, method, bb in ROWS:
        sel = [r for r in recs if r["task"] == task and r["method"] == method
               and r["backbone"] == bb]
        if not sel:
            continue

        def med(key):
            v = [r[key]["median"] for r in sel if key in r]
            return f"{float(np.median(v)):.3f}" if v else ""
        tot = [r["online_total_ms"]["median"] for r in sel]
        rb = [r["reference_build_ms"] for r in sel if r.get("reference_build_ms")]
        rows.append(dict(task=task.upper(), dataset=sel[0]["dataset"], method=method,
                         backbone=bb, input=sel[0]["input"],
                         kstar_median=sel[0].get("kstar_median", ""),
                         n_repeats=len(sel), n_timed=sel[0]["online_total_ms"]["n"],
                         online_median_ms=med("online_total_ms"),
                         online_p90_ms=f"{float(np.median([r['online_total_ms']['p90'] for r in sel])):.3f}",
                         online_spread_ms=f"{max(tot) - min(tot):.3f}",
                         encoder_median_ms=med("encoder_ms"),
                         readout_median_ms=med("readout_ms"),
                         reference_build_ms=f"{float(np.median(rb)):.3f}" if rb else "",
                         gpu=sel[0]["gpu"]))
    if not rows:
        raise SystemExit(f"no timing files under {TIMING}")
    with open(f"{OUT}/latency_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['task']} {r['method']:<12} {r['online_median_ms']:>10} ms "
              f"(readout {r['readout_median_ms'] or '-'} ms)")
    print(f"wrote {OUT}/latency_summary.csv")


if __name__ == "__main__":
    main()
